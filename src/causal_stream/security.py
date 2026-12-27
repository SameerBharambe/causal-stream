"""Enterprise security helpers for CausalStream.

This module is deliberately dependency-free (Python standard library only) so it
can be shared by the customer API, the Ops API and offline verification tools.
It provides:

* compact JWT verification for OIDC-style principals (HS256/384/512 and
  RS256/384/512 with pure-Python PKCS#1 v1.5 verification) plus a bounded JWKS
  cache;
* a least-privilege RBAC role matrix with separation-of-duties checks for
  policy approvals;
* API-key lifecycle metadata, grace-period rotation planning, secret
  generation, hashing and constant-time comparison;
* an ASGI body-size middleware, failed-authentication backoff limiter,
  sliding-window rate limiter (with an optional shared-store hook), RFC 6238
  TOTP verification with replay protection, CSV formula neutralization and
  log redaction helpers.

The helpers do not implement SAML, SCIM, KMS, external audit anchoring or a
multi-replica rate-limit store. Those remain external integration points.
"""

from __future__ import annotations

import base64
import binascii
import csv
import hashlib
import hmac
import io
import json
import math
import re
import secrets
import struct
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Errors and shared constants
# ---------------------------------------------------------------------------


class SecurityError(ValueError):
    """Base error for invalid security configuration or input."""


class JWTError(SecurityError):
    """Raised when a JWT fails signature, header or claim validation."""


class JWKSFetchError(SecurityError):
    """Raised when a remote JWKS document cannot be fetched or validated."""


class KeyLifecycleError(SecurityError):
    """Raised for invalid API-key lifecycle metadata or rotation requests."""


CAUSALSTREAM_SCOPES: tuple[str, ...] = (
    "admin",
    "read",
    "rank",
    "events",
    "ope",
    "features",
)

_MIN_HMAC_SECRET_BYTES = 16
_MAX_TOKEN_BYTES = 16_384
_SUPPORTED_JWT_ALGORITHMS: tuple[str, ...] = (
    "HS256",
    "HS384",
    "HS512",
    "RS256",
    "RS384",
    "RS512",
)
_HMAC_HASHES: dict[str, Any] = {
    "HS256": hashlib.sha256,
    "HS384": hashlib.sha384,
    "HS512": hashlib.sha512,
}
_RSA_HASHES: dict[str, Any] = {
    "RS256": hashlib.sha256,
    "RS384": hashlib.sha384,
    "RS512": hashlib.sha512,
}
# DER DigestInfo prefixes from RFC 8017 section 9.2.
_RSA_DIGEST_INFO: dict[str, bytes] = {
    "RS256": bytes.fromhex("3031300d060960864801650304020105000420"),
    "RS384": bytes.fromhex("3041300d060960864801650304020205000430"),
    "RS512": bytes.fromhex("3051300d060960864801650304020305000440"),
}
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]*$")
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Base64url and strict JSON helpers
# ---------------------------------------------------------------------------


def b64url_encode(data: bytes) -> str:
    """Encode bytes as unpadded base64url (RFC 4648 section 5)."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(segment: str, *, label: str = "base64url") -> bytes:
    """Decode unpadded (or padded) base64url, rejecting invalid characters."""
    if not isinstance(segment, str) or not segment:
        raise JWTError(f"{label} segment must be a non-empty string")
    stripped = segment.rstrip("=")
    if not stripped or "=" in stripped or not _BASE64URL_RE.fullmatch(stripped):
        raise JWTError(f"{label} segment contains invalid base64url characters")
    if len(stripped) % 4 == 1:
        raise JWTError(f"{label} segment has an invalid base64url length")
    padded = stripped + "=" * ((4 - len(stripped) % 4) % 4)
    try:
        return base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise JWTError(f"{label} segment is not valid base64url") from exc


def _strict_json_object(raw: bytes, label: str) -> dict[str, Any]:
    """Decode one UTF-8 JSON object and reject duplicate keys and non-objects."""

    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise JWTError(f"{label} contains duplicate field {key!r}")
            result[key] = value
        return result

    try:
        decoded = raw.decode("utf-8")
        parsed = json.loads(decoded, object_pairs_hook=_reject_duplicates)
    except JWTError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JWTError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, dict):
        raise JWTError(f"{label} must be a JSON object")
    return parsed


# ---------------------------------------------------------------------------
# OIDC/JWT verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    """Authenticated OIDC principal safe to pass through authorization code."""

    subject: str
    tenant_id: str | None
    roles: tuple[str, ...]
    scopes: tuple[str, ...]
    issuer: str
    email: str | None
    expiry: float


@dataclass(frozen=True)
class OIDCConfig:
    """Configuration for local compact-JWT verification.

    ``jwks`` accepts either a ``{"keys": [...]}`` document, a list of JWK
    objects, or a mapping of key id to JWK. ``hmac_secrets`` maps key id to a
    shared secret; ``hmac_secret`` is a single-secret convenience for tokens
    without a ``kid`` header.
    """

    issuer: str
    audience: str | tuple[str, ...] | list[str]
    jwks: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None
    hmac_secrets: Mapping[str, str | bytes] | None = None
    hmac_secret: str | bytes | None = None
    allowed_algorithms: tuple[str, ...] = _SUPPORTED_JWT_ALGORITHMS
    leeway_seconds: float = 30.0
    tenant_claim: str = "tenant_id"
    roles_claim: str = "roles"
    scopes_claim: str = "scope"
    email_claim: str = "email"
    require_subject: bool = True
    require_exp: bool = True
    require_iat: bool = False
    min_rsa_key_bits: int = 1024
    max_token_bytes: int = _MAX_TOKEN_BYTES

    def __post_init__(self) -> None:
        if not isinstance(self.issuer, str) or not self.issuer.strip():
            raise SecurityError("OIDC issuer must be a non-empty string")
        audiences = _normalize_audiences(self.audience)
        if not audiences:
            raise SecurityError("OIDC audience must contain at least one value")
        allowed = tuple(dict.fromkeys(self.allowed_algorithms))
        if not allowed:
            raise SecurityError("allowed_algorithms must not be empty")
        for algorithm in allowed:
            if algorithm == "none":
                raise SecurityError("JWT algorithm 'none' is forbidden")
            if algorithm not in _SUPPORTED_JWT_ALGORITHMS:
                raise SecurityError(f"Unsupported JWT algorithm {algorithm!r}")
        if not _is_finite_number(self.leeway_seconds) or float(self.leeway_seconds) < 0:
            raise SecurityError("leeway_seconds must be finite and non-negative")
        if (
            isinstance(self.min_rsa_key_bits, bool)
            or not isinstance(self.min_rsa_key_bits, int)
            or self.min_rsa_key_bits < 512
        ):
            raise SecurityError("min_rsa_key_bits must be an integer of at least 512")
        if (
            isinstance(self.max_token_bytes, bool)
            or not isinstance(self.max_token_bytes, int)
            or self.max_token_bytes < 256
        ):
            raise SecurityError("max_token_bytes must be an integer of at least 256")
        for flag_name in ("require_subject", "require_exp", "require_iat"):
            if not isinstance(getattr(self, flag_name), bool):
                raise SecurityError(f"{flag_name} must be a boolean")
        for claim_name in (
            "tenant_claim",
            "roles_claim",
            "scopes_claim",
            "email_claim",
        ):
            claim = getattr(self, claim_name)
            if not isinstance(claim, str) or not claim.strip():
                raise SecurityError(f"{claim_name} must be a non-empty string")


def _normalize_audiences(audience: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(audience, str):
        values = (audience,)
    elif isinstance(audience, (tuple, list)):
        values = tuple(audience)
    else:
        raise SecurityError("audience must be a string or a sequence of strings")
    normalized: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise SecurityError("audience values must be non-empty strings")
        normalized.append(item.strip())
    return tuple(dict.fromkeys(normalized))


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _numeric_claim(claims: Mapping[str, Any], name: str) -> float | None:
    if name not in claims:
        return None
    value = claims[name]
    if not _is_finite_number(value):
        raise JWTError(f"JWT claim {name!r} must be a finite number")
    return float(value)


def _string_claim(claims: Mapping[str, Any], name: str, *, max_length: int = 512) -> str | None:
    if name not in claims or claims[name] is None:
        return None
    value = claims[name]
    if not isinstance(value, str) or not value.strip():
        raise JWTError(f"JWT claim {name!r} must be a non-empty string")
    stripped = value.strip()
    if len(stripped) > max_length:
        raise JWTError(f"JWT claim {name!r} exceeds {max_length} characters")
    return stripped


def _list_claim(claims: Mapping[str, Any], name: str) -> tuple[str, ...]:
    if name not in claims or claims[name] is None:
        return ()
    raw = claims[name]
    if isinstance(raw, str):
        items = raw.split()
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise JWTError(f"JWT claim {name!r} must be a string or a list of strings")
    if len(items) > 64:
        raise JWTError(f"JWT claim {name!r} has too many values")
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise JWTError(f"JWT claim {name!r} must contain non-empty strings")
        value = item.strip()
        if len(value) > 64:
            raise JWTError(f"JWT claim {name!r} contains an overlong value")
        cleaned.append(value)
    return tuple(sorted(set(cleaned)))


def _normalize_jwks(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any]]:
    """Return a mapping of key id to RSA JWK from common JWKS shapes."""
    if source is None:
        return {}
    raw_keys: list[Any]
    if isinstance(source, Mapping):
        if "keys" in source:
            raw_keys = list(source.get("keys") or [])
        elif source and all(isinstance(v, Mapping) for v in source.values()):
            # Already keyed by kid; validate shapes below.
            out: dict[str, Mapping[str, Any]] = {}
            for mapping_kid, jwk in source.items():
                if (
                    not isinstance(mapping_kid, str)
                    or not mapping_kid.strip()
                    or not isinstance(jwk, Mapping)
                ):
                    raise JWTError("JWKS mapping must map non-empty key ids to JWK objects")
                out[mapping_kid] = dict(jwk)
            return out
        else:
            raise JWTError("JWKS document must contain a 'keys' list")
    elif isinstance(source, (list, tuple)):
        raw_keys = list(source)
    else:
        raise JWTError("JWKS must be a mapping or a sequence of JWK objects")
    result: dict[str, Mapping[str, Any]] = {}
    for jwk in raw_keys:
        if not isinstance(jwk, Mapping):
            continue
        if jwk.get("kty") != "RSA":
            continue
        use = jwk.get("use")
        if use is not None and use != "sig":
            continue
        raw_kid = jwk.get("kid")
        if not isinstance(raw_kid, str) or not raw_kid.strip():
            continue
        if raw_kid in result:
            raise JWTError(f"JWKS contains duplicate key id {raw_kid!r}")
        result[raw_kid] = dict(jwk)
    return result


class _JWKSFetcher(Protocol):
    def __call__(self, url: str, timeout: float) -> Any: ...


def _http_get_json(url: str, timeout: float) -> Any:
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "CausalStream/0.2"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310  # nosec B310 - URL scheme checked
        if getattr(response, "status", 200) != 200:
            raise JWKSFetchError(f"JWKS endpoint returned HTTP {response.status}")
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise JWKSFetchError("JWKS document exceeds 1 MB")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JWKSFetchError("JWKS endpoint returned invalid JSON") from exc


class JWKSCache:
    """Bounded, TTL-cached JWKS fetcher with key-id lookup."""

    def __init__(
        self,
        url: str,
        *,
        timeout_seconds: float = 5.0,
        ttl_seconds: float = 300.0,
        max_keys: int = 100,
        fetcher: _JWKSFetcher | None = None,
        allow_insecure_http: bool = False,
    ) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            raise SecurityError("JWKS URL must be an absolute http(s) URL")
        if parsed.scheme == "http" and not allow_insecure_http:
            raise SecurityError("JWKS URL must use https unless allow_insecure_http is enabled")
        if not _is_finite_number(timeout_seconds) or not 0 < float(timeout_seconds) <= 60:
            raise SecurityError("timeout_seconds must be in (0, 60]")
        if not _is_finite_number(ttl_seconds) or float(ttl_seconds) <= 0:
            raise SecurityError("ttl_seconds must be finite and positive")
        if isinstance(max_keys, bool) or not isinstance(max_keys, int) or max_keys < 1:
            raise SecurityError("max_keys must be a positive integer")
        self.url = url
        self.timeout_seconds = float(timeout_seconds)
        self.ttl_seconds = float(ttl_seconds)
        self.max_keys = max_keys
        self._fetcher: _JWKSFetcher = fetcher or _http_get_json
        self._lock = threading.RLock()
        self._keys: dict[str, Mapping[str, Any]] = {}
        self._expires_at: float = 0.0
        self._last_error: str | None = None
        self.refresh_count = 0

    def _fetch_locked(self) -> None:
        try:
            document = self._fetcher(self.url, self.timeout_seconds)
        except JWKSFetchError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize transport failures
            self._last_error = str(exc)
            raise JWKSFetchError(f"Cannot fetch JWKS: {exc}") from exc
        keys = _normalize_jwks(document)
        if not keys:
            self._last_error = "no usable RSA signing keys"
            raise JWKSFetchError("JWKS document contains no usable RSA signing keys")
        if len(keys) > self.max_keys:
            keys = dict(list(keys.items())[: self.max_keys])
        self._keys = keys
        # Cache TTL is measured with the monotonic clock.
        self._expires_at = time.monotonic() + self.ttl_seconds
        self._last_error = None
        self.refresh_count += 1

    def get_keys(self, *, force_refresh: bool = False) -> dict[str, Mapping[str, Any]]:
        """Return cached keys, refreshing on first use, TTL expiry or force."""
        with self._lock:
            now = time.monotonic()
            if force_refresh or not self._keys or now >= self._expires_at:
                self._fetch_locked()
            return dict(self._keys)

    def get_key(self, kid: str) -> Mapping[str, Any] | None:
        """Return one key by id, refreshing once if the key id is unknown."""
        if not isinstance(kid, str) or not kid:
            raise JWKSFetchError("JWKS key id must be a non-empty string")
        with self._lock:
            if not self._keys or time.monotonic() >= self._expires_at:
                self._fetch_locked()
            key = self._keys.get(kid)
            if key is not None:
                return key
            # A key rotation may have added the key after our last fetch.
            self._fetch_locked()
            return self._keys.get(kid)

    def clear(self) -> None:
        """Drop cached keys so the next call fetches again."""
        with self._lock:
            self._keys = {}
            self._expires_at = 0.0

    @property
    def last_error(self) -> str | None:
        """Last fetch error message, if any."""
        with self._lock:
            return self._last_error


def _decode_rsa_jwk(jwk: Mapping[str, Any], *, min_bits: int) -> tuple[int, int]:
    if jwk.get("kty") != "RSA":
        raise JWTError("JWT signing key is not an RSA key")
    if jwk.get("use") not in (None, "sig"):
        raise JWTError("JWT signing key is not authorized for signatures")
    n_raw = jwk.get("n")
    e_raw = jwk.get("e")
    if not isinstance(n_raw, str) or not isinstance(e_raw, str) or not n_raw or not e_raw:
        raise JWTError("RSA JWK is missing modulus or exponent")
    n = int.from_bytes(b64url_decode(n_raw, label="JWK modulus"), "big")
    e = int.from_bytes(b64url_decode(e_raw, label="JWK exponent"), "big")
    if n.bit_length() < min_bits:
        raise JWTError(f"RSA key is smaller than the required {min_bits} bits")
    if e < 3 or e % 2 == 0:
        raise JWTError("RSA public exponent is invalid")
    return n, e


def _resolve_hmac_key(header: Mapping[str, Any], config: OIDCConfig) -> bytes:
    secrets_map: dict[str, str | bytes] = dict(config.hmac_secrets or {})
    if config.hmac_secret is not None:
        secrets_map.setdefault("__single__", config.hmac_secret)
    kid = header.get("kid")
    if kid is not None:
        if not isinstance(kid, str) or not kid.strip():
            raise JWTError("JWT header 'kid' must be a non-empty string")
        if kid not in secrets_map:
            raise JWTError(f"Unknown JWT signing key id {kid!r}")
        raw = secrets_map[kid]
    else:
        if len(secrets_map) != 1:
            raise JWTError("JWT header must include 'kid' when multiple HMAC keys are configured")
        raw = next(iter(secrets_map.values()))
    if isinstance(raw, str):
        secret = raw.encode("utf-8")
    elif isinstance(raw, (bytes, bytearray)):
        secret = bytes(raw)
    else:
        raise JWTError("Configured HMAC secret must be a string or bytes")
    if len(secret) < _MIN_HMAC_SECRET_BYTES:
        raise JWTError(
            f"Configured HMAC secret must contain at least {_MIN_HMAC_SECRET_BYTES} bytes"
        )
    return secret


def _collect_rsa_keys(
    config: OIDCConfig, jwks_cache: JWKSCache | None
) -> dict[str, Mapping[str, Any]]:
    keys = _normalize_jwks(config.jwks)
    if jwks_cache is not None:
        for kid, jwk in jwks_cache.get_keys().items():
            keys.setdefault(kid, jwk)
    return keys


def _resolve_rsa_key(
    header: Mapping[str, Any],
    config: OIDCConfig,
    jwks_cache: JWKSCache | None,
) -> tuple[int, int]:
    alg = str(header.get("alg"))
    kid = header.get("kid")
    if kid is not None and (not isinstance(kid, str) or not kid.strip()):
        raise JWTError("JWT header 'kid' must be a non-empty string")
    keys = _collect_rsa_keys(config, jwks_cache)
    cached_key: Mapping[str, Any] | None = None
    if isinstance(kid, str):
        if kid not in keys and jwks_cache is not None:
            cached_key = jwks_cache.get_key(kid)
            if cached_key is not None:
                keys[kid] = cached_key
        if kid not in keys:
            raise JWTError(f"Unknown JWT signing key id {kid!r}")
        jwk = keys[kid]
    else:
        if len(keys) != 1:
            raise JWTError("JWT header must include 'kid' when multiple or no RSA keys exist")
        jwk = next(iter(keys.values()))
    if jwk.get("alg") not in (None, alg):
        raise JWTError("RSA JWK algorithm does not match the JWT header")
    return _decode_rsa_jwk(jwk, min_bits=config.min_rsa_key_bits)


def _verify_signature(
    signing_input: bytes,
    signature_segment: str,
    header: Mapping[str, Any],
    config: OIDCConfig,
    jwks_cache: JWKSCache | None,
) -> None:
    alg = str(header.get("alg"))
    signature = b64url_decode(signature_segment, label="signature")
    if alg in _HMAC_HASHES:
        secret = _resolve_hmac_key(header, config)
        expected = hmac.new(secret, signing_input, _HMAC_HASHES[alg]).digest()
        if not hmac.compare_digest(expected, signature):
            raise JWTError("JWT HMAC signature verification failed")
        return
    if alg in _RSA_HASHES:
        n, e = _resolve_rsa_key(header, config, jwks_cache)
        modulus_len = (n.bit_length() + 7) // 8
        if len(signature) != modulus_len:
            raise JWTError("JWT RSA signature length does not match the signing key")
        signature_int = int.from_bytes(signature, "big")
        if signature_int >= n:
            raise JWTError("JWT RSA signature is not a valid integer for the key")
        encoded = pow(signature_int, e, n).to_bytes(modulus_len, "big")
        digest = _RSA_HASHES[alg](signing_input).digest()
        digest_info = _RSA_DIGEST_INFO[alg] + digest
        padding_len = modulus_len - len(digest_info) - 3
        if padding_len < 8:
            raise JWTError("RSA key is too small for the selected digest")
        expected = b"\x00\x01" + (b"\xff" * padding_len) + b"\x00" + digest_info
        if not hmac.compare_digest(encoded, expected):
            raise JWTError("JWT RSA signature verification failed")
        return
    raise JWTError(f"Unsupported JWT algorithm {alg!r}")


def verify_jwt(
    token: str,
    config: OIDCConfig,
    *,
    jwks_cache: JWKSCache | None = None,
    now: float | None = None,
) -> Principal:
    """Verify a compact JWT and return a normalized :class:`Principal`.

    Raises :class:`JWTError` for any malformed token, disallowed algorithm,
    unknown key id, bad signature or failed claim check.
    """
    if not isinstance(token, str):
        raise JWTError("JWT must be a string")
    if not token or len(token.encode("utf-8")) > config.max_token_bytes:
        raise JWTError("JWT is empty or exceeds the maximum token size")
    if token != token.strip() or any(ch.isspace() for ch in token):
        raise JWTError("JWT must not contain whitespace")
    parts = token.split(".")
    if len(parts) != 3 or any(not part for part in parts):
        raise JWTError("JWT must have three non-empty dot-separated segments")
    header_segment, payload_segment, signature_segment = parts
    header = _strict_json_object(b64url_decode(header_segment, label="JWT header"), "JWT header")
    alg = header.get("alg")
    if not isinstance(alg, str) or not alg:
        raise JWTError("JWT header must contain a string 'alg'")
    if alg.lower() == "none":
        raise JWTError("JWT algorithm 'none' is forbidden")
    if alg not in _SUPPORTED_JWT_ALGORITHMS:
        raise JWTError(f"Unsupported JWT algorithm {alg!r}")
    if alg not in config.allowed_algorithms:
        raise JWTError(f"JWT algorithm {alg!r} is not allowed by configuration")
    typ = header.get("typ")
    if typ is not None and (not isinstance(typ, str) or typ.upper() not in {"JWT", "AT+JWT"}):
        raise JWTError("JWT header 'typ' is not supported")
    if "crit" in header and header["crit"]:
        raise JWTError("JWT header contains unsupported critical extensions")
    if "b64" in header and header["b64"] is not True:
        raise JWTError("JWT unencoded payloads (b64=false) are not supported")
    signing_input = f"{header_segment}.{payload_segment}".encode("ascii")
    _verify_signature(signing_input, signature_segment, header, config, jwks_cache)

    claims = _strict_json_object(b64url_decode(payload_segment, label="JWT payload"), "JWT payload")
    current = time.time() if now is None else now
    if not _is_finite_number(current) or float(current) < 0:
        raise JWTError("Verification time must be a finite non-negative number")
    current_f = float(current)
    leeway = float(config.leeway_seconds)

    issuer = claims.get("iss")
    if not isinstance(issuer, str) or issuer != config.issuer:
        raise JWTError("JWT issuer does not match the configured issuer")
    expected_audiences = _normalize_audiences(config.audience)
    token_aud = claims.get("aud")
    if isinstance(token_aud, str):
        token_audiences = {token_aud}
    elif isinstance(token_aud, list) and token_aud and all(isinstance(v, str) for v in token_aud):
        token_audiences = set(token_aud)
    else:
        raise JWTError("JWT 'aud' claim is missing or invalid")
    if token_audiences.isdisjoint(expected_audiences):
        raise JWTError("JWT audience does not include the configured audience")

    exp = _numeric_claim(claims, "exp")
    if exp is None:
        if config.require_exp:
            raise JWTError("JWT is missing required 'exp' claim")
    elif current_f >= exp + leeway:
        raise JWTError("JWT has expired")
    nbf = _numeric_claim(claims, "nbf")
    if nbf is not None and current_f + leeway < nbf:
        raise JWTError("JWT is not valid yet (nbf)")
    iat = _numeric_claim(claims, "iat")
    if iat is None:
        if config.require_iat:
            raise JWTError("JWT is missing required 'iat' claim")
    elif iat > current_f + leeway:
        raise JWTError("JWT 'iat' claim is in the future")

    raw_sub = claims.get("sub")
    if raw_sub is None or (isinstance(raw_sub, str) and not raw_sub.strip()):
        if config.require_subject:
            raise JWTError("JWT is missing required 'sub' claim")
        subject = ""
    elif not isinstance(raw_sub, str):
        raise JWTError("JWT 'sub' claim must be a string")
    else:
        subject = raw_sub.strip()
        if len(subject) > 256:
            raise JWTError("JWT 'sub' claim exceeds 256 characters")

    tenant_id = _string_claim(claims, config.tenant_claim, max_length=128)
    email = _string_claim(claims, config.email_claim, max_length=320)
    roles = _list_claim(claims, config.roles_claim)
    scopes = tuple(scope.lower() for scope in _list_claim(claims, config.scopes_claim))

    return Principal(
        subject=subject,
        tenant_id=tenant_id,
        roles=roles,
        scopes=tuple(sorted(set(scopes))),
        issuer=issuer,
        email=email,
        expiry=float(exp if exp is not None else current_f + config.leeway_seconds),
    )


class OIDCTokenVerifier:
    """Convenience wrapper binding an :class:`OIDCConfig` and optional cache."""

    def __init__(self, config: OIDCConfig, *, jwks_cache: JWKSCache | None = None) -> None:
        self.config = config
        self.jwks_cache = jwks_cache

    def verify(self, token: str, *, now: float | None = None) -> Principal:
        """Verify ``token`` with the bound configuration."""
        return verify_jwt(token, self.config, jwks_cache=self.jwks_cache, now=now)


# ---------------------------------------------------------------------------
# RBAC and separation of duties
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccessDecision:
    """Authorization decision with a stable machine-readable status and reason."""

    allowed: bool
    reason: str
    action: str
    required_scope: str | None = None
    matched_roles: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.allowed

    def as_dict(self) -> dict[str, Any]:
        """Serialize the decision for audit logs without any token material."""
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "action": self.action,
            "required_scope": self.required_scope,
            "matched_roles": list(self.matched_roles),
        }


# Roles map to CausalStream scopes. Approver deliberately does not receive the
# admin scope: approval actions are granted by the role table below so key and
# tenant administration stay with administrators.
ROLE_SCOPES: dict[str, tuple[str, ...]] = {
    "viewer": ("read",),
    "analyst": ("read", "ope"),
    "operator": ("read", "rank", "events", "ope", "features"),
    "approver": ("read", "ope"),
    "admin": CAUSALSTREAM_SCOPES,
    "service": ("rank", "events", "ope", "features"),
}

ACTION_SCOPES: dict[str, str] = {
    "policy:read": "read",
    "policy:register": "admin",
    "policy:approve": "admin",
    "policy:reject": "admin",
    "rank:serve": "rank",
    "events:ingest": "events",
    "feature:read": "read",
    "feature:write": "features",
    "catalog:write": "admin",
    "ope:evaluate": "ope",
    "ope:slate": "ope",
    "evidence:export": "ope",
    "rollout:advance": "admin",
    "rollout:rollback": "admin",
    "rollout:reset": "admin",
    "key:create": "admin",
    "key:revoke": "admin",
    "audit:read": "admin",
    "audit:export": "admin",
    "incident:manage": "admin",
}

# Actions that a non-admin role may perform without the admin scope.
ACTION_ROLES: dict[str, tuple[str, ...]] = {
    "policy:approve": ("approver",),
    "policy:reject": ("approver",),
}

_APPROVAL_ACTIONS = frozenset({"policy:approve", "policy:reject"})


def effective_scopes(principal: Principal) -> frozenset[str]:
    """Return the least-privilege union of role scopes and explicit valid scopes."""
    scopes: set[str] = set()
    for role in principal.roles:
        for scope in ROLE_SCOPES.get(role, ()):
            if scope in CAUSALSTREAM_SCOPES:
                scopes.add(scope)
    for scope in principal.scopes:
        normalized = scope.strip().lower()
        if normalized in CAUSALSTREAM_SCOPES:
            scopes.add(normalized)
    if "admin" in scopes or "admin" in principal.roles:
        return frozenset(CAUSALSTREAM_SCOPES)
    return frozenset(scopes)


def has_scope(principal: Principal, scope: str) -> bool:
    """Return whether the principal has ``scope`` through roles or token scopes."""
    normalized = scope.strip().lower()
    return normalized in effective_scopes(principal)


def _known_roles(principal: Principal) -> tuple[str, ...]:
    return tuple(sorted({role for role in principal.roles if role in ROLE_SCOPES}))


def authorize(
    principal: Principal,
    action: str,
    *,
    resource_tenant_id: str | None = None,
) -> AccessDecision:
    """Authorize one product action for a principal.

    Tenant binding is checked first. Admin role or admin scope grants a full
    override across CausalStream actions (but not across tenant boundaries).
    The ``approver`` role may approve/reject policies without holding the
    admin scope. Unknown actions and unknown roles fail closed.
    """
    if not isinstance(principal, Principal):
        return AccessDecision(False, "invalid principal", action)
    if not isinstance(action, str) or action not in ACTION_SCOPES:
        return AccessDecision(False, f"unknown action {action!r}", str(action))
    if resource_tenant_id is not None:
        if principal.tenant_id is None:
            return AccessDecision(False, "principal has no tenant binding", action)
        if principal.tenant_id != resource_tenant_id:
            return AccessDecision(
                False,
                "principal tenant does not match the requested tenant",
                action,
                ACTION_SCOPES[action],
            )
    required_scope = ACTION_SCOPES[action]
    scopes = effective_scopes(principal)
    known_roles = _known_roles(principal)
    if "admin" in scopes or "admin" in principal.roles:
        return AccessDecision(
            True,
            "admin override",
            action,
            required_scope,
            ("admin",) if "admin" in principal.roles else (),
        )
    role_matches = tuple(role for role in ACTION_ROLES.get(action, ()) if role in principal.roles)
    if role_matches:
        return AccessDecision(
            True,
            f"role {role_matches[0]!r} authorizes {action}",
            action,
            required_scope,
            role_matches,
        )
    if required_scope in scopes:
        return AccessDecision(
            True,
            f"scope {required_scope!r} authorizes {action}",
            action,
            required_scope,
        )
    if not known_roles and not scopes:
        return AccessDecision(
            False,
            f"no recognized role or scope for action {action!r}",
            action,
            required_scope,
        )
    return AccessDecision(
        False,
        f"missing required scope {required_scope!r} or role for action {action!r}",
        action,
        required_scope,
    )


def _normalized_identity(value: str) -> str:
    normalized = value.strip().casefold()
    for prefix in ("customer:", "oidc:", "user:"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
    return normalized.strip()


def _registrant_matches(principal: Principal, registered_by: str | None) -> bool:
    if registered_by is None or not registered_by.strip():
        return False
    candidate = _normalized_identity(registered_by)
    identities = {_normalized_identity(principal.subject)}
    if principal.email:
        identities.add(_normalized_identity(principal.email))
    identities.discard("")
    return candidate in identities


def can_approve(
    principal: Principal,
    registered_by: str | None,
    action: str = "policy:approve",
    *,
    resource_tenant_id: str | None = None,
    allow_break_glass: bool = False,
) -> AccessDecision:
    """Check authorization plus separation of duties for a policy decision.

    A registrant cannot approve or reject their own policy version, including
    when they are an administrator. ``allow_break_glass=True`` requires admin
    scope and returns an explicit auditable override reason. A missing
    registrant identity fails closed by default.
    """
    if action not in _APPROVAL_ACTIONS:
        return AccessDecision(False, f"action {action!r} is not an approval action", action)
    decision = authorize(principal, action, resource_tenant_id=resource_tenant_id)
    if not decision.allowed:
        return decision
    if registered_by is None or not registered_by.strip():
        return AccessDecision(
            False,
            "separation of duties: registrant identity is required for approval",
            action,
            decision.required_scope,
            decision.matched_roles,
        )
    if _registrant_matches(principal, registered_by):
        if allow_break_glass and has_scope(principal, "admin"):
            return AccessDecision(
                True,
                "admin break-glass override: registrant self-approval",
                action,
                decision.required_scope,
                decision.matched_roles,
            )
        return AccessDecision(
            False,
            "separation of duties: registrant cannot approve their own policy version",
            action,
            decision.required_scope,
            decision.matched_roles,
        )
    return AccessDecision(
        True,
        f"allowed ({decision.reason}); registrant differs from approver",
        action,
        decision.required_scope,
        decision.matched_roles,
    )


def serialize_principal(principal: Principal) -> dict[str, Any]:
    """Return an audit-safe principal dictionary (no token, signature or claims)."""
    return {
        "subject": principal.subject,
        "tenant_id": principal.tenant_id,
        "roles": list(principal.roles),
        "scopes": list(principal.scopes),
        "issuer": principal.issuer,
        "email": principal.email,
        "expiry": principal.expiry,
    }


audit_safe_principal = serialize_principal


# ---------------------------------------------------------------------------
# API-key lifecycle, rotation, hashing and constant-time comparison
# ---------------------------------------------------------------------------


_KEY_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{1,15}$")
_KEY_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


@dataclass(frozen=True)
class ApiKeyLifecycleRecord:
    """Non-secret lifecycle metadata for one customer or Ops API key."""

    key_id: str
    prefix: str
    issued_at: float
    expires_at: float | None = None
    rotated_at: float | None = None
    grace_until: float | None = None
    revoked_at: float | None = None
    replacement_key_id: str | None = None
    scopes: tuple[str, ...] = ()

    def public_dict(self) -> dict[str, Any]:
        """Serialize non-secret metadata for API responses and audits."""
        return {
            "key_id": self.key_id,
            "prefix": self.prefix,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "rotated_at": self.rotated_at,
            "grace_until": self.grace_until,
            "revoked_at": self.revoked_at,
            "replacement_key_id": self.replacement_key_id,
            "scopes": list(self.scopes),
        }


@dataclass(frozen=True)
class KeyLifecycleDecision:
    """Result of evaluating API-key lifecycle metadata at one instant."""

    active: bool
    status: Literal["active", "grace", "rotated", "expired", "revoked", "not_yet_valid", "invalid"]
    reason: str
    key_id: str = ""


@dataclass(frozen=True)
class KeyRotationOutcome:
    """Result of rotating one API key, including the one-time new secret."""

    previous: ApiKeyLifecycleRecord
    replacement: ApiKeyLifecycleRecord
    secret: str
    secret_hash: str


def _validate_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not _KEY_PREFIX_RE.fullmatch(prefix):
        raise KeyLifecycleError(
            "key prefix must match ^[a-z][a-z0-9_]{1,15}$ (for example cs_live)"
        )
    return prefix


def generate_key_id() -> str:
    """Generate a random, non-secret key identifier."""
    return "key_" + secrets.token_hex(6)


def generate_api_secret(prefix: str = "cs_live", *, nbytes: int = 32) -> str:
    """Generate a high-entropy API secret with an explicit environment prefix."""
    safe_prefix = _validate_prefix(prefix)
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or not 16 <= nbytes <= 64:
        raise KeyLifecycleError("nbytes must be an integer in [16, 64]")
    return f"{safe_prefix}_{secrets.token_urlsafe(nbytes)}"


def split_api_secret(
    secret: str, *, allowed_prefixes: Collection[str] = ("cs_live", "cs_test", "cs_ops")
) -> tuple[str, str] | None:
    """Split ``<prefix>_<token>`` into prefix and token, or return ``None``."""
    if not isinstance(secret, str):
        return None
    for prefix in sorted(allowed_prefixes, key=len, reverse=True):
        marker = prefix + "_"
        if secret.startswith(marker) and len(secret) > len(marker):
            return prefix, secret[len(marker) :]
    return None


def hash_api_secret(secret: str) -> str:
    """Return the lowercase SHA-256 hex digest stored for an API secret."""
    if not isinstance(secret, str) or not secret or len(secret) > 4096:
        raise KeyLifecycleError("API secret must be a non-empty string of at most 4096 characters")
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def verify_api_secret(secret: str, stored_hash: str) -> bool:
    """Compare an API secret with its stored SHA-256 digest in constant time."""
    if not isinstance(secret, str) or not secret or len(secret) > 4096:
        return False
    if not isinstance(stored_hash, str) or not _HEX_SHA256_RE.fullmatch(stored_hash):
        return False
    candidate = hashlib.sha256(secret.encode("utf-8")).hexdigest()
    return hmac.compare_digest(candidate, stored_hash)


def create_key_lifecycle_record(
    *,
    now: float,
    scopes: Sequence[str] = (),
    prefix: str = "cs_live",
    ttl_seconds: float | None = None,
    key_id: str | None = None,
) -> ApiKeyLifecycleRecord:
    """Create validated lifecycle metadata for a new API key."""
    safe_prefix = _validate_prefix(prefix)
    if not _is_finite_number(now) or float(now) < 0:
        raise KeyLifecycleError("now must be a finite non-negative timestamp")
    expires_at: float | None = None
    if ttl_seconds is not None:
        if not _is_finite_number(ttl_seconds) or float(ttl_seconds) <= 0:
            raise KeyLifecycleError("ttl_seconds must be finite and positive")
        expires_at = float(now) + float(ttl_seconds)
    if isinstance(scopes, str):
        raise KeyLifecycleError("scopes must be a sequence of scope names, not a string")
    normalized_scopes = tuple(sorted({str(scope).strip().lower() for scope in scopes if scope}))
    if any(scope not in CAUSALSTREAM_SCOPES for scope in normalized_scopes):
        raise KeyLifecycleError("scopes must be recognized CausalStream scopes")
    identifier = key_id or generate_key_id()
    if not _KEY_ID_RE.fullmatch(identifier):
        raise KeyLifecycleError("key_id must match ^[A-Za-z0-9_-]{4,64}$")
    return ApiKeyLifecycleRecord(
        key_id=identifier,
        prefix=safe_prefix,
        issued_at=float(now),
        expires_at=expires_at,
        scopes=normalized_scopes,
    )


def _valid_optional_ts(value: float | None) -> bool:
    return value is None or (_is_finite_number(value) and float(value) >= 0)


def evaluate_key_lifecycle(
    record: ApiKeyLifecycleRecord,
    *,
    now: float | None = None,
    clock_skew_seconds: float = 0.0,
) -> KeyLifecycleDecision:
    """Evaluate whether a key is active, in rotation grace, or inactive."""
    current = time.time() if now is None else now
    if not _is_finite_number(current) or float(current) < 0:
        return KeyLifecycleDecision(False, "invalid", "invalid clock value", record.key_id)
    if not _is_finite_number(clock_skew_seconds) or float(clock_skew_seconds) < 0:
        return KeyLifecycleDecision(False, "invalid", "invalid clock skew", record.key_id)
    skew = float(clock_skew_seconds)
    current_f = float(current)
    if (
        not isinstance(record.key_id, str)
        or not _KEY_ID_RE.fullmatch(record.key_id)
        or not isinstance(record.prefix, str)
        or not _KEY_PREFIX_RE.fullmatch(record.prefix)
        or not _is_finite_number(record.issued_at)
        or float(record.issued_at) < 0
        or not _valid_optional_ts(record.expires_at)
        or not _valid_optional_ts(record.rotated_at)
        or not _valid_optional_ts(record.grace_until)
        or not _valid_optional_ts(record.revoked_at)
    ):
        return KeyLifecycleDecision(
            False, "invalid", "invalid key lifecycle metadata", record.key_id
        )
    if record.revoked_at is not None:
        return KeyLifecycleDecision(False, "revoked", "key has been revoked", record.key_id)
    if current_f + skew < float(record.issued_at):
        return KeyLifecycleDecision(False, "not_yet_valid", "key is not valid yet", record.key_id)
    if record.expires_at is not None and current_f >= float(record.expires_at) + skew:
        return KeyLifecycleDecision(False, "expired", "key has expired", record.key_id)
    if record.rotated_at is not None:
        if record.grace_until is not None and current_f < float(record.grace_until) + skew:
            return KeyLifecycleDecision(
                True,
                "grace",
                "rotated key accepted during grace period",
                record.key_id,
            )
        return KeyLifecycleDecision(
            False,
            "rotated",
            "key has been rotated and its grace period ended",
            record.key_id,
        )
    return KeyLifecycleDecision(True, "active", "key is active", record.key_id)


def plan_key_rotation(
    previous: ApiKeyLifecycleRecord,
    *,
    now: float,
    grace_seconds: float = 86_400.0,
    max_grace_seconds: float = 30 * 86_400.0,
    ttl_seconds: float | None = None,
    prefix: str | None = None,
    scopes: Sequence[str] | None = None,
    new_key_id: str | None = None,
) -> tuple[ApiKeyLifecycleRecord, ApiKeyLifecycleRecord]:
    """Plan a key rotation with a bounded overlap/grace window.

    Returns ``(updated_previous, replacement)``. The previous key is marked
    rotated and remains valid only until ``now + grace_seconds``.
    """
    if not _is_finite_number(now) or float(now) < 0:
        raise KeyLifecycleError("now must be a finite non-negative timestamp")
    if not _is_finite_number(grace_seconds) or float(grace_seconds) < 0:
        raise KeyLifecycleError("grace_seconds must be finite and non-negative")
    if not _is_finite_number(max_grace_seconds) or float(max_grace_seconds) <= 0:
        raise KeyLifecycleError("max_grace_seconds must be finite and positive")
    if float(grace_seconds) > float(max_grace_seconds):
        raise KeyLifecycleError(
            f"grace_seconds must not exceed max_grace_seconds ({max_grace_seconds})"
        )
    decision = evaluate_key_lifecycle(previous, now=float(now))
    if not decision.active:
        raise KeyLifecycleError(f"cannot rotate inactive key: {decision.reason}")
    if previous.rotated_at is not None:
        raise KeyLifecycleError("key is already rotated")
    new_identifier = new_key_id or generate_key_id()
    if new_identifier == previous.key_id:
        raise KeyLifecycleError("replacement key id must differ from the previous key id")
    replacement = create_key_lifecycle_record(
        now=float(now),
        scopes=tuple(scopes) if scopes is not None else previous.scopes,
        prefix=prefix or previous.prefix,
        ttl_seconds=ttl_seconds,
        key_id=new_identifier,
    )
    updated_previous = replace(
        previous,
        rotated_at=float(now),
        grace_until=float(now) + float(grace_seconds),
        replacement_key_id=replacement.key_id,
    )
    return updated_previous, replacement


def rotate_api_key(
    previous: ApiKeyLifecycleRecord,
    *,
    now: float | None = None,
    grace_seconds: float = 86_400.0,
    max_grace_seconds: float = 30 * 86_400.0,
    ttl_seconds: float | None = None,
    prefix: str | None = None,
    scopes: Sequence[str] | None = None,
) -> KeyRotationOutcome:
    """Create a rotated key record and one-time secret in a single call."""
    current = time.time() if now is None else now
    old_record, new_record = plan_key_rotation(
        previous,
        now=current,
        grace_seconds=grace_seconds,
        max_grace_seconds=max_grace_seconds,
        ttl_seconds=ttl_seconds,
        prefix=prefix,
        scopes=scopes,
    )
    secret = generate_api_secret(new_record.prefix)
    return KeyRotationOutcome(
        previous=old_record,
        replacement=new_record,
        secret=secret,
        secret_hash=hash_api_secret(secret),
    )


# ---------------------------------------------------------------------------
# ASGI body-size limit middleware
# ---------------------------------------------------------------------------


ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
ASGIScope = dict[str, Any]


class BodySizeLimitMiddleware:
    """ASGI middleware that rejects oversized request bodies with JSON 413.

    Content-Length is checked before reading any body bytes. When a body is
    streamed or Content-Length is absent, chunks are buffered up to the limit;
    the first chunk that would exceed the limit stops reading immediately and
    returns 413 without invoking the downstream application. Memory use is
    bounded by ``max_bytes`` plus at most one received chunk.
    """

    def __init__(
        self,
        app: Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]],
        *,
        max_bytes: int = 1_048_576,
        exempt_paths: Collection[str] = (),
        exempt_prefixes: Collection[str] = (),
        max_chunks: int = 100_000,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise SecurityError("max_bytes must be a positive integer")
        if isinstance(max_chunks, bool) or not isinstance(max_chunks, int) or max_chunks < 1:
            raise SecurityError("max_chunks must be a positive integer")
        for pattern in [*exempt_paths, *exempt_prefixes]:
            if not isinstance(pattern, str) or not pattern.startswith("/"):
                raise SecurityError("exempt paths and prefixes must start with '/'")
        self.app = app
        self.max_bytes = max_bytes
        self.exempt_paths = frozenset(exempt_paths)
        self.exempt_prefixes = tuple(exempt_prefixes)
        self.max_chunks = max_chunks

    def is_exempt(self, path: str) -> bool:
        """Return whether a request path bypasses the body-size limit."""
        return path in self.exempt_paths or any(
            path.startswith(prefix) for prefix in self.exempt_prefixes
        )

    async def _send_json(
        self,
        send: ASGISend,
        status: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Sequence[tuple[bytes, bytes]] = (),
    ) -> None:
        body = json.dumps(dict(payload), separators=(",", ":")).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            *extra_headers,
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    def _content_length(self, scope: ASGIScope) -> int | None:
        values: list[str] = []
        for name, raw in scope.get("headers", ()):
            name_bytes = name.encode("latin-1") if isinstance(name, str) else bytes(name)
            raw_bytes = raw.encode("latin-1") if isinstance(raw, str) else bytes(raw)
            if name_bytes.lower() == b"content-length":
                try:
                    values.append(raw_bytes.decode("ascii"))
                except UnicodeDecodeError as exc:
                    raise SecurityError("Invalid Content-Length header") from exc
        if not values:
            return None
        normalized = [value.strip() for value in values]
        if len(set(normalized)) != 1 or not normalized[0].isdigit():
            raise SecurityError("Invalid Content-Length header")
        length = int(normalized[0])
        if length < 0:
            raise SecurityError("Invalid Content-Length header")
        return length

    async def __call__(self, scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        if self.is_exempt(path):
            await self.app(scope, receive, send)
            return
        try:
            content_length = self._content_length(scope)
        except SecurityError as exc:
            await self._send_json(send, 400, {"detail": str(exc)})
            return
        if content_length is not None and content_length > self.max_bytes:
            await self._send_json(
                send,
                413,
                {"detail": f"Request body exceeds maximum size of {self.max_bytes} bytes"},
                extra_headers=[(b"connection", b"close")],
            )
            return

        chunks = bytearray()
        chunk_count = 0
        body_complete = False
        while not body_complete:
            message = await receive()
            message_type = message.get("type")
            if message_type == "http.disconnect":
                # The client disconnected before sending the complete body.
                return
            if message_type != "http.request":
                await self._send_json(send, 400, {"detail": "Malformed request body message"})
                return
            chunk_count += 1
            if chunk_count > self.max_chunks:
                await self._send_json(send, 413, {"detail": "Request body has too many chunks"})
                return
            chunk = message.get("body", b"")
            if not isinstance(chunk, (bytes, bytearray)):
                await self._send_json(send, 400, {"detail": "Malformed request body chunk"})
                return
            if len(chunks) + len(chunk) > self.max_bytes:
                await self._send_json(
                    send,
                    413,
                    {"detail": f"Request body exceeds maximum size of {self.max_bytes} bytes"},
                    extra_headers=[(b"connection", b"close")],
                )
                return
            chunks.extend(chunk)
            body_complete = not bool(message.get("more_body", False))

        buffered = bytes(chunks)
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


# ---------------------------------------------------------------------------
# Failed-authentication backoff limiter
# ---------------------------------------------------------------------------


@dataclass
class _AuthFailureState:
    timestamps: deque[float]
    blocked_until: float = 0.0


class FailedAuthLimiter:
    """Per-key/IP failure window with exponential backoff and bounded memory."""

    def __init__(
        self,
        *,
        failure_window_seconds: float = 300.0,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 300.0,
        threshold: int = 3,
        max_entries: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for name, value in (
            ("failure_window_seconds", failure_window_seconds),
            ("base_backoff_seconds", base_backoff_seconds),
            ("max_backoff_seconds", max_backoff_seconds),
        ):
            if not _is_finite_number(value) or float(value) <= 0:
                raise SecurityError(f"{name} must be finite and positive")
        if float(max_backoff_seconds) < float(base_backoff_seconds):
            raise SecurityError("max_backoff_seconds must be at least base_backoff_seconds")
        for name, value in (("threshold", threshold), ("max_entries", max_entries)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SecurityError(f"{name} must be a positive integer")
        self.failure_window_seconds = float(failure_window_seconds)
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.threshold = threshold
        self.max_entries = max_entries
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _AuthFailureState] = OrderedDict()

    @staticmethod
    def normalize_key(key: Any) -> str:
        """Normalize a key/IP identifier; long identifiers are hashed."""
        raw = str(key).strip()
        if not raw:
            return "anonymous"
        if len(raw) > 256:
            return "h:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return raw

    @staticmethod
    def composite_key(*, ip: str | None = None, key_id: str | None = None) -> str:
        """Build a bounded composite key from an IP and/or API-key identifier."""
        parts = []
        if ip:
            parts.append("ip=" + FailedAuthLimiter.normalize_key(ip))
        if key_id:
            parts.append("key=" + FailedAuthLimiter.normalize_key(key_id))
        return "|".join(parts) if parts else "anonymous"

    def _prune_locked(self, state: _AuthFailureState, now: float) -> None:
        cutoff = now - self.failure_window_seconds
        while state.timestamps and state.timestamps[0] <= cutoff:
            state.timestamps.popleft()

    def check(self, key: Any, *, now: float | None = None) -> float:
        """Return seconds until ``key`` may retry, or ``0.0`` when not blocked."""
        current = self._clock() if now is None else float(now)
        normalized = self.normalize_key(key)
        with self._lock:
            state = self._entries.get(normalized)
            if state is None:
                return 0.0
            self._prune_locked(state, current)
            if state.blocked_until > current:
                return state.blocked_until - current
            if state.blocked_until:
                state.blocked_until = 0.0
            if not state.timestamps:
                self._entries.pop(normalized, None)
            else:
                self._entries.move_to_end(normalized)
            return 0.0

    def is_blocked(self, key: Any, *, now: float | None = None) -> bool:
        """Return whether ``key`` is currently blocked."""
        return self.check(key, now=now) > 0.0

    def retry_after(self, key: Any, *, now: float | None = None) -> float:
        """Return the retry-after delay in seconds for ``key``."""
        return self.check(key, now=now)

    def record_failure(self, key: Any, *, now: float | None = None) -> float:
        """Record one failed authentication and return the retry-after delay."""
        current = self._clock() if now is None else float(now)
        normalized = self.normalize_key(key)
        with self._lock:
            state = self._entries.get(normalized)
            if state is None:
                state = _AuthFailureState(deque())
                self._entries[normalized] = state
            self._prune_locked(state, current)
            state.timestamps.append(current)
            # Limit the deque length to a small bound; older failures still age out.
            max_history = max(self.threshold + 32, 64)
            while len(state.timestamps) > max_history:
                state.timestamps.popleft()
            failures = len(state.timestamps)
            retry = 0.0
            if failures >= self.threshold:
                exponent = min(failures - self.threshold, 30)
                backoff = min(
                    self.max_backoff_seconds,
                    self.base_backoff_seconds * (2.0**exponent),
                )
                state.blocked_until = max(state.blocked_until, current + backoff)
                retry = max(0.0, state.blocked_until - current)
            self._entries.move_to_end(normalized)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return retry

    def record_success(self, key: Any) -> None:
        """Clear failure history after a successful authentication."""
        normalized = self.normalize_key(key)
        with self._lock:
            self._entries.pop(normalized, None)

    def clear(self) -> None:
        """Drop all tracked failure state."""
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, int]:
        """Return bounded-memory diagnostics."""
        with self._lock:
            blocked = sum(1 for state in self._entries.values() if state.blocked_until > 0)
            return {"entries": len(self._entries), "blocked_entries": blocked}


# ---------------------------------------------------------------------------
# Sliding-window rate limiter (with optional shared store hook)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RateLimitRule:
    """Maximum ``limit`` events per ``window_seconds``."""

    limit: int
    window_seconds: float

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 1:
            raise SecurityError("rate limit must be a positive integer")
        if not _is_finite_number(self.window_seconds) or float(self.window_seconds) <= 0:
            raise SecurityError("window_seconds must be finite and positive")


@dataclass(frozen=True)
class SharedRateLimitResult:
    """Result returned by an optional shared-store rate-limit implementation."""

    allowed: bool
    remaining: int
    retry_after: float


class SharedRateLimitStore(Protocol):
    """Hook for Redis/PostgreSQL-backed distributed rate limiting."""

    def consume(
        self,
        bucket_key: str,
        *,
        limit: int,
        window_seconds: float,
        now: float,
        cost: int = 1,
    ) -> SharedRateLimitResult: ...

    def reset(self) -> None: ...


@dataclass(frozen=True)
class RateLimitDecision:
    """One rate-limit check result."""

    allowed: bool
    limit: int
    remaining: int
    retry_after: float
    reset_after: float
    bucket_key: str
    scope: str


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window log limiter with bounded bucket eviction.

    Rules are selected by scope, then route, then default. Bucket keys hash the
    scope, caller key and route so identifiers cannot leak into metrics and
    memory is bounded by ``max_buckets``. An optional ``store`` delegates the
    atomic consume step to a shared implementation (for example Redis).
    """

    def __init__(
        self,
        rules: Mapping[str, RateLimitRule] | None = None,
        *,
        default_rule: RateLimitRule = RateLimitRule(60, 60.0),
        max_buckets: int = 10_000,
        store: SharedRateLimitStore | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_buckets, bool) or not isinstance(max_buckets, int) or max_buckets < 1:
            raise SecurityError("max_buckets must be a positive integer")
        self.rules: dict[str, RateLimitRule] = {}
        for name, rule in (rules or {}).items():
            if not isinstance(name, str) or not name.strip() or not isinstance(rule, RateLimitRule):
                raise SecurityError("rules must map non-empty names to RateLimitRule values")
            self.rules[name] = rule
        self.default_rule = default_rule
        self.max_buckets = max_buckets
        self.store = store
        self._clock = clock
        self._lock = threading.RLock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._bucket_rules: dict[str, RateLimitRule] = {}
        self._last_seen: dict[str, float] = {}

    def rule_for(self, scope: str, route: str = "") -> RateLimitRule:
        """Select the rule for a scope or route."""
        if scope in self.rules:
            return self.rules[scope]
        if route and route in self.rules:
            return self.rules[route]
        return self.default_rule

    @staticmethod
    def bucket_key(scope: str, key: Any, route: str = "") -> str:
        """Build a stable, non-reversible bucket key."""
        digest = hashlib.sha256(
            f"{scope}\x00{str(key)}\x00{route}".encode("utf-8", "replace")
        ).hexdigest()[:32]
        safe_scope = re.sub(r"[^a-zA-Z0-9_.-]", "_", scope)[:32] or "default"
        safe_route = re.sub(r"[^a-zA-Z0-9_.-]", "_", route)[:32] if route else "-"
        return f"{safe_scope}:{safe_route}:{digest}"

    def check(
        self,
        scope: str,
        key: Any,
        *,
        route: str = "",
        cost: int = 1,
        now: float | None = None,
    ) -> RateLimitDecision:
        """Consume ``cost`` units for one bucket and return the decision."""
        if not isinstance(scope, str) or not scope.strip():
            raise SecurityError("scope must be a non-empty string")
        if isinstance(cost, bool) or not isinstance(cost, int) or cost < 1:
            raise SecurityError("cost must be a positive integer")
        rule = self.rule_for(scope, route)
        current = self._clock() if now is None else float(now)
        if not _is_finite_number(current) or current < 0:
            raise SecurityError("clock value must be finite and non-negative")
        current_f = float(current)
        bucket_key = self.bucket_key(scope, key, route)
        if self.store is not None:
            shared = self.store.consume(
                bucket_key,
                limit=rule.limit,
                window_seconds=rule.window_seconds,
                now=current_f,
                cost=cost,
            )
            if (
                not isinstance(shared, SharedRateLimitResult)
                or not _is_finite_number(shared.retry_after)
                or shared.retry_after < 0
                or isinstance(shared.remaining, bool)
                or not isinstance(shared.remaining, int)
                or shared.remaining < 0
            ):
                raise SecurityError("shared rate-limit store returned an invalid result")
            return RateLimitDecision(
                allowed=bool(shared.allowed),
                limit=rule.limit,
                remaining=max(0, min(rule.limit, shared.remaining)),
                retry_after=float(shared.retry_after),
                reset_after=float(shared.retry_after),
                bucket_key=bucket_key,
                scope=scope,
            )
        with self._lock:
            bucket = self._buckets.get(bucket_key)
            if bucket is None:
                bucket = deque()
                self._buckets[bucket_key] = bucket
                self._bucket_rules[bucket_key] = rule
                while len(self._buckets) > self.max_buckets:
                    evicted, _ = self._buckets.popitem(last=False)
                    self._bucket_rules.pop(evicted, None)
                    self._last_seen.pop(evicted, None)
            else:
                self._buckets.move_to_end(bucket_key)
            self._last_seen[bucket_key] = current_f
            self._prune_locked(bucket, rule, current_f)
            if not bucket:
                self._buckets.pop(bucket_key, None)
                self._bucket_rules.pop(bucket_key, None)
                self._last_seen.pop(bucket_key, None)
                bucket = deque()
                self._buckets[bucket_key] = bucket
                self._bucket_rules[bucket_key] = rule
                self._last_seen[bucket_key] = current_f
            count = len(bucket)
            if cost > rule.limit or count + cost > rule.limit:
                retry_after = self._retry_after_locked(bucket, rule, current_f, cost)
                reset_after = (
                    max(0.0, rule.window_seconds - (current_f - bucket[0])) if bucket else 0.0
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=rule.limit,
                    remaining=max(0, rule.limit - count),
                    retry_after=retry_after,
                    reset_after=reset_after,
                    bucket_key=bucket_key,
                    scope=scope,
                )
            for _ in range(cost):
                bucket.append(current_f)
            remaining = rule.limit - len(bucket)
            reset_after = max(0.0, rule.window_seconds - (current_f - bucket[0]))
            return RateLimitDecision(
                allowed=True,
                limit=rule.limit,
                remaining=remaining,
                retry_after=0.0,
                reset_after=reset_after,
                bucket_key=bucket_key,
                scope=scope,
            )

    @staticmethod
    def _prune_locked(bucket: deque[float], rule: RateLimitRule, now: float) -> None:
        cutoff = now - rule.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    @staticmethod
    def _retry_after_locked(
        bucket: deque[float], rule: RateLimitRule, now: float, cost: int
    ) -> float:
        if not bucket:
            return 0.0
        if cost > rule.limit:
            return rule.window_seconds
        needed = len(bucket) + cost - rule.limit
        index = max(0, min(len(bucket) - 1, needed - 1))
        wait = rule.window_seconds - (now - bucket[index])
        return max(0.0, wait)

    def reset(
        self,
        *,
        scope: str | None = None,
        key: Any | None = None,
        route: str | None = None,
    ) -> None:
        """Clear matching buckets, or all buckets when no filter is supplied."""
        if self.store is not None and scope is None and key is None and route is None:
            self.store.reset()
        with self._lock:
            if scope is None and key is None and route is None:
                self._buckets.clear()
                self._bucket_rules.clear()
                self._last_seen.clear()
                return
            if scope is None or key is None:
                # Without a scope and key only a full reset is unambiguous.
                self._buckets.clear()
                self._bucket_rules.clear()
                self._last_seen.clear()
                return
            target = self.bucket_key(scope, key, route or "")
            self._buckets.pop(target, None)
            self._bucket_rules.pop(target, None)
            self._last_seen.pop(target, None)

    def stats(self) -> dict[str, int]:
        """Return bucket/entry counts for observability."""
        with self._lock:
            return {
                "buckets": len(self._buckets),
                "entries": sum(len(bucket) for bucket in self._buckets.values()),
                "max_buckets": self.max_buckets,
            }


# ---------------------------------------------------------------------------
# TOTP (RFC 6238) verification and replay protection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TOTPVerificationResult:
    """Result of one replay-protected TOTP verification."""

    valid: bool
    reason: str
    matched_step: int | None = None


def _decode_totp_secret(secret: str | bytes) -> bytes:
    if isinstance(secret, bytes):
        try:
            raw = secret.decode("ascii")
        except UnicodeDecodeError as exc:
            raise SecurityError("TOTP secret bytes must be ASCII base32") from exc
    elif isinstance(secret, str):
        raw = secret.strip().replace(" ", "").replace("-", "")
    else:
        raise SecurityError("TOTP secret must be a base32 string or ASCII bytes")
    if not raw:
        raise SecurityError("TOTP secret must not be empty")
    raw = raw.upper()
    if not re.fullmatch(r"[A-Z2-7]+=*", raw):
        raise SecurityError("TOTP secret is not valid base32")
    raw = raw.rstrip("=")
    padded = raw + "=" * ((8 - len(raw) % 8) % 8)
    try:
        decoded = base64.b32decode(padded, casefold=True)
    except (binascii.Error, ValueError) as exc:
        raise SecurityError("TOTP secret is not valid base32") from exc
    if not decoded:
        raise SecurityError("TOTP secret decodes to an empty key")
    return decoded


def _totp_hash(algorithm: str) -> Any:
    normalized = algorithm.lower().replace("-", "")
    mapping: dict[str, Any] = {
        "sha1": hashlib.sha1,
        "sha256": hashlib.sha256,
        "sha512": hashlib.sha512,
    }
    if normalized not in mapping:
        raise SecurityError("TOTP algorithm must be sha1, sha256 or sha512")
    return mapping[normalized]


def _validate_totp_parameters(*, period: float, digits: int, window: int) -> None:
    if not _is_finite_number(period) or float(period) <= 0:
        raise SecurityError("TOTP period must be finite and positive")
    if isinstance(digits, bool) or not isinstance(digits, int) or not 6 <= digits <= 10:
        raise SecurityError("TOTP digits must be an integer in [6, 10]")
    if isinstance(window, bool) or not isinstance(window, int) or not 0 <= window <= 10:
        raise SecurityError("TOTP window must be an integer in [0, 10]")


def hotp(
    secret: str | bytes,
    counter: int,
    *,
    digits: int = 6,
    algorithm: str = "sha1",
) -> str:
    """Compute an RFC 4226 HOTP value for a non-negative counter."""
    if isinstance(counter, bool) or not isinstance(counter, int) or counter < 0:
        raise SecurityError("HOTP counter must be a non-negative integer")
    if isinstance(digits, bool) or not isinstance(digits, int) or not 6 <= digits <= 10:
        raise SecurityError("TOTP digits must be an integer in [6, 10]")
    key = _decode_totp_secret(secret)
    digest = hmac.new(key, struct.pack(">Q", counter), _totp_hash(algorithm)).digest()
    offset = digest[-1] & 0x0F
    binary = (
        ((digest[offset] & 0x7F) << 24)
        | ((digest[offset + 1] & 0xFF) << 16)
        | ((digest[offset + 2] & 0xFF) << 8)
        | (digest[offset + 3] & 0xFF)
    )
    return f"{binary % (10**digits):0{digits}d}"


def totp_step(now: float, period: float = 30.0) -> int:
    """Return the RFC 6238 time step for ``now`` seconds since the Unix epoch."""
    _validate_totp_parameters(period=period, digits=6, window=0)
    if not _is_finite_number(now) or float(now) < 0:
        raise SecurityError("TOTP time must be finite and non-negative")
    return int(math.floor(float(now) / float(period)))


def _match_totp_step(
    secret: str | bytes,
    code: str,
    *,
    now: float,
    period: float,
    digits: int,
    window: int,
    algorithm: str,
) -> int | None:
    _validate_totp_parameters(period=period, digits=digits, window=window)
    _totp_hash(algorithm)
    _decode_totp_secret(secret)
    if not isinstance(code, str) or len(code) != digits or not code.isascii() or not code.isdigit():
        return None
    current_step = totp_step(now, period)
    matched: int | None = None
    for delta in range(-window, window + 1):
        step = current_step + delta
        if step < 0:
            continue
        expected = hotp(secret, step, digits=digits, algorithm=algorithm)
        if hmac.compare_digest(expected, code) and matched is None:
            matched = step
    return matched


def verify_totp(
    secret: str | bytes,
    code: str,
    *,
    now: float | None = None,
    period: float = 30.0,
    digits: int = 6,
    window: int = 1,
    algorithm: str = "sha1",
) -> bool:
    """Verify a TOTP code within ``window`` steps (default +/-1 step).

    Malformed or non-matching codes return ``False``. Invalid secret or
    parameter configuration raises :class:`SecurityError`.
    """
    current = time.time() if now is None else now
    return (
        _match_totp_step(
            secret,
            code,
            now=current,
            period=period,
            digits=digits,
            window=window,
            algorithm=algorithm,
        )
        is not None
    )


class TOTPReplayGuard:
    """Bound-memory TOTP verifier that rejects reused codes/time steps.

    Consumed entries are keyed by account, a SHA-256 fingerprint of the secret
    and the matched time step. Entries are pruned after
    ``period * (window + 2)`` seconds and the store holds at most
    ``max_entries`` records.
    """

    def __init__(
        self,
        *,
        period: float = 30.0,
        digits: int = 6,
        window: int = 1,
        algorithm: str = "sha1",
        max_entries: int = 10_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        _validate_totp_parameters(period=period, digits=digits, window=window)
        _totp_hash(algorithm)
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise SecurityError("max_entries must be a positive integer")
        self.period = float(period)
        self.digits = digits
        self.window = window
        self.algorithm = algorithm
        self.max_entries = max_entries
        self._clock = clock
        self._lock = threading.RLock()
        self._consumed: OrderedDict[tuple[str, str, int], float] = OrderedDict()

    @staticmethod
    def _account_key(account: Any) -> str:
        raw = str(account).strip() if account is not None else ""
        if len(raw) > 128:
            return "h:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return raw

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.period * (self.window + 2)
        while self._consumed:
            key, consumed_at = next(iter(self._consumed.items()))
            if consumed_at > cutoff:
                break
            self._consumed.pop(key, None)

    def verify(
        self,
        account: str,
        secret: str | bytes,
        code: str,
        *,
        now: float | None = None,
    ) -> TOTPVerificationResult:
        """Verify and consume one TOTP code, rejecting replay and bad input."""
        current = self._clock() if now is None else float(now)
        if not _is_finite_number(current) or current < 0:
            raise SecurityError("TOTP verification time must be finite and non-negative")
        if (
            not isinstance(code, str)
            or len(code) != self.digits
            or not code.isascii()
            or not code.isdigit()
        ):
            return TOTPVerificationResult(False, "malformed_code")
        try:
            secret_bytes = _decode_totp_secret(secret)
            fingerprint = hashlib.sha256(secret_bytes).hexdigest()
        except SecurityError:
            return TOTPVerificationResult(False, "invalid_secret")
        step = _match_totp_step(
            secret,
            code,
            now=current,
            period=self.period,
            digits=self.digits,
            window=self.window,
            algorithm=self.algorithm,
        )
        if step is None:
            return TOTPVerificationResult(False, "invalid_code")
        account_key = self._account_key(account)
        entry_key = (account_key, fingerprint, step)
        with self._lock:
            self._prune_locked(current)
            if entry_key in self._consumed:
                return TOTPVerificationResult(False, "replayed_code", step)
            self._consumed[entry_key] = current
            while len(self._consumed) > self.max_entries:
                self._consumed.popitem(last=False)
        return TOTPVerificationResult(True, "ok", step)

    def reset(self) -> None:
        """Clear consumed-code state (for tests or key re-provisioning)."""
        with self._lock:
            self._consumed.clear()

    def stats(self) -> dict[str, int]:
        """Return bounded-memory diagnostics."""
        with self._lock:
            return {"entries": len(self._consumed), "max_entries": self.max_entries}


# ---------------------------------------------------------------------------
# CSV formula neutralization and safe rendering
# ---------------------------------------------------------------------------

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def neutralize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formulas in string cells while keeping numbers.

    Strings beginning with ``=``, ``+``, ``-``, ``@``, tab, CR or LF get a
    leading apostrophe so spreadsheet tools treat them as text. Numeric values
    (int/float, excluding bool) and other types are preserved.
    """
    if isinstance(value, bool) or not isinstance(value, str):
        return value
    if value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def sanitize_csv_rows(rows: Iterable[Iterable[Any]]) -> list[list[Any]]:
    """Apply :func:`neutralize_csv_cell` to every cell of every row."""
    return [[neutralize_csv_cell(cell) for cell in row] for row in rows]


def render_safe_csv(rows: Iterable[Iterable[Any]]) -> str:
    """Render rows through ``csv.writer`` after neutralizing formula cells."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    for row in sanitize_csv_rows(rows):
        writer.writerow(row)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Secret redaction and audit-safe serialization
# ---------------------------------------------------------------------------


_REDACTED = "[REDACTED]"
_SENSITIVE_KEY_MARKERS = (
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "api_key",
    "apikey",
    "signing_key",
    "private_key",
    "credential",
    "cookie",
    "session",
    "totp",
)
_API_KEY_PATTERN = re.compile(r"\b(?:cs_(?:live|test|ops)|sk-[A-Za-z0-9])[A-Za-z0-9_\-]{8,}\b")
_BEARER_PATTERN = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=\-]{8,}")
_KV_SECRET_PATTERN = re.compile(
    r"(?i)((?:[\"']?(?:api[_-]?key|secret|password|passwd|token|authorization|"
    r"signing[_-]?key|totp[_-]?secret)[\"']?)\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_ENV_SECRET_PATTERN = re.compile(
    r"\b((?:CAUSALSTREAM_[A-Z0-9_]*KEY|[A-Z0-9_]*SECRET|[A-Z0-9_]*PASSWORD)\s*=\s*)(\S+)"
)
_PEM_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")


def redact_secret(value: Any, *, replacement: str = _REDACTED) -> str:
    """Return a fixed redaction marker for any non-empty secret value."""
    if value is None:
        return replacement
    if not value:
        return ""
    return replacement


def is_sensitive_key(key: Any) -> bool:
    """Return whether a mapping key name likely contains secret material."""
    if not isinstance(key, str):
        return False
    lowered = key.strip().lower().replace("-", "_")
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def redact_text(text: str) -> str:
    """Redact API keys, bearer tokens, secrets and JWTs from free-form text."""
    if not isinstance(text, str) or not text:
        return text
    redacted = _PEM_PRIVATE_KEY_PATTERN.sub(_REDACTED, text)
    redacted = redacted.replace(_REDACTED, "\x00REDACTED\x00")
    redacted = _JWT_PATTERN.sub(_REDACTED, redacted)
    redacted = _API_KEY_PATTERN.sub(_REDACTED, redacted)
    redacted = _BEARER_PATTERN.sub(r"\1" + _REDACTED, redacted)
    redacted = _ENV_SECRET_PATTERN.sub(r"\1" + _REDACTED, redacted)
    redacted = _KV_SECRET_PATTERN.sub(r"\1" + _REDACTED, redacted)
    return redacted.replace("\x00REDACTED\x00", _REDACTED)


def redact_data(value: Any, *, max_depth: int = 8) -> Any:
    """Recursively redact sensitive mapping values and secret patterns in strings."""
    if max_depth < 0:
        return _REDACTED
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if is_sensitive_key(key_str):
                result[key_str] = redact_secret(item)
            else:
                result[key_str] = redact_data(item, max_depth=max_depth - 1)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_data(item, max_depth=max_depth - 1) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, (bytes, bytearray)):
        return _REDACTED if value else ""
    return value


# Re-exported utility for callers that used the older helper names.
class TokenVerifier(OIDCTokenVerifier):
    """Alias subclass of :class:`OIDCTokenVerifier` for discoverable naming."""


__all__ = [
    "ACTION_ROLES",
    "ACTION_SCOPES",
    "AccessDecision",
    "ApiKeyLifecycleRecord",
    "BodySizeLimitMiddleware",
    "CAUSALSTREAM_SCOPES",
    "FailedAuthLimiter",
    "JWKSCache",
    "JWKSFetchError",
    "JWTError",
    "KeyLifecycleDecision",
    "KeyLifecycleError",
    "KeyRotationOutcome",
    "OIDCConfig",
    "OIDCTokenVerifier",
    "Principal",
    "ROLE_SCOPES",
    "RateLimitDecision",
    "RateLimitRule",
    "SecurityError",
    "SharedRateLimitResult",
    "SharedRateLimitStore",
    "SlidingWindowRateLimiter",
    "TOTPReplayGuard",
    "TOTPVerificationResult",
    "TokenVerifier",
    "audit_safe_principal",
    "authorize",
    "b64url_decode",
    "b64url_encode",
    "can_approve",
    "create_key_lifecycle_record",
    "effective_scopes",
    "evaluate_key_lifecycle",
    "generate_api_secret",
    "generate_key_id",
    "hash_api_secret",
    "has_scope",
    "hotp",
    "is_sensitive_key",
    "neutralize_csv_cell",
    "plan_key_rotation",
    "redact_data",
    "redact_secret",
    "redact_text",
    "render_safe_csv",
    "rotate_api_key",
    "sanitize_csv_rows",
    "serialize_principal",
    "split_api_secret",
    "totp_step",
    "verify_api_secret",
    "verify_jwt",
    "verify_totp",
]
