"""Tests for the stdlib-only enterprise security helper module."""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import io
import json
import math
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import pytest

from causal_stream.security import (
    ACTION_SCOPES,
    CAUSALSTREAM_SCOPES,
    ROLE_SCOPES,
    AccessDecision,
    ApiKeyLifecycleRecord,
    BodySizeLimitMiddleware,
    FailedAuthLimiter,
    JWKSCache,
    JWKSFetchError,
    JWTError,
    KeyLifecycleError,
    OIDCConfig,
    Principal,
    RateLimitRule,
    SecurityError,
    SharedRateLimitResult,
    SlidingWindowRateLimiter,
    TokenVerifier,
    TOTPReplayGuard,
    audit_safe_principal,
    authorize,
    b64url_decode,
    b64url_encode,
    can_approve,
    create_key_lifecycle_record,
    effective_scopes,
    evaluate_key_lifecycle,
    generate_api_secret,
    generate_key_id,
    has_scope,
    hash_api_secret,
    hotp,
    is_sensitive_key,
    neutralize_csv_cell,
    plan_key_rotation,
    redact_data,
    redact_secret,
    redact_text,
    render_safe_csv,
    rotate_api_key,
    sanitize_csv_rows,
    serialize_principal,
    split_api_secret,
    totp_step,
    verify_api_secret,
    verify_jwt,
    verify_totp,
)

# ---------------------------------------------------------------------------
# RSA test-key helpers (locally constructed, independent PKCS#1 v1.5 signer)
# ---------------------------------------------------------------------------

_DIGEST_INFO = {
    "RS256": bytes.fromhex("3031300d060960864801650304020105000420"),
    "RS384": bytes.fromhex("3041300d060960864801650304020205000430"),
    "RS512": bytes.fromhex("3051300d060960864801650304020305000440"),
}


def _is_probable_prime(n: int, rounds: int = 16) -> bool:
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for prime in small_primes:
        if n == prime:
            return True
        if n % prime == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(rounds):
        a = 2 + secrets.randbelow(n - 3)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _gen_prime(bits: int) -> int:
    while True:
        candidate = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        if _is_probable_prime(candidate):
            return candidate


@lru_cache(maxsize=1)
def _rsa_key() -> tuple[int, int, int, int]:
    """Return ``(n, e, d, bits)`` for a locally generated 1024-bit test key."""
    e = 65537
    while True:
        p = _gen_prime(512)
        if math.gcd(e, p - 1) != 1:
            continue
        q = _gen_prime(512)
        if p == q or math.gcd(e, q - 1) != 1:
            continue
        n = p * q
        if n.bit_length() < 1024:
            continue
        phi = (p - 1) * (q - 1)
        d = pow(e, -1, phi)
        return n, e, d, n.bit_length()


def _b64url_json(value: dict[str, Any]) -> str:
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return b64url_encode(raw)


def _sign_hs(
    header: dict[str, Any],
    claims: dict[str, Any],
    secret: str | bytes,
) -> str:
    signing_input = f"{_b64url_json(header)}.{_b64url_json(claims)}"
    digest = {
        "HS256": hashlib.sha256,
        "HS384": hashlib.sha384,
        "HS512": hashlib.sha512,
    }[str(header["alg"])]
    secret_bytes = secret.encode("utf-8") if isinstance(secret, str) else secret
    signature = hmac.new(secret_bytes, signing_input.encode("ascii"), digest).digest()
    return f"{signing_input}.{b64url_encode(signature)}"


def _sign_rs(header: dict[str, Any], claims: dict[str, Any]) -> str:
    alg = str(header["alg"])
    n, _, d, _ = _rsa_key()
    signing_input = f"{_b64url_json(header)}.{_b64url_json(claims)}"
    digest_module = {
        "RS256": hashlib.sha256,
        "RS384": hashlib.sha384,
        "RS512": hashlib.sha512,
    }[alg]
    modulus_len = (n.bit_length() + 7) // 8
    digest = digest_module(signing_input.encode("ascii")).digest()
    digest_info = _DIGEST_INFO[alg] + digest
    padding_len = modulus_len - len(digest_info) - 3
    encoded = b"\x00\x01" + b"\xff" * padding_len + b"\x00" + digest_info
    signature_int = pow(int.from_bytes(encoded, "big"), d, n)
    signature = signature_int.to_bytes(modulus_len, "big")
    return f"{signing_input}.{b64url_encode(signature)}"


def _base_claims(**overrides: Any) -> dict[str, Any]:
    claims: dict[str, Any] = {
        "iss": "https://idp.example.test",
        "aud": ["causalstream-studio", "other"],
        "sub": "user-123",
        "exp": 2_000_000_000,
        "iat": 1_999_999_000,
        "tenant_id": "acme",
        "roles": ["analyst", "viewer"],
        "scope": "read ope",
        "email": "analyst@example.test",
    }
    claims.update(overrides)
    return claims


def _oidc(**overrides: Any) -> OIDCConfig:
    params: dict[str, Any] = {
        "issuer": "https://idp.example.test",
        "audience": ("causalstream-studio",),
    }
    params.update(overrides)
    return OIDCConfig(**params)


# ---------------------------------------------------------------------------
# base64url and JWT verification
# ---------------------------------------------------------------------------


def test_b64url_roundtrip_and_invalid_input() -> None:
    payload = b"\x00\xffhello-world"
    encoded = b64url_encode(payload)
    assert "=" not in encoded
    assert b64url_decode(encoded) == payload
    assert b64url_decode(encoded + "==") == payload
    for bad in ("", "!!!", "a", "ab=c"):
        with pytest.raises(JWTError):
            b64url_decode(bad)
    with pytest.raises(JWTError):
        b64url_decode(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("alg", ["HS256", "HS384", "HS512"])
def test_verify_hs_jwt_and_principal(alg: str) -> None:
    secret = "0123456789abcdef0123456789abcdef"
    token = _sign_hs({"alg": alg, "kid": "primary", "typ": "JWT"}, _base_claims(), secret)
    config = _oidc(hmac_secrets={"primary": secret}, allowed_algorithms=(alg,))
    principal = verify_jwt(token, config, now=1_999_999_500)
    assert principal.subject == "user-123"
    assert principal.tenant_id == "acme"
    assert principal.roles == ("analyst", "viewer")
    assert principal.scopes == ("ope", "read")
    assert principal.issuer == "https://idp.example.test"
    assert principal.email == "analyst@example.test"
    assert principal.expiry == 2_000_000_000.0


def test_verify_hs_single_secret_without_kid_and_space_scopes() -> None:
    secret = b"another-secret-value-0123456789"
    claims = _base_claims(
        scope=["OPE", "read", "read"], roles="viewer analyst", tenant_id=None, email=None
    )
    token = _sign_hs({"alg": "HS256"}, claims, secret)
    principal = verify_jwt(token, _oidc(hmac_secret=secret), now=1_999_999_500)
    assert principal.scopes == ("ope", "read")
    assert principal.roles == ("analyst", "viewer")
    assert principal.tenant_id is None
    assert principal.email is None


def test_verify_hs_exp_leeway_and_optional_claims() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    claims = _base_claims(exp=1000, nbf=900, iat=800)
    token = _sign_hs({"alg": "HS256"}, claims, secret)
    config = _oidc(hmac_secret=secret, leeway_seconds=30)
    assert verify_jwt(token, config, now=1029).subject == "user-123"
    with pytest.raises(JWTError, match="expired"):
        verify_jwt(token, config, now=1031)
    with pytest.raises(JWTError, match="not valid yet"):
        verify_jwt(token, config, now=869)
    future_iat = _sign_hs({"alg": "HS256"}, _base_claims(iat=1100, exp=2000), secret)
    with pytest.raises(JWTError, match="iat"):
        verify_jwt(future_iat, _oidc(hmac_secret=secret), now=1000)


def test_verify_hs_optional_subject_and_no_exp_config() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    claims = _base_claims()
    del claims["sub"]
    del claims["exp"]
    token = _sign_hs({"alg": "HS256"}, claims, secret)
    config = _oidc(hmac_secret=secret, require_subject=False, require_exp=False)
    principal = verify_jwt(token, config, now=1_999_999_500)
    assert principal.subject == ""
    assert principal.expiry == 1_999_999_500.0 + 30.0
    with pytest.raises(JWTError, match="'sub'"):
        verify_jwt(token, _oidc(hmac_secret=secret, require_exp=False), now=1_999_999_500)


def test_verify_hs_requires_iat_when_configured() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    claims = _base_claims()
    del claims["iat"]
    token = _sign_hs({"alg": "HS256"}, claims, secret)
    with pytest.raises(JWTError, match="'iat'"):
        verify_jwt(token, _oidc(hmac_secret=secret, require_iat=True), now=1_999_999_500)


def test_verify_jwt_rejects_malformed_and_attack_tokens() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    config = _oidc(hmac_secret=secret)
    now = 1_999_999_500

    header = {"alg": "none"}
    signing_input = f"{_b64url_json(header)}.{_b64url_json(_base_claims())}"
    none_token = f"{signing_input}."
    # Empty signature segment is rejected before the explicit none check.
    with pytest.raises(JWTError):
        verify_jwt(none_token, config, now=now)
    none_token_sig = f"{signing_input}.{b64url_encode(b'sig')}"
    with pytest.raises(JWTError, match="none"):
        verify_jwt(none_token_sig, config, now=now)

    valid = _sign_hs({"alg": "HS256"}, _base_claims(), secret)
    header_seg, payload_seg, sig_seg = valid.split(".")
    attacks = [
        "",
        "a.b",
        "a.b.c.d",
        f" {valid}",
        f"{valid} ",
        "!!!." + payload_seg + "." + sig_seg,
        header_seg + ".!!!." + sig_seg,
        header_seg + "." + payload_seg + ".!!!",
        header_seg + "." + payload_seg + "." + b64url_encode(b"x"),
        f"{header_seg}.{payload_seg}.{sig_seg}.extra",
    ]
    for candidate in attacks:
        with pytest.raises(JWTError):
            verify_jwt(candidate, config, now=now)

    duplicate_payload = (
        base64.urlsafe_b64encode(b'{"iss":"https://idp.example.test","iss":"x"}')
        .rstrip(b"=")
        .decode()
    )
    dup_signing = f"{header_seg}.{duplicate_payload}"
    dup_sig = hmac.new(secret.encode(), dup_signing.encode(), hashlib.sha256).digest()
    with pytest.raises(JWTError, match="duplicate"):
        verify_jwt(f"{dup_signing}.{b64url_encode(dup_sig)}", config, now=now)

    list_payload = b64url_encode(b'["not","an","object"]')
    list_signing = f"{header_seg}.{list_payload}"
    list_sig = hmac.new(secret.encode(), list_signing.encode(), hashlib.sha256).digest()
    with pytest.raises(JWTError, match="JSON object"):
        verify_jwt(f"{list_signing}.{b64url_encode(list_sig)}", config, now=now)

    bad_utf8 = b64url_encode(b"\xff\xfe")
    bad_signing = f"{header_seg}.{bad_utf8}"
    bad_sig = hmac.new(secret.encode(), bad_signing.encode(), hashlib.sha256).digest()
    with pytest.raises(JWTError):
        verify_jwt(f"{bad_signing}.{b64url_encode(bad_sig)}", config, now=now)


def test_verify_jwt_rejects_unsupported_headers_and_wrong_algorithm() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    now = 1_999_999_500
    config = _oidc(hmac_secret=secret, allowed_algorithms=("HS256",))
    token = _sign_hs({"alg": "HS384"}, _base_claims(), secret)
    with pytest.raises(JWTError, match="not allowed"):
        verify_jwt(token, config, now=now)
    for header, match in [
        ({"alg": "HS256", "kid": "unknown"}, "Unknown JWT signing key"),
        ({"alg": "HS256", "typ": "at+jwt"}, None),
        ({"alg": "HS256", "typ": "JWE"}, "typ"),
        ({"alg": "HS256", "crit": ["exp"]}, "critical"),
        ({"alg": "HS256", "b64": False}, "b64=false"),
        ({"alg": "HS256", "alg2": "HS256", "typ": 5}, "typ"),
    ]:
        signed = _sign_hs(header, _base_claims(), secret)
        if match:
            with pytest.raises(JWTError, match=match):
                verify_jwt(signed, config, now=now)
        else:
            assert verify_jwt(signed, config, now=now).subject == "user-123"
    bad_alg = _sign_hs({"alg": "HS256"}, _base_claims(), secret).split(".")
    bad_header = b64url_encode(json.dumps({"alg": "XYZ"}).encode())
    with pytest.raises(JWTError, match="Unsupported"):
        verify_jwt(f"{bad_header}.{bad_alg[1]}.{bad_alg[2]}", config, now=now)
    missing_alg = b64url_encode(json.dumps({}).encode())
    with pytest.raises(JWTError, match="'alg'"):
        verify_jwt(f"{missing_alg}.{bad_alg[1]}.{bad_alg[2]}", config, now=now)


def test_verify_jwt_rejects_bad_signature_keys_and_config() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    now = 1_999_999_500
    token = _sign_hs({"alg": "HS256", "kid": "primary"}, _base_claims(), secret)
    with pytest.raises(JWTError, match="Unknown JWT signing key"):
        verify_jwt(token, _oidc(hmac_secrets={"other": secret}), now=now)
    assert (
        verify_jwt(
            token,
            _oidc(hmac_secrets={"primary": secret, "secondary": secret}),
            now=now,
        ).subject
        == "user-123"
    )
    # No kid with two keys is ambiguous.
    no_kid = _sign_hs({"alg": "HS256"}, _base_claims(), secret)
    with pytest.raises(JWTError, match="kid"):
        verify_jwt(
            no_kid,
            _oidc(hmac_secrets={"primary": secret, "secondary": secret}),
            now=now,
        )
    with pytest.raises(JWTError, match="Unknown JWT signing key"):
        verify_jwt(token, _oidc(hmac_secret=secret), now=now)
    with pytest.raises(JWTError, match="verification failed"):
        verify_jwt(
            token,
            _oidc(hmac_secrets={"primary": "ffffffffffffffffffffffffffffffff"}),
            now=now,
        )
    with pytest.raises(JWTError, match="at least 16"):
        verify_jwt(token, _oidc(hmac_secrets={"primary": "short"}), now=now)
    with pytest.raises(JWTError, match="kid"):
        verify_jwt(
            _sign_hs({"alg": "HS256", "kid": "  "}, _base_claims(), secret),
            _oidc(hmac_secret=secret),
            now=now,
        )
    assert TokenVerifier(_oidc(hmac_secret=secret)).verify(no_kid, now=now).subject == "user-123"
    with pytest.raises(SecurityError):
        _oidc(issuer=" ")
    with pytest.raises(SecurityError):
        _oidc(audience=[])
    with pytest.raises(SecurityError):
        _oidc(allowed_algorithms=("none",))
    with pytest.raises(SecurityError):
        _oidc(allowed_algorithms=("XX999",))
    with pytest.raises(SecurityError):
        _oidc(leeway_seconds=-1)
    with pytest.raises(SecurityError):
        _oidc(require_exp="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"iss": "https://evil.example"}, "issuer"),
        ({"iss": "https://idp.example.test "}, "issuer"),
        ({"iss": 123}, "issuer"),
        ({"aud": "unknown-service"}, "audience"),
        ({"aud": []}, "aud"),
        ({"aud": [1, 2]}, "aud"),
        ({"aud": None}, "aud"),
        ({"exp": "2000000000"}, "'exp'"),
        ({"exp": True}, "'exp'"),
        ({"exp": float("nan")}, "'exp'"),
        ({"nbf": float("inf")}, "'nbf'"),
        ({"iat": "soon"}, "'iat'"),
        ({"tenant_id": 5}, "tenant_id"),
        ({"tenant_id": ""}, "tenant_id"),
        ({"roles": 5}, "roles"),
        ({"roles": ["ok", 4]}, "roles"),
        ({"roles": ["x" * 65]}, "roles"),
        ({"scope": {"read": True}}, "scope"),
        ({"scope": [""]}, "scope"),
        ({"email": 5}, "email"),
        ({"sub": ["user"]}, "'sub'"),
        ({"sub": "x" * 300}, "'sub'"),
    ],
)
def test_verify_jwt_claim_validation_failures(overrides: dict[str, Any], match: str) -> None:
    secret = "0123456789abcdef0123456789abcdef"
    token = _sign_hs({"alg": "HS256"}, _base_claims(**overrides), secret)
    config = _oidc(hmac_secret=secret)
    with pytest.raises(JWTError, match=match):
        verify_jwt(token, config, now=1_999_999_500)


def test_verify_jwt_claim_size_and_token_size_limits() -> None:
    secret = "0123456789abcdef0123456789abcdef"
    claims = _base_claims(roles=[f"role{i}" for i in range(65)])
    token = _sign_hs({"alg": "HS256"}, claims, secret)
    with pytest.raises(JWTError, match="too many"):
        verify_jwt(token, _oidc(hmac_secret=secret), now=1_999_999_500)
    token2 = _sign_hs({"alg": "HS256"}, _base_claims(), secret)
    with pytest.raises(JWTError, match="maximum token size"):
        verify_jwt(token2, _oidc(hmac_secret=secret, max_token_bytes=256), now=1_999_999_500)
    with pytest.raises(JWTError, match="finite"):
        verify_jwt(token2, _oidc(hmac_secret=secret), now=float("nan"))
    with pytest.raises(JWTError, match="non-negative"):
        verify_jwt(token2, _oidc(hmac_secret=secret), now=-1)
    with pytest.raises(JWTError, match="string"):
        verify_jwt(None, _oidc(hmac_secret=secret), now=1_999_999_500)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# RSA verification and JWKS cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alg", ["RS256", "RS384", "RS512"])
def test_verify_rsa_jwt_with_local_key(alg: str) -> None:
    n, e, _, _ = _rsa_key()
    modulus_len = (n.bit_length() + 7) // 8
    exponent_len = max(1, (e.bit_length() + 7) // 8)
    jwk = {
        "kty": "RSA",
        "kid": "rsa-1",
        "use": "sig",
        "n": b64url_encode(n.to_bytes(modulus_len, "big")),
        "e": b64url_encode(e.to_bytes(exponent_len, "big")),
    }
    token = _sign_rs({"alg": alg, "kid": "rsa-1"}, _base_claims())
    for jwks in ({"keys": [jwk]}, [jwk], {"rsa-1": jwk}):
        config = _oidc(jwks=jwks, allowed_algorithms=(alg,))
        principal = verify_jwt(token, config, now=1_999_999_500)
        assert principal.subject == "user-123"
    # Single key and no kid header works.
    token_no_kid = _sign_rs({"alg": alg}, _base_claims())
    assert (
        verify_jwt(
            token_no_kid, _oidc(jwks=[jwk], allowed_algorithms=(alg,)), now=1_999_999_500
        ).tenant_id
        == "acme"
    )


def test_verify_rsa_rejects_bad_signature_and_key_mismatch() -> None:
    now = 1_999_999_500
    n, e, _, _ = _rsa_key()
    modulus_len = (n.bit_length() + 7) // 8
    exponent_len = max(1, (e.bit_length() + 7) // 8)
    jwk = {
        "kty": "RSA",
        "kid": "rsa-1",
        "use": "sig",
        "n": b64url_encode(n.to_bytes(modulus_len, "big")),
        "e": b64url_encode(e.to_bytes(exponent_len, "big")),
    }
    config = _oidc(jwks=[jwk], allowed_algorithms=("RS256",))
    token = _sign_rs({"alg": "RS256", "kid": "rsa-1"}, _base_claims())
    parts = token.split(".")
    signature = bytearray(b64url_decode(parts[2]))
    signature[0] ^= 0x01
    with pytest.raises(JWTError, match="verification failed"):
        verify_jwt(f"{parts[0]}.{parts[1]}.{b64url_encode(bytes(signature))}", config, now=now)
    # Wrong length.
    with pytest.raises(JWTError, match="length"):
        verify_jwt(f"{parts[0]}.{parts[1]}.{b64url_encode(b'short')}", config, now=now)
    # Signature integer >= modulus.
    too_big = b"\xff" * modulus_len
    with pytest.raises(JWTError, match="not a valid integer"):
        verify_jwt(f"{parts[0]}.{parts[1]}.{b64url_encode(too_big)}", config, now=now)
    # Tampered header/payload with original signature.
    with pytest.raises(JWTError, match="verification failed"):
        verify_jwt(
            f"{_b64url_json({'alg': 'RS256', 'kid': 'rsa-1'})}.{b64url_encode(json.dumps(_base_claims(tenant_id='other')).encode())}.{parts[2]}",
            config,
            now=now,
        )
    # Unknown kid.
    unknown_token = _sign_rs({"alg": "RS256", "kid": "missing"}, _base_claims())
    with pytest.raises(JWTError, match="Unknown JWT signing key"):
        verify_jwt(unknown_token, config, now=now)
    # No kid with two keys.
    other = dict(jwk, kid="rsa-2")
    no_kid_token = _sign_rs({"alg": "RS256"}, _base_claims())
    with pytest.raises(JWTError, match="kid"):
        verify_jwt(no_kid_token, _oidc(jwks=[jwk, other]), now=now)
    # No RSA keys at all.
    with pytest.raises(JWTError, match="kid"):
        verify_jwt(no_kid_token, _oidc(jwks=[]), now=now)
    # JWK alg mismatch and key use mismatch.
    with pytest.raises(JWTError, match="algorithm"):
        verify_jwt(token, _oidc(jwks=[dict(jwk, alg="RS512")]), now=now)
    with pytest.raises(JWTError, match="Unknown JWT signing key"):
        verify_jwt(token, _oidc(jwks=[dict(jwk, use="enc")]), now=now)
    # Small key rejected when min_rsa_key_bits is raised.
    with pytest.raises(JWTError, match="smaller"):
        verify_jwt(
            token,
            _oidc(jwks=[jwk], min_rsa_key_bits=2048),
            now=now,
        )
    # Wrong key family / malformed JWK.
    with pytest.raises(JWTError, match="Unknown JWT signing key"):
        verify_jwt(token, _oidc(jwks={"keys": [{"kty": "EC", "kid": "rsa-1"}]}), now=now)
    with pytest.raises(JWTError, match="modulus"):
        verify_jwt(
            token,
            _oidc(jwks=[{"kty": "RSA", "kid": "rsa-1", "n": "!!!", "e": "AQAB"}]),
            now=now,
        )
    with pytest.raises(JWTError, match="exponent"):
        verify_jwt(
            token,
            _oidc(
                jwks=[
                    {
                        "kty": "RSA",
                        "kid": "rsa-1",
                        "n": jwk["n"],
                        "e": b64url_encode((2).to_bytes(1, "big")),
                    }
                ]
            ),
            now=now,
        )
    with pytest.raises(JWTError, match="JWKS"):
        verify_jwt(token, _oidc(jwks={"foo": "bar"}), now=now)


def test_jwks_normalization_shapes() -> None:
    n, e, _, _ = _rsa_key()
    modulus_len = (n.bit_length() + 7) // 8
    exponent_len = max(1, (e.bit_length() + 7) // 8)
    jwk = {
        "kty": "RSA",
        "kid": "rsa-1",
        "n": b64url_encode(n.to_bytes(modulus_len, "big")),
        "e": b64url_encode(e.to_bytes(exponent_len, "big")),
    }
    token = _sign_rs({"alg": "RS256", "kid": "rsa-1"}, _base_claims())
    non_dict = "not-a-jwks"
    with pytest.raises(JWTError, match="mapping or a sequence"):
        verify_jwt(token, _oidc(jwks=non_dict), now=1_999_999_500)  # type: ignore[arg-type]
    with pytest.raises(JWTError, match="'keys'"):
        verify_jwt(token, _oidc(jwks={"other": 5}), now=1_999_999_500)
    with pytest.raises(JWTError, match="'keys'"):
        verify_jwt(token, _oidc(jwks={"rsa-1": "bad"}), now=1_999_999_500)  # type: ignore[dict-item]
    with pytest.raises(JWTError, match="duplicate"):
        verify_jwt(
            token,
            _oidc(jwks={"keys": [jwk, jwk]}),
            now=1_999_999_500,
        )
    # Non-mapping and non-RSA entries are ignored.
    assert (
        verify_jwt(
            token, _oidc(jwks={"keys": ["bad", {"kty": "EC", "kid": "x"}, jwk]}), now=1_999_999_500
        ).subject
        == "user-123"
    )


def test_jwks_cache_fetch_ttl_refresh_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    n, e, _, _ = _rsa_key()
    modulus_len = (n.bit_length() + 7) // 8
    exponent_len = max(1, (e.bit_length() + 7) // 8)
    jwk = {
        "kty": "RSA",
        "kid": "rsa-1",
        "n": b64url_encode(n.to_bytes(modulus_len, "big")),
        "e": b64url_encode(e.to_bytes(exponent_len, "big")),
    }
    calls: list[str] = []
    current = {"doc": {"keys": [jwk]}}

    def fetcher(url: str, timeout: float) -> Any:
        calls.append(url)
        assert timeout == 2.0
        if isinstance(current["doc"], Exception):
            raise current["doc"]
        return current["doc"]

    fake_now = [100.0]
    monkeypatch.setattr("causal_stream.security.time.monotonic", lambda: fake_now[0])
    cache = JWKSCache(
        "https://idp.example.test/.well-known/jwks.json",
        timeout_seconds=2.0,
        ttl_seconds=60.0,
        max_keys=2,
        fetcher=fetcher,
    )
    keys = cache.get_keys()
    assert list(keys) == ["rsa-1"]
    assert cache.refresh_count == 1
    assert cache.last_error is None
    assert cache.get_key("rsa-1") == jwk
    assert len(calls) == 1
    # TTL expiry refreshes.
    fake_now[0] = 161.0
    cache.get_keys()
    assert cache.refresh_count == 2
    # get_key triggers refresh for unknown key once, then returns None.
    calls.clear()
    assert cache.get_key("unknown") is None
    assert len(calls) == 1
    # Force refresh and clear.
    cache.get_keys(force_refresh=True)
    assert cache.refresh_count == 4
    cache.clear()
    assert cache.get_keys() == {"rsa-1": jwk}
    # Verify JWT through cache when config has no inline JWKS.
    token = _sign_rs({"alg": "RS256", "kid": "rsa-1"}, _base_claims())
    principal = verify_jwt(token, _oidc(jwks=None), jwks_cache=cache, now=1_999_999_500)
    assert principal.subject == "user-123"
    # A token unknown kid triggers cache lookup and fails cleanly.
    unknown = _sign_rs({"alg": "RS256", "kid": "nope"}, _base_claims())
    with pytest.raises(JWTError, match="Unknown JWT signing key"):
        verify_jwt(unknown, _oidc(jwks=None), jwks_cache=cache, now=1_999_999_500)
    # Fetch error and invalid document.
    current["doc"] = RuntimeError("network down")
    cache.clear()
    with pytest.raises(JWKSFetchError, match="Cannot fetch JWKS"):
        cache.get_keys()
    assert cache.last_error is not None
    current["doc"] = {"keys": []}
    cache.clear()
    with pytest.raises(JWKSFetchError, match="no usable RSA"):
        cache.get_keys()
    current["doc"] = {"keys": [jwk, dict(jwk, kid="rsa-2"), dict(jwk, kid="rsa-3")]}
    cache.clear()
    assert len(cache.get_keys()) == 2
    with pytest.raises(JWKSFetchError):
        cache.get_key("")


def test_jwks_cache_validation() -> None:
    with pytest.raises(SecurityError):
        JWKSCache("ftp://example.test/jwks")
    with pytest.raises(SecurityError):
        JWKSCache("http://example.test/jwks")
    cache = JWKSCache("http://127.0.0.1/jwks", allow_insecure_http=True)
    assert cache.url.startswith("http://127.0.0.1")
    with pytest.raises(SecurityError):
        JWKSCache("https://example.test/jwks", timeout_seconds=0)
    with pytest.raises(SecurityError):
        JWKSCache("https://example.test/jwks", ttl_seconds=float("inf"))
    with pytest.raises(SecurityError):
        JWKSCache("https://example.test/jwks", max_keys=0)
    cache2 = JWKSCache("https://example.test/jwks", fetcher=lambda url, timeout: {"keys": []})
    cache2.clear()
    with pytest.raises(JWKSFetchError):
        cache2.get_keys()


# ---------------------------------------------------------------------------
# RBAC and separation of duties
# ---------------------------------------------------------------------------


def _principal(**overrides: Any) -> Principal:
    values: dict[str, Any] = {
        "subject": "alice@example.test",
        "tenant_id": "acme",
        "roles": ("analyst",),
        "scopes": (),
        "issuer": "https://idp.example.test",
        "email": "alice@example.test",
        "expiry": 2_000_000_000.0,
    }
    values.update(overrides)
    return Principal(**values)


def test_role_scope_matrix_and_effective_scopes() -> None:
    assert set(ROLE_SCOPES) == {"viewer", "analyst", "operator", "approver", "admin", "service"}
    assert set(ROLE_SCOPES["viewer"]) == {"read"}
    assert set(ROLE_SCOPES["analyst"]) == {"read", "ope"}
    assert set(ROLE_SCOPES["operator"]) == {"read", "rank", "events", "ope", "features"}
    assert set(ROLE_SCOPES["approver"]) == {"read", "ope"}
    assert set(ROLE_SCOPES["admin"]) == set(CAUSALSTREAM_SCOPES)
    assert set(ROLE_SCOPES["service"]) == {"rank", "events", "ope", "features"}
    assert set(ACTION_SCOPES) == {
        "policy:read",
        "policy:register",
        "policy:approve",
        "policy:reject",
        "rank:serve",
        "events:ingest",
        "feature:read",
        "feature:write",
        "catalog:write",
        "ope:evaluate",
        "ope:slate",
        "evidence:export",
        "rollout:advance",
        "rollout:rollback",
        "rollout:reset",
        "key:create",
        "key:revoke",
        "audit:read",
        "audit:export",
        "incident:manage",
    }
    for role, scopes in ROLE_SCOPES.items():
        principal = _principal(roles=(role,))
        assert effective_scopes(principal) == frozenset(scopes)
    assert effective_scopes(_principal(roles=("unknown",))) == frozenset()
    assert effective_scopes(_principal(roles=(), scopes=("read", "bogus", " OPE "))) == frozenset(
        {"read", "ope"}
    )
    assert effective_scopes(_principal(roles=("viewer",), scopes=("admin",))) == frozenset(
        CAUSALSTREAM_SCOPES
    )
    assert effective_scopes(_principal(roles=("viewer", "admin"))) == frozenset(CAUSALSTREAM_SCOPES)
    assert has_scope(_principal(roles=("operator",)), "events")
    assert not has_scope(_principal(roles=("viewer",)), "ope")


def test_authorize_actions_and_tenant_isolation() -> None:
    viewer = _principal(roles=("viewer",))
    analyst = _principal(roles=("analyst",))
    operator = _principal(roles=("operator",))
    approver = _principal(roles=("approver",))
    admin = _principal(roles=("admin",))
    service = _principal(roles=("service",), tenant_id=None)

    assert authorize(viewer, "policy:read").allowed
    assert not authorize(viewer, "ope:evaluate").allowed
    assert "missing required scope" in authorize(viewer, "ope:evaluate").reason
    assert authorize(analyst, "ope:evaluate").allowed
    assert authorize(analyst, "ope:slate").allowed
    assert authorize(analyst, "evidence:export").allowed
    assert not authorize(analyst, "policy:register").allowed
    assert not authorize(analyst, "policy:approve").allowed

    for action, scope in ACTION_SCOPES.items():
        decision = authorize(operator, action)
        if action in {"policy:approve", "policy:reject"}:
            assert not decision.allowed
        elif scope in {"read", "rank", "events", "ope", "features"}:
            assert decision.allowed, action
        else:
            assert not decision.allowed, action

    assert authorize(approver, "policy:approve").allowed
    assert "approver" in authorize(approver, "policy:approve").reason
    assert authorize(approver, "policy:reject").allowed
    assert not authorize(approver, "key:create").allowed
    assert not authorize(approver, "policy:register").allowed

    for action in ACTION_SCOPES:
        decision = authorize(admin, action)
        assert decision.allowed, action
        assert decision.reason == "admin override"
        assert decision
        assert decision.as_dict()["allowed"] is True
    assert authorize(_principal(roles=("viewer",), scopes=("admin",)), "key:create").allowed

    for action in ACTION_SCOPES:
        decision = authorize(service, action)
        expected = ACTION_SCOPES[action] in {"rank", "events", "ope", "features"}
        assert decision.allowed is expected, action
        assert decision.allowed is expected

    # Tenant binding is enforced before admin override.
    denied = authorize(admin, "policy:read", resource_tenant_id="other")
    assert not denied.allowed
    assert "tenant" in denied.reason
    assert authorize(viewer, "policy:read", resource_tenant_id="acme").allowed
    assert not authorize(
        _principal(tenant_id=None, roles=("viewer",)), "policy:read", resource_tenant_id="acme"
    ).allowed
    assert authorize(admin, "policy:read", resource_tenant_id="acme").allowed
    assert not authorize(service, "rank:serve", resource_tenant_id="acme").allowed
    assert "no tenant binding" in authorize(service, "rank:serve", resource_tenant_id="acme").reason
    assert authorize(service, "rank:serve").allowed
    assert not authorize(viewer, "unknown:action").allowed
    assert "unknown action" in authorize(viewer, "unknown:action").reason
    assert not authorize(_principal(roles=("mystery",)), "policy:read").allowed
    assert "no recognized role" in authorize(_principal(roles=("mystery",)), "policy:read").reason
    assert not authorize("not-a-principal", "policy:read").allowed  # type: ignore[arg-type]
    assert "invalid principal" in authorize("not-a-principal", "policy:read").reason  # type: ignore[arg-type]
    assert not authorize(viewer, "").allowed


def test_can_approve_separation_of_duties_and_break_glass() -> None:
    approver = _principal(subject="bob", email="bob@example.test", roles=("approver",))
    admin = _principal(subject="root", email="root@example.test", roles=("admin",))
    analyst = _principal(subject="carol", roles=("analyst",))

    allowed = can_approve(approver, "alice")
    assert allowed.allowed
    assert allowed
    assert "registrant differs" in allowed.reason
    self_email = can_approve(approver, "BOB@example.test")
    assert not self_email.allowed  # approver's own email also counts as self
    self_subject = can_approve(_principal(subject="alice", roles=("approver",)), "alice")
    assert not self_subject.allowed
    assert "separation of duties" in self_subject.reason
    self_prefixed = can_approve(
        _principal(subject="alice", email="alice@example.test", roles=("approver",)),
        "customer:alice@example.test",
    )
    assert not self_prefixed.allowed
    self_admin = can_approve(admin, "root")
    assert not self_admin.allowed
    assert "separation of duties" in self_admin.reason
    break_glass = can_approve(admin, "root", allow_break_glass=True)
    assert break_glass.allowed
    assert "break-glass" in break_glass.reason
    assert not can_approve(approver, "bob", allow_break_glass=True).allowed
    assert not can_approve(analyst, "alice").allowed
    assert can_approve(admin, "alice").allowed
    assert not can_approve(approver, None).allowed
    assert "registrant identity is required" in can_approve(approver, None).reason
    assert not can_approve(approver, "  ").allowed
    assert can_approve(approver, "alice", "policy:reject").allowed
    assert not can_approve(approver, "alice", "policy:register").allowed
    assert "not an approval action" in can_approve(approver, "alice", "policy:register").reason
    # Tenant check is inherited from authorize.
    tenant_denied = can_approve(admin, "alice", resource_tenant_id="other")
    assert not tenant_denied.allowed
    # Missing email/subject edge: self subject still matched.
    no_email = _principal(subject="dave", email=None, roles=("approver",))
    assert not can_approve(no_email, "dave").allowed
    assert can_approve(no_email, "dave2").allowed


def test_principal_serialization_is_audit_safe() -> None:
    principal = _principal(roles=("analyst", "viewer"))
    data = serialize_principal(principal)
    assert data == {
        "subject": "alice@example.test",
        "tenant_id": "acme",
        "roles": ["analyst", "viewer"],
        "scopes": [],
        "issuer": "https://idp.example.test",
        "email": "alice@example.test",
        "expiry": 2_000_000_000.0,
    }
    assert audit_safe_principal(principal) == data
    assert "token" not in json.dumps(data).lower()
    assert AccessDecision(True, "ok", "policy:read").as_dict()["required_scope"] is None


# ---------------------------------------------------------------------------
# API-key lifecycle and secrets
# ---------------------------------------------------------------------------


def test_generate_split_hash_and_verify_api_secret() -> None:
    for prefix in ("cs_live", "cs_test", "cs_ops"):
        secret = generate_api_secret(prefix)
        assert secret.startswith(prefix + "_")
        assert split_api_secret(secret) == (prefix, secret[len(prefix) + 1 :])
        assert split_api_secret(secret, allowed_prefixes=(prefix,)) is not None
        digest = hash_api_secret(secret)
        assert len(digest) == 64
        assert digest == hashlib.sha256(secret.encode()).hexdigest()
        assert verify_api_secret(secret, digest)
        assert not verify_api_secret(secret + "x", digest)
        assert not verify_api_secret("", digest)
        assert not verify_api_secret(secret, digest.upper())
        assert not verify_api_secret(secret, "not-a-hash")
        assert not verify_api_secret(secret, "0" * 63)
        assert secret not in digest
    with pytest.raises(KeyLifecycleError):
        generate_api_secret("BAD PREFIX")
    with pytest.raises(KeyLifecycleError):
        generate_api_secret("cs_live", nbytes=8)
    with pytest.raises(KeyLifecycleError):
        generate_api_secret("cs_live", nbytes=65)
    with pytest.raises(KeyLifecycleError):
        hash_api_secret("")
    with pytest.raises(KeyLifecycleError):
        hash_api_secret("x" * 4097)
    assert split_api_secret("unknown_prefix_value") is None
    assert split_api_secret("") is None
    assert split_api_secret(123) is None  # type: ignore[arg-type]
    assert split_api_secret("cs_live_") is None
    key_id = generate_key_id()
    assert key_id.startswith("key_")
    assert len(key_id) == 16
    assert generate_key_id() != generate_key_id()
    # At least 16 random bytes of entropy in the token body.
    token = generate_api_secret("cs_live", nbytes=16).split("_", 2)[2]
    assert len(token) >= 20


def test_key_lifecycle_evaluation_states() -> None:
    base = create_key_lifecycle_record(now=100.0, scopes=("read", "ope"), prefix="cs_live")
    assert base.public_dict()["key_id"] == base.key_id
    assert base.public_dict()["scopes"] == ["ope", "read"]
    assert "secret" not in base.public_dict()
    decision = evaluate_key_lifecycle(base, now=100.0)
    assert decision.active and decision.status == "active"
    assert decision.key_id == base.key_id
    assert evaluate_key_lifecycle(base, now=99.0).status == "not_yet_valid"
    assert evaluate_key_lifecycle(base, now=90.0, clock_skew_seconds=15.0).active

    expires = create_key_lifecycle_record(now=100.0, ttl_seconds=60.0)
    assert evaluate_key_lifecycle(expires, now=159.9).active
    expired = evaluate_key_lifecycle(expires, now=160.0)
    assert not expired.active and expired.status == "expired"
    assert evaluate_key_lifecycle(expires, now=161.0, clock_skew_seconds=5.0).active
    assert evaluate_key_lifecycle(expires, now=166.0, clock_skew_seconds=5.0).status == "expired"

    revoked = create_key_lifecycle_record(now=100.0)
    revoked = ApiKeyLifecycleRecord(**{**revoked.__dict__, "revoked_at": 110.0})
    assert evaluate_key_lifecycle(revoked, now=105.0).status == "revoked"
    assert evaluate_key_lifecycle(revoked, now=115.0).status == "revoked"

    grace = ApiKeyLifecycleRecord(
        key_id="key_grace1",
        prefix="cs_live",
        issued_at=100.0,
        rotated_at=200.0,
        grace_until=300.0,
        replacement_key_id="key_new1",
    )
    assert evaluate_key_lifecycle(grace, now=250.0).status == "grace"
    assert evaluate_key_lifecycle(grace, now=250.0).active
    assert evaluate_key_lifecycle(grace, now=300.0).status == "rotated"
    assert not evaluate_key_lifecycle(grace, now=300.0).active
    assert evaluate_key_lifecycle(grace, now=300.0, clock_skew_seconds=10.0).active
    no_grace = ApiKeyLifecycleRecord(
        key_id="key_nograce",
        prefix="cs_live",
        issued_at=100.0,
        rotated_at=200.0,
    )
    assert evaluate_key_lifecycle(no_grace, now=201.0).status == "rotated"
    # Expiry wins over grace.
    expiring_grace = ApiKeyLifecycleRecord(
        key_id="key_grace2",
        prefix="cs_live",
        issued_at=100.0,
        expires_at=260.0,
        rotated_at=200.0,
        grace_until=300.0,
    )
    assert evaluate_key_lifecycle(expiring_grace, now=270.0).status == "expired"
    # Invalid metadata and clocks fail closed.
    invalid = ApiKeyLifecycleRecord(key_id="key_bad", prefix="cs_live", issued_at=float("nan"))
    assert evaluate_key_lifecycle(invalid, now=100.0).status == "invalid"
    assert evaluate_key_lifecycle(base, now=float("inf")).status == "invalid"
    assert evaluate_key_lifecycle(base, now=100.0, clock_skew_seconds=-1).status == "invalid"
    assert (
        evaluate_key_lifecycle(
            ApiKeyLifecycleRecord(key_id="bad id", prefix="cs_live", issued_at=100.0), now=100.0
        ).status
        == "invalid"
    )
    assert (
        evaluate_key_lifecycle(
            ApiKeyLifecycleRecord(key_id="key_ok", prefix="BAD", issued_at=100.0), now=100.0
        ).status
        == "invalid"
    )
    assert evaluate_key_lifecycle(base).status != "invalid"


def test_key_creation_and_rotation_validation() -> None:
    with pytest.raises(KeyLifecycleError):
        create_key_lifecycle_record(now=-1)
    with pytest.raises(KeyLifecycleError):
        create_key_lifecycle_record(now=1, ttl_seconds=0)
    with pytest.raises(KeyLifecycleError):
        create_key_lifecycle_record(now=1, prefix="BAD")
    with pytest.raises(KeyLifecycleError):
        create_key_lifecycle_record(now=1, scopes=("read", "bogus"))
    with pytest.raises(KeyLifecycleError):
        create_key_lifecycle_record(now=1, scopes="read")  # type: ignore[arg-type]
    with pytest.raises(KeyLifecycleError):
        create_key_lifecycle_record(now=1, key_id="x")
    record = create_key_lifecycle_record(now=100.0, key_id="key_old1")
    old, new = plan_key_rotation(
        record,
        now=200.0,
        grace_seconds=60.0,
        ttl_seconds=600.0,
        prefix="cs_test",
        scopes=("read",),
        new_key_id="key_new1",
    )
    assert old.rotated_at == 200.0
    assert old.grace_until == 260.0
    assert old.replacement_key_id == "key_new1"
    assert new.key_id == "key_new1"
    assert new.prefix == "cs_test"
    assert new.scopes == ("read",)
    assert new.expires_at == 800.0
    assert evaluate_key_lifecycle(old, now=220.0).status == "grace"
    assert evaluate_key_lifecycle(new, now=220.0).status == "active"
    zero_old, zero_new = plan_key_rotation(record, now=200.0, grace_seconds=0.0)
    assert zero_new.key_id != record.key_id
    assert evaluate_key_lifecycle(zero_old, now=200.0).status == "rotated"
    # Rotation errors.
    with pytest.raises(KeyLifecycleError, match="max_grace_seconds"):
        plan_key_rotation(record, now=200.0, grace_seconds=10.0, max_grace_seconds=5.0)
    with pytest.raises(KeyLifecycleError):
        plan_key_rotation(record, now=200.0, grace_seconds=-1)
    with pytest.raises(KeyLifecycleError, match="already rotated"):
        plan_key_rotation(old, now=210.0)
    with pytest.raises(KeyLifecycleError, match="inactive"):
        plan_key_rotation(
            ApiKeyLifecycleRecord(
                key_id="key_revoked", prefix="cs_live", issued_at=1.0, revoked_at=2.0
            ),
            now=10.0,
        )
    with pytest.raises(KeyLifecycleError, match="must differ"):
        plan_key_rotation(record, now=200.0, new_key_id=record.key_id)
    with pytest.raises(KeyLifecycleError):
        plan_key_rotation(record, now=float("nan"))

    outcome = rotate_api_key(record, now=200.0, grace_seconds=30.0)
    assert outcome.previous.rotated_at == 200.0
    assert outcome.replacement.rotated_at is None
    assert outcome.secret.startswith(outcome.replacement.prefix + "_")
    assert verify_api_secret(outcome.secret, outcome.secret_hash)
    assert outcome.secret not in outcome.secret_hash
    assert not evaluate_key_lifecycle(outcome.previous, now=231.0).active
    assert evaluate_key_lifecycle(outcome.replacement, now=231.0).active


# ---------------------------------------------------------------------------
# ASGI body-size middleware
# ---------------------------------------------------------------------------


async def _invoke_asgi(
    app: Any,
    scope: dict[str, Any],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    index = 0

    async def receive() -> dict[str, Any]:
        nonlocal index
        if index < len(incoming):
            message = incoming[index]
            index += 1
            return message
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)
    return sent


def _http_scope(
    path: str = "/api", headers: list[tuple[bytes, bytes]] | None = None
) -> dict[str, Any]:
    return {"type": "http", "method": "POST", "path": path, "headers": headers or []}


def test_body_size_middleware_streaming_rechunked_and_under_limit() -> None:
    import asyncio

    received: list[bytes] = []

    async def inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                break
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        received.append(body)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    middleware = BodySizeLimitMiddleware(inner, max_bytes=10)
    # One chunk under the limit works and is delivered intact.
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            _http_scope(),
            [{"type": "http.request", "body": b"hello", "more_body": False}],
        )
    )
    assert received == [b"hello"]
    assert sent[0]["status"] == 200
    # Multiple chunks under limit are replayed as one body.
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            _http_scope(),
            [
                {"type": "http.request", "body": b"1234", "more_body": True},
                {"type": "http.request", "body": b"5678", "more_body": True},
                {"type": "http.request", "body": b"9", "more_body": False},
            ],
        )
    )
    assert received[-1] == b"123456789"
    assert sent[0]["status"] == 200
    # Empty request body works.
    sent = asyncio.run(
        _invoke_asgi(
            middleware, _http_scope(), [{"type": "http.request", "body": b"", "more_body": False}]
        )
    )
    assert received[-1] == b""
    assert sent[0]["status"] == 200


def test_body_size_middleware_content_length_early_reject_and_streaming_reject() -> None:
    import asyncio

    called = 0

    async def inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
        nonlocal called
        called += 1
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    middleware = BodySizeLimitMiddleware(inner, max_bytes=10)
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            _http_scope(headers=[(b"content-length", b"11")]),
            [{"type": "http.request", "body": b"never-read", "more_body": False}],
        )
    )
    assert called == 0
    assert sent[0]["status"] == 413
    headers = dict(sent[0]["headers"])
    assert headers[b"content-type"] == b"application/json"
    assert headers[b"connection"] == b"close"
    payload = json.loads(sent[1]["body"])
    assert "maximum size of 10 bytes" in payload["detail"]
    assert headers[b"content-length"] == str(len(sent[1]["body"])).encode()
    # Streaming chunks without Content-Length are rejected before app invocation.
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            _http_scope(),
            [
                {"type": "http.request", "body": b"123456", "more_body": True},
                {"type": "http.request", "body": b"78901", "more_body": True},
                {"type": "http.request", "body": b"should-not-be-read", "more_body": False},
            ],
        )
    )
    assert called == 0
    assert sent[0]["status"] == 413
    # Exact Content-Length limit passes through.
    messages = iter([{"type": "http.request", "body": b"0123456789", "more_body": False}])
    sent2: list[dict[str, Any]] = []

    async def receive2() -> dict[str, Any]:
        return next(messages, {"type": "http.disconnect"})

    async def send2(message: dict[str, Any]) -> None:
        sent2.append(message)

    asyncio.run(middleware(_http_scope(headers=[(b"Content-Length", b"10")]), receive2, send2))
    assert called == 1
    assert sent2[0]["status"] == 200


def test_body_size_middleware_exempt_invalid_and_edge_cases() -> None:
    import asyncio

    seen: list[bytes] = []

    async def inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            seen.append(str(scope["type"]).encode())
        else:
            message = await receive()
            seen.append(message.get("body", b""))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    with pytest.raises(SecurityError):
        BodySizeLimitMiddleware(inner, max_bytes=0)
    with pytest.raises(SecurityError):
        BodySizeLimitMiddleware(inner, max_bytes=10, exempt_paths=("no-slash",))
    middleware = BodySizeLimitMiddleware(
        inner, max_bytes=4, exempt_paths={"/healthz"}, exempt_prefixes=("/metrics/",)
    )
    assert middleware.is_exempt("/healthz")
    assert middleware.is_exempt("/metrics/queue")
    assert not middleware.is_exempt("/api")

    # Exempt path bypasses the Content-Length rejection and receives body.
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            _http_scope("/healthz", headers=[(b"content-length", b"999")]),
            [{"type": "http.request", "body": b"exempt-body", "more_body": False}],
        )
    )
    assert sent[0]["status"] == 200
    assert seen[-1] == b"exempt-body"
    # Non-http scopes pass through.
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            {"type": "websocket", "path": "/ws"},
            [],
        )
    )
    assert sent[0]["status"] == 200
    assert seen[-1] == b"websocket"

    # Invalid Content-Length variants.
    for headers in (
        [(b"content-length", b"abc")],
        [(b"content-length", b"-1")],
        [(b"content-length", b"1"), (b"content-length", b"2")],
    ):
        sent = asyncio.run(_invoke_asgi(middleware, _http_scope(headers=headers), []))
        assert sent[0]["status"] == 400
    # Duplicate identical Content-Length passes.
    sent = asyncio.run(
        _invoke_asgi(
            middleware,
            _http_scope(headers=[(b"content-length", b"3"), (b"content-length", b"3")]),
            [{"type": "http.request", "body": b"abc", "more_body": False}],
        )
    )
    assert sent[0]["status"] == 200

    # Client disconnect before body returns without calling inner app.
    class Counting:
        def __init__(self) -> None:
            self.calls = 0

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            self.calls += 1

    counter = Counting()
    limit_only = BodySizeLimitMiddleware(counter, max_bytes=4)  # type: ignore[arg-type]
    sent = asyncio.run(_invoke_asgi(limit_only, _http_scope(), [{"type": "http.disconnect"}]))
    assert sent == []
    assert counter.calls == 0
    # Unknown ASGI message and oversized chunk count.
    sent = asyncio.run(_invoke_asgi(limit_only, _http_scope(), [{"type": "websocket.receive"}]))
    assert sent[0]["status"] == 400
    sent = asyncio.run(
        _invoke_asgi(
            BodySizeLimitMiddleware(counter, max_bytes=100, max_chunks=1),  # type: ignore[arg-type]
            _http_scope(),
            [
                {"type": "http.request", "body": b"a", "more_body": True},
                {"type": "http.request", "body": b"b", "more_body": False},
            ],
        )
    )
    assert sent[0]["status"] == 413
    assert counter.calls == 0
    # Non-bytes chunk rejected.
    sent = asyncio.run(
        _invoke_asgi(
            limit_only,
            _http_scope(),
            [{"type": "http.request", "body": "text", "more_body": False}],
        )
    )
    assert sent[0]["status"] == 400
    # Invalid Unicode content-length header bytes.
    sent = asyncio.run(
        _invoke_asgi(
            limit_only,
            _http_scope(headers=[(b"content-length", b"\xff")]),
            [],
        )
    )
    assert sent[0]["status"] == 400
    # String header names/values are accepted defensively.
    sent = asyncio.run(
        _invoke_asgi(
            limit_only,
            {
                "type": "http",
                "method": "POST",
                "path": "/api",
                "headers": [("Content-Length", "99")],
            },
            [],
        )
    )
    assert sent[0]["status"] == 413


# ---------------------------------------------------------------------------
# Failed-auth limiter
# ---------------------------------------------------------------------------


def test_failed_auth_limiter_backoff_window_and_reset() -> None:
    limiter = FailedAuthLimiter(
        failure_window_seconds=60.0,
        base_backoff_seconds=2.0,
        max_backoff_seconds=10.0,
        threshold=3,
        clock=lambda: 1000.0,
    )
    assert limiter.check("ip:1", now=0.0) == 0.0
    assert limiter.record_failure("ip:1", now=0.0) == 0.0
    assert limiter.record_failure("ip:1", now=1.0) == 0.0
    third = limiter.record_failure("ip:1", now=2.0)
    assert third == 2.0
    assert limiter.is_blocked("ip:1", now=3.0)
    assert limiter.retry_after("ip:1", now=2.5) == 1.5
    assert not limiter.is_blocked("ip:1", now=4.0)
    # Fourth failure doubles backoff and extensions accumulate.
    fourth = limiter.record_failure("ip:1", now=4.1)
    assert fourth == 4.0
    fifth = limiter.record_failure("ip:1", now=5.0)
    assert fifth == 8.0
    sixth = limiter.record_failure("ip:1", now=6.0)
    assert sixth == 10.0
    # Failure outside the window ages out.
    assert limiter.check("ip:1", now=200.0) == 0.0
    assert limiter.record_failure("ip:1", now=200.0) == 0.0
    # Other keys are isolated and success resets state.
    assert limiter.check("ip:2", now=100.0) == 0.0
    for _ in range(3):
        limiter.record_failure("ip:2", now=100.0)
    assert limiter.is_blocked("ip:2", now=100.0)
    limiter.record_success("ip:2")
    assert not limiter.is_blocked("ip:2", now=100.0)
    assert limiter.check("missing", now=100.0) == 0.0
    # Composite and long keys.
    assert limiter.composite_key(ip="1.2.3.4", key_id="key_1") == "ip=1.2.3.4|key=key_1"
    assert limiter.composite_key() == "anonymous"
    assert limiter.normalize_key("   ") == "anonymous"
    long_key = "x" * 300
    assert limiter.normalize_key(long_key).startswith("h:")
    limiter.record_failure(long_key, now=10.0)
    assert limiter.stats()["entries"] >= 1
    limiter.clear()
    assert limiter.stats() == {"entries": 0, "blocked_entries": 0}


def test_failed_auth_limiter_bounds_memory_and_default_clock() -> None:
    limiter = FailedAuthLimiter(threshold=2, max_entries=2, base_backoff_seconds=1.0)
    limiter.record_failure("a")
    limiter.record_failure("b")
    limiter.record_failure("c")
    assert limiter.stats()["entries"] == 2
    assert limiter.check("a") == 0.0
    # Default clock path works, and blocked entry count is tracked.
    limiter.record_failure("x")
    assert limiter.record_failure("x") >= 1.0
    assert limiter.stats()["blocked_entries"] >= 1
    for kwargs in (
        {"failure_window_seconds": 0},
        {"base_backoff_seconds": 0},
        {"max_backoff_seconds": 0},
        {"max_backoff_seconds": 0.5, "base_backoff_seconds": 1.0},
        {"threshold": 0},
        {"max_entries": 0},
    ):
        with pytest.raises(SecurityError):
            FailedAuthLimiter(**kwargs)  # type: ignore[arg-type]


def test_failed_auth_limiter_thread_safety() -> None:
    limiter = FailedAuthLimiter(threshold=5, base_backoff_seconds=1.0, max_backoff_seconds=100.0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: limiter.record_failure("race", now=10.0), range(40)))
    assert any(value > 0 for value in results)
    # At most 40 in-window failures tracked, and blocked state is consistent.
    assert limiter.stats()["entries"] == 1
    assert limiter.check("race", now=10.0) > 0


# ---------------------------------------------------------------------------
# Sliding-window rate limiter
# ---------------------------------------------------------------------------


def test_rate_limit_rule_selection_and_window_behavior() -> None:
    rules = {
        "rank": RateLimitRule(2, 10.0),
        "events": RateLimitRule(3, 60.0),
        "/v1/custom": RateLimitRule(1, 5.0),
    }
    limiter = SlidingWindowRateLimiter(rules, default_rule=RateLimitRule(5, 1.0))
    assert limiter.rule_for("rank").limit == 2
    assert limiter.rule_for("unknown", "/v1/custom").limit == 1
    assert limiter.rule_for("unknown").limit == 5

    first = limiter.check("rank", "key_a", now=0.0)
    assert first.allowed and first.remaining == 1 and first.limit == 2
    assert first.retry_after == 0.0 and first.reset_after == 10.0
    second = limiter.check("rank", "key_a", now=1.0)
    assert second.allowed and second.remaining == 0
    third = limiter.check("rank", "key_a", now=2.0)
    assert not third.allowed and third.remaining == 0
    assert third.retry_after == pytest.approx(8.0)
    assert third.reset_after == pytest.approx(8.0)
    # Separate key and scope are independent.
    assert limiter.check("rank", "key_b", now=2.0).allowed
    assert limiter.check("events", "key_a", now=2.0).allowed
    # Route-based rule selection.
    route_decision = limiter.check("unknown", "key_a", route="/v1/custom", now=2.0)
    assert route_decision.allowed and route_decision.limit == 1
    assert not limiter.check("unknown", "key_a", route="/v1/custom", now=2.0).allowed
    # After the first timestamp expires, a slot opens.
    assert not limiter.check("rank", "key_a", now=9.9).allowed
    allowed = limiter.check("rank", "key_a", now=10.1)
    assert allowed.allowed
    assert allowed.remaining == 0
    # At the exact window boundary the oldest entry expires.
    limiter2 = SlidingWindowRateLimiter({"x": RateLimitRule(1, 10.0)})
    assert limiter2.check("x", "k", now=0.0).allowed
    assert limiter2.check("x", "k", now=10.0).allowed
    # Bucket key hides raw identifiers.
    key = limiter.bucket_key("rank", "secret-customer-key", "/v1/rank")
    assert "secret-customer-key" not in key
    assert "secret" not in key or "secret-customer-key" not in key
    assert limiter.bucket_key("rank", "secret-customer-key", "/v1/rank") == key
    assert key != limiter.bucket_key("rank", "other", "/v1/rank")


def test_rate_limit_cost_reset_and_validation() -> None:
    limiter = SlidingWindowRateLimiter({"events": RateLimitRule(5, 10.0)})
    assert limiter.check("events", "k", cost=3, now=0.0).remaining == 2
    denied = limiter.check("events", "k", cost=3, now=1.0)
    assert not denied.allowed
    assert denied.retry_after == pytest.approx(9.0)
    too_much = limiter.check("events", "k", cost=6, now=1.0)
    assert not too_much.allowed and too_much.retry_after == 10.0
    assert limiter.check("events", "k", cost=2, now=2.0).allowed
    assert limiter.check("events", "k", cost=1, now=2.0).allowed is False
    # Reset a specific bucket or all buckets.
    limiter.reset(scope="events", key="k")
    assert limiter.check("events", "k", cost=5, now=3.0).allowed
    limiter.reset()
    assert limiter.stats()["buckets"] == 0
    # Reset with incomplete filter clears all buckets.
    assert limiter.check("events", "a", now=4.0).allowed
    limiter.reset(scope="events")
    assert limiter.stats()["buckets"] == 0
    # Default clock path and empty-bucket edge.
    default_limiter = SlidingWindowRateLimiter({"x": RateLimitRule(1, 30.0)})
    assert default_limiter.check("x", "k").allowed
    assert not default_limiter.check("x", "k").allowed
    # Invalid inputs.
    for kwargs in (
        {"limit": 0, "window_seconds": 1.0},
        {"limit": 1, "window_seconds": 0.0},
        {"limit": True, "window_seconds": 1.0},
        {"limit": 1, "window_seconds": float("nan")},
    ):
        with pytest.raises(SecurityError):
            RateLimitRule(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(SecurityError):
        SlidingWindowRateLimiter(max_buckets=0)
    with pytest.raises(SecurityError):
        SlidingWindowRateLimiter({"": RateLimitRule(1, 1.0)})
    with pytest.raises(SecurityError):
        SlidingWindowRateLimiter({"x": "bad"})  # type: ignore[dict-item]
    with pytest.raises(SecurityError):
        limiter.check("", "k")
    with pytest.raises(SecurityError):
        limiter.check("events", "k", cost=0)
    with pytest.raises(SecurityError):
        limiter.check("events", "k", now=float("nan"))
    with pytest.raises(SecurityError):
        limiter.check("events", "k", now=-1.0)


def test_rate_limit_bounded_buckets_eviction_and_golden_path() -> None:
    limiter = SlidingWindowRateLimiter(
        {"x": RateLimitRule(1, 60.0)}, max_buckets=2, default_rule=RateLimitRule(1, 60.0)
    )
    assert limiter.check("x", "a", now=0.0).allowed
    assert limiter.check("x", "b", now=1.0).allowed
    assert limiter.stats()["buckets"] == 2
    # Touch "a" (denied) so "b" becomes the least recently used bucket.
    assert not limiter.check("x", "a", now=2.0).allowed
    # Adding "c" evicts the least recently used bucket "b".
    assert limiter.check("x", "c", now=3.0).allowed
    assert limiter.stats()["buckets"] == 2
    # "a" is still tracked and denied; evicted "b" starts with a fresh bucket.
    assert not limiter.check("x", "a", now=4.0).allowed
    assert limiter.check("x", "b", now=4.0).allowed
    assert limiter.stats()["buckets"] == 2
    # Adding "d" evicts the oldest bucket; memory stays bounded.
    assert limiter.check("x", "d", now=5.0).allowed
    assert limiter.stats()["buckets"] == 2
    stats = limiter.stats()
    assert stats["max_buckets"] == 2
    assert stats["entries"] <= 2
    # An empty bucket after time passes is recreated cleanly.
    assert limiter.check("x", "e", now=200.0).allowed
    assert limiter.stats()["buckets"] <= 2
    assert limiter.check("x", "e", now=200.5).allowed is False


def test_rate_limit_shared_store_hook_and_concurrency() -> None:
    class FakeStore:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int, float, float, int]] = []
            self.resets = 0
            self.result = SharedRateLimitResult(True, 4, 0.0)

        def consume(
            self,
            bucket_key: str,
            *,
            limit: int,
            window_seconds: float,
            now: float,
            cost: int = 1,
        ) -> SharedRateLimitResult:
            self.calls.append((bucket_key, limit, window_seconds, now, cost))
            return self.result

        def reset(self) -> None:
            self.resets += 1

    store = FakeStore()
    limiter = SlidingWindowRateLimiter(
        {"rank": RateLimitRule(5, 1.0)}, store=store, clock=lambda: 50.0
    )
    decision = limiter.check("rank", "key_a", cost=2)
    assert decision.allowed and decision.remaining == 4
    assert len(store.calls) == 1
    assert store.calls[0][1:] == (5, 1.0, 50.0, 2)
    store.result = SharedRateLimitResult(False, 99, 3.5)
    denied = limiter.check("rank", "key_a")
    assert not denied.allowed
    assert denied.remaining == 5  # clamped to limit
    assert denied.retry_after == 3.5
    limiter.reset()
    assert store.resets == 1
    store.result = SharedRateLimitResult(True, -1, 0.0)
    with pytest.raises(SecurityError, match="invalid result"):
        limiter.check("rank", "key_a")
    store.result = "not-a-result"  # type: ignore[assignment]
    with pytest.raises(SecurityError, match="invalid result"):
        limiter.check("rank", "key_a")

    # Thread safety: exactly 10 of 60 concurrent requests are allowed.
    local = SlidingWindowRateLimiter({"rank": RateLimitRule(10, 60.0)})
    start = threading.Event()

    def worker(_: int) -> bool:
        start.wait(timeout=5.0)
        return local.check("rank", "shared-key", now=100.0).allowed

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker, i) for i in range(60)]
        start.set()
        decisions = [future.result(timeout=5.0) for future in futures]
    assert sum(decisions) == 10
    assert local.stats()["entries"] == 10


# ---------------------------------------------------------------------------
# TOTP and replay guard
# ---------------------------------------------------------------------------


def test_totp_rfc6238_vectors() -> None:
    secret_sha1 = base64.b32encode(b"12345678901234567890").decode("ascii")
    sha1_vectors = [
        (59, "94287082"),
        (1_111_111_109, "07081804"),
        (1_111_111_111, "14050471"),
        (1_234_567_890, "89005924"),
        (2_000_000_000, "69279037"),
        (20_000_000_000, "65353130"),
    ]
    for now, expected in sha1_vectors:
        step = totp_step(now)
        assert hotp(secret_sha1, step, digits=8) == expected
        assert verify_totp(secret_sha1, expected, now=now, digits=8)
    # RFC 6238 SHA-256 and SHA-512 vectors (selected values).
    secret_sha256 = base64.b32encode(b"12345678901234567890123456789012").decode("ascii")
    assert hotp(secret_sha256, totp_step(59), digits=8, algorithm="sha256") == "46119246"
    assert hotp(secret_sha256, totp_step(1_111_111_109), digits=8, algorithm="sha256") == "68084774"
    assert (
        hotp(secret_sha256, totp_step(20_000_000_000), digits=8, algorithm="sha256") == "77737706"
    )
    secret_sha512 = base64.b32encode(
        b"1234567890123456789012345678901234567890123456789012345678901234"
    ).decode("ascii")
    assert hotp(secret_sha512, totp_step(59), digits=8, algorithm="sha512") == "90693936"
    assert hotp(secret_sha512, totp_step(1_111_111_109), digits=8, algorithm="sha512") == "25091201"
    assert verify_totp(secret_sha512, "90693936", now=59, digits=8, algorithm="sha512", window=0)
    # Base32 lower-case, spaces and padding are accepted; invalid secrets raise.
    padded = base64.b32encode(b"12345678901234567890").decode("ascii")
    assert verify_totp(padded.lower(), "94287082", now=59, digits=8)
    assert verify_totp(padded + "====", "94287082", now=59, digits=8)
    for bad in ("", "!!!!", 123, b"\xff"):
        with pytest.raises(SecurityError):
            hotp(bad, 1)  # type: ignore[arg-type]
    with pytest.raises(SecurityError):
        hotp(secret_sha1, -1)
    with pytest.raises(SecurityError):
        hotp(secret_sha1, True)  # type: ignore[arg-type]
    with pytest.raises(SecurityError):
        hotp(secret_sha1, 1, digits=5)
    with pytest.raises(SecurityError):
        hotp(secret_sha1, 1, algorithm="md5")
    with pytest.raises(SecurityError):
        totp_step(-1)
    with pytest.raises(SecurityError):
        totp_step(float("nan"))


def test_totp_window_and_malformed_codes() -> None:
    secret = base64.b32encode(b"12345678901234567890").decode("ascii")
    now = 1_234_567_890.0
    current_step = totp_step(now)
    current = hotp(secret, current_step)
    previous = hotp(secret, current_step - 1)
    next_code = hotp(secret, current_step + 1)
    assert len(current) == 6 and current.isdigit()
    assert verify_totp(secret, current, now=now)
    assert verify_totp(secret, previous, now=now, window=1)
    assert not verify_totp(secret, previous, now=now, window=0)
    assert verify_totp(secret, next_code, now=now, window=1)
    old = hotp(secret, current_step - 2)
    assert not verify_totp(secret, old, now=now, window=1)
    # Step 0 boundary: negative candidate steps are skipped.
    assert verify_totp(secret, hotp(secret, 0), now=1.0, window=2)
    for bad_code in ("", "12345", "1234567", "abcdef", "１２３４５６", 123456, None):
        assert not verify_totp(secret, bad_code, now=now)  # type: ignore[arg-type]
    for kwargs in (
        {"period": 0},
        {"period": float("inf")},
        {"digits": 5},
        {"digits": 11},
        {"window": -1},
        {"window": 11},
    ):
        with pytest.raises(SecurityError):
            verify_totp(secret, current, now=now, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(SecurityError):
        verify_totp(secret, current, now=float("nan"))
    # Default time path.
    assert verify_totp(secret, hotp(secret, totp_step(time.time())))


def test_totp_replay_guard_rejects_replay_and_tracks_bounds() -> None:
    secret = base64.b32encode(b"12345678901234567890").decode("ascii")
    now = 1_234_567_890.0
    step = totp_step(now)
    code = hotp(secret, step)
    guard = TOTPReplayGuard(period=30.0, digits=6, window=1, max_entries=3, clock=lambda: now)

    first = guard.verify("alice", secret, code)
    assert first.valid and first.reason == "ok" and first.matched_step == step
    assert guard.stats()["entries"] == 1
    replay = guard.verify("alice", secret, code)
    assert not replay.valid and replay.reason == "replayed_code" and replay.matched_step == step
    # Same code for a different account is independent.
    assert guard.verify("bob", secret, code).valid
    # Replaying the previous step's code at a later clock time is also blocked.
    previous_code = hotp(secret, step - 1)
    assert guard.verify("carol", secret, previous_code, now=now).valid
    replay_prev = guard.verify("carol", secret, previous_code, now=now + 15.0)
    assert not replay_prev.valid and replay_prev.reason == "replayed_code"
    # Next time step gets a different code and is accepted.
    next_code = hotp(secret, step + 1)
    assert guard.verify("alice", secret, next_code, now=now + 30.0).valid

    # Malformed and invalid codes do not consume entries.
    before = guard.stats()["entries"]
    malformed = guard.verify("dan", secret, "12ab")
    assert not malformed.valid and malformed.reason == "malformed_code"
    assert malformed.matched_step is None
    bad_secret = guard.verify("dan", "not base32!", code)
    assert not bad_secret.valid and bad_secret.reason == "invalid_secret"
    wrong = "000000" if code != "000000" else "111111"
    invalid = guard.verify("dan", secret, wrong)
    assert not invalid.valid and invalid.reason == "invalid_code"
    assert guard.stats()["entries"] == before

    # Bounded memory: the oldest account entry is evicted when max_entries is hit.
    small = TOTPReplayGuard(max_entries=2, clock=lambda: now)
    assert small.verify("one", secret, code).valid
    assert small.verify("two", secret, code).valid
    assert small.verify("three", secret, code).valid
    assert small.stats()["entries"] == 2
    assert small.verify("one", secret, code).valid  # evicted, so accepted again
    # Expired entries are pruned by the replay guard's TTL.
    long_guard = TOTPReplayGuard(period=30.0, window=1, clock=lambda: now)
    assert long_guard.verify("x", secret, code).valid
    late_code = hotp(secret, step + 10)
    assert long_guard.verify("x", secret, late_code, now=now + 300.0).valid
    assert long_guard.stats()["entries"] == 1
    # Reset and invalid inputs.
    assert long_guard.verify("y", secret, late_code, now=now + 300.0).valid
    long_guard.reset()
    assert long_guard.stats()["entries"] == 0
    with pytest.raises(SecurityError):
        TOTPReplayGuard(max_entries=0)
    with pytest.raises(SecurityError):
        guard.verify("alice", secret, code, now=float("nan"))
    # Long account names are hashed internally and remain bounded.
    assert guard.verify("a" * 200, secret, code).valid
    guard.reset()


# ---------------------------------------------------------------------------
# CSV neutralization and redaction
# ---------------------------------------------------------------------------


def test_csv_formula_neutralization_and_rendering() -> None:
    dangerous = ["=1+1", "+cmd|' /C calc'!A0", "-2+3", "@SUM(A1:A2)", "\t=1", "\r=1", "\n=1"]
    for value in dangerous:
        neutralized = neutralize_csv_cell(value)
        assert neutralized == "'" + value
    for value in ["normal", "'=already", "", "a=b", " =not-leading"]:
        assert neutralize_csv_cell(value) == value
    for numeric in [-5, 0, 3.14, 10**20]:
        assert neutralize_csv_cell(numeric) == numeric
    assert neutralize_csv_cell(True) is True
    assert neutralize_csv_cell(None) is None
    assert neutralize_csv_cell({"not": "a cell"}) == {"not": "a cell"}
    rows = [["name", "value"], ["=evil", -5], ["ok", "text"]]
    sanitized = sanitize_csv_rows(rows)
    assert sanitized == [["name", "value"], ["'=evil", -5], ["ok", "text"]]
    rendered = render_safe_csv(rows)
    parsed = list(csv.reader(io.StringIO(rendered)))
    assert parsed == [["name", "value"], ["'=evil", "-5"], ["ok", "text"]]
    assert "\r" not in rendered
    assert render_safe_csv([]) == ""


def test_secret_redaction_helpers() -> None:
    assert redact_secret("") == ""
    assert redact_secret(None) == "[REDACTED]"
    assert redact_secret("supersecret") == "[REDACTED]"
    assert redact_secret(b"bytes") == "[REDACTED]"
    assert redact_secret(b"") == ""
    assert redact_secret("value", replacement="***") == "***"
    assert redact_secret(12345) == "[REDACTED]"
    for key in [
        "password",
        "API-Key",
        "api_key",
        "client_secret",
        "authorization",
        "signing_key",
        "private_key",
        "totp_secret",
        "session_id",
        "cookie",
        "access_token",
        "credential",
    ]:
        assert is_sensitive_key(key), key
    for key in ["tenant_id", "item_id", "username", "count", 123, None]:
        assert not is_sensitive_key(key), key

    api_key = "cs_live_abcdefghijklmnopqrstuvwxyz012345"
    bearer = "Bearer abcdefghijklmnopqrstuvwxyz"
    jwt = (
        "eyJhbGciOiJIUzI1NiJ9."
        "eyJzdWIiOiJ1c2VyIiwidGVuYW50X2lkIjoiYWNtZSJ9."
        "abcdefghijklmnopqrstuvwxyz0123456789"
    )
    text = "\n".join(
        [
            f"key={api_key}",
            f"header Authorization: {bearer}",
            '{"password":"hunter2","tenant_id":"acme"}',
            "CAUSALSTREAM_EVIDENCE_SIGNING_KEY=demo-evidence-signing-key-123456",
            "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg\n-----END PRIVATE KEY-----",
            f"token {jwt}",
            "plain text stays",
        ]
    )
    redacted = redact_text(text)
    for secret in (
        api_key,
        "abcdefghijklmnopqrstuvwxyz",
        "hunter2",
        "demo-evidence-signing-key-123456",
        "MIIEvQIBADANBg",
        jwt,
    ):
        assert secret not in redacted
    assert "plain text stays" in redacted
    assert "[REDACTED]" in redacted
    assert redact_text("") == ""
    assert redact_text("nothing secret") == "nothing secret"
    # Already-redacted markers remain stable.
    assert redact_text("password=[REDACTED]") == "password=[REDACTED]"
    # sk- style keys are redacted too.
    assert "sk-abcdefghijk" not in redact_text("key sk-abcdefghijk")

    nested = {
        "tenant_id": "acme",
        "api_key": api_key,
        "nested": {
            "password": "hunter2",
            "items": [1, "plain", {"secret": "abc"}, f"value {api_key}"],
            "empty_secret": "",
        },
        "safe_number": -3.5,
        "false_flag": False,
        "none_value": None,
    }
    cleaned = redact_data(nested)
    assert cleaned["tenant_id"] == "acme"
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["nested"]["password"] == "[REDACTED]"
    assert cleaned["nested"]["items"][0] == 1
    assert cleaned["nested"]["items"][1] == "plain"
    assert cleaned["nested"]["items"][2] == {"secret": "[REDACTED]"}
    assert api_key not in cleaned["nested"]["items"][3]
    assert cleaned["nested"]["empty_secret"] == ""
    assert cleaned["safe_number"] == -3.5
    assert cleaned["false_flag"] is False
    assert cleaned["none_value"] is None
    assert redact_data(b"raw") == "[REDACTED]"
    assert redact_data(b"") == ""
    assert redact_data({"x": 1}, max_depth=-1) == "[REDACTED]"
    assert redact_data((1, "a", {"token": "t"})) == [1, "a", {"token": "[REDACTED]"}]
    # Deep nesting is bounded rather than recursing without limit.
    deep: dict[str, Any] = {"value": 1}
    for _ in range(12):
        deep = {"nested": deep}
    bounded = redact_data(deep)
    assert "[REDACTED]" in json.dumps(bounded)
