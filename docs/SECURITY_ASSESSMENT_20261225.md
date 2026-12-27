# Supply-Chain, Secret and Deployment Security Assessment — 2026-12-25

Scope: local repository `CausalStream` at baseline commit `d32709d` plus this uplift working
tree, branch `v1.0-rc1-source`. This is a **self-assessment with real scanner
and validation evidence**. It is not an independent security review, penetration test,
certification or production approval. No cloud resources were created or changed, no image was
built or pushed, and no external environment was touched. No source, test, `pyproject.toml` or
`uv.lock` file was modified by this workstream.

Companion documents: [`THREAT_MODEL.md`](THREAT_MODEL.md) (new threat model), historical
[`SECURITY_ASSESSMENT.md`](SECURITY_ASSESSMENT.md) and
[`SECURITY_TENANT_ISOLATION_REPORT.md`](SECURITY_TENANT_ISOLATION_REPORT.md). Raw evidence is
indexed in [`docs/acceptance/production-uplift-20261225/security/README.md`](acceptance/production-uplift-20261225/security/README.md).

## 1. Tools and provenance

All tools were downloaded during this assessment to `/tmp/causalstream-sec/bin` from official
release pages, SHA-256-verified against the published checksum files, and executed locally.
Scanner binaries are not added to the repository. Versions, hashes and the vulnerability DB
timestamp are captured in
[`tooling-versions.txt`](acceptance/production-uplift-20261225/security/tooling-versions.txt).

| Tool | Version | Verification | Use |
| :--- | :--- | :--- | :--- |
| Trivy | 0.77.0 | checksum file match | Lockfile vulnerabilities, secrets, misconfiguration, CycloneDX/SPDX SBOM |
| Trivy vulnerability DB | UpdatedAt 2026-12-25 01:16:22 UTC | downloaded during first scan at 02:55 UTC | Vulnerability matching |
| gitleaks | 8.30.1 | checksum file match | Git-history and working-tree secret scan |
| pip-audit | 2.10.1 (in `/tmp/causalstream-sec/venv`) | PyPI install, isolated venv | Python lock/extra/venv audits |
| npm audit | npm 11.19.1 / Node v24.22.1 | bundled npm | Runtime and dev npm dependency audits |
| Helm | v3.22.2+g408a021 | `.sha256sum` match | Lint and render chart (no cluster) |
| Terraform | 1.17.3 | `SHA256SUMS` match | `fmt -check` and `validate` (provider cache only, no plan/apply) |
| actionlint | 1.7.12 | checksum file match | `.github/workflows/ci.yml` validation |

SHA-256 hashes of the downloaded binaries are in `tooling-versions.txt`. Note: the repository
also contains an untracked, git-ignored inspection copy of a reference repository with its own
lockfile (`research/_inspect/karpathy_autoresearch/uv.lock`, see `.gitignore` line 28). The first
raw Trivy scan included it (115 findings); the application-scoped scan adds `research/_inspect`
to `deploy/security/trivy.yaml` skip directories. Both raw outputs are retained and labelled.

## 2. Results summary

| Check | Scope | Result | Evidence |
| :--- | :--- | :--- | :--- |
| Trivy vulnerability scan (app-scoped) | tracked manifests: `uv.lock`, `frontend*/package-lock.json` | **46 lock entries** in `uv.lock` (3 HIGH, 16 MEDIUM, 27 LOW); npm lockfiles 0. Default production dependency set has 0 advisories. | `trivy-vuln-fs-app.json` |
| Trivy vulnerability scan (raw, incl. ignored reference copy) | repository tree | 161 entries including 115 from the untracked reference lockfile; 7 CRITICAL all in that reference copy. | `trivy-vuln-fs.json` |
| pip-audit — default production deps | 15 packages resolved for Python 3.12 | **0 vulnerabilities** | `pip-audit-prod.json` |
| pip-audit — production + optional `scale`/`full` extras | 102 packages | **1 vulnerable package**: `lightgbm 4.7.0`, CVE-2026-92786, no fixed version | `pip-audit-prod-extras.json` |
| pip-audit — all extras + dev | 117 packages | same single advisory (`lightgbm`) | `pip-audit-all.json` |
| pip-audit — local `.venv` | 68 installed packages (ad-hoc research tools included) | 3 vulnerable packages: `lightgbm 4.7.0`, `pillow 13.0.0`, `setuptools 78.1.0` | `pip-audit-venv.json` |
| npm audit — production (`--omit=dev`) | Studio and Ops | **0 vulnerabilities** each | `npm-audit-studio.json`, `npm-audit-ops.json` |
| npm audit — dev included | Studio and Ops | **2 advisories** each: `vite` (critical, direct) and `esbuild` (moderate, transitive) | `npm-audit-*-full.json` |
| Trivy secret scan | repository (app-scoped) | **0 secrets** | `trivy-secret-misconfig-app.json` |
| gitleaks — raw, full git history | 69 commits scanned (repo has 72 commits) | 67 `generic-api-key` findings, all triaged as non-secret test/demo/protocol values; 0 findings of any other rule | `gitleaks-report.json`, `gitleaks.log` |
| gitleaks — targeted config | git history + working tree | **0 findings** with `deploy/security/gitleaks.toml` | `gitleaks-report-with-config.json`, `gitleaks-dir-with-config.json` |
| Trivy misconfiguration | Dockerfile, Helm chart, Terraform, workflows | Dockerfile 1 LOW; Helm 2 LOW; Terraform 17 (6 CRITICAL, 4 HIGH, 1 MEDIUM, 6 LOW); workflows 0 | `trivy-secret-misconfig-app.json`, `trivy-config-github.json` |
| SBOM | repository lockfiles | CycloneDX 1.7 (342 components) and SPDX JSON (343 packages) generated | `sbom-causalstream.cdx.json`, `sbom-causalstream.spdx.json` |
| Helm validation | chart | `helm lint` exit 0 (0 failed; info: icon recommended); `helm template` default and TLS variants exit 0 (314 lines default) | `helm-lint.log`, `helm-template-default.yaml`, `helm-template-tls.yaml` |
| Terraform validation | `deploy/terraform` | `fmt -check -diff` exit 0; `validate` exit 0 (on a temporary copy with cached `hashicorp/aws` 5.100.0 provider) | `terraform-fmt.log`, `terraform-validate.log` |
| Workflow validation | `.github/workflows/ci.yml` | actionlint exit 0 | `actionlint.log` |
| Docker image build/scan | — | **Not run**: no Docker engine in this environment | — |

## 3. Dependency advisories in detail

### 3.1 Default production dependencies — clean

`uv export --frozen --no-hashes --no-dev --no-emit-project` resolves 15 packages for Python 3.12
(numpy, pydantic, fastapi, uvicorn and their direct transitive dependencies). pip-audit reports
zero vulnerabilities. The Docker image installs this default set (`uv sync --frozen --no-dev`).
Both npm lockfiles have zero production advisories; the deployed frontends are static build
outputs and do not run a Node server.

### 3.2 Python lockfile entries (Trivy) — 46 entries, all outside the default runtime set

Trivy reports 46 lock entries in `uv.lock`: 3 HIGH, 16 MEDIUM, 27 LOW. Its lockfile scanner does
not apply environment markers, so it reports every platform/Python-version resolution in the
lock. Breakdown:

| Package | Version | Trivy severity / advisories | Fixed version(s) | Where it comes from | Assessment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `filelock` | 4.1.0 | 44 entries (1 HIGH CVE-2026-112940, 16 MEDIUM, 27 LOW) | 4.2.1 / 4.2.12 / 4.3.0 depending on CVE | Optional `full` extra: `chronos-forecasting` → `torch`/`huggingface-hub`/`accelerate`/`transformers`; lock marker `python_full_version < '3.11'` | **Not reachable on Python 3.12** (resolves to `filelock 4.6.1`, not flagged). Applies to Python 3.10 installs of extras. |
| `transformers` | 5.20.2 | 1 HIGH CVE-2026-145808 (model-pin bypass) | 5.25.0+ (3.12 lock has 5.27.1) | Optional `full` extra via `chronos-forecasting`; marker `python_full_version < '3.11'` | **Not reachable on Python 3.12** (5.27.1). Applies to Python 3.10 installs of `[full]`. |
| `lightgbm` | 4.7.0 | 1 HIGH CVE-2026-92786 (out-of-bounds write via crafted model file) | **No fix listed** by Trivy/pip-audit | Optional `full` extra: `econml 0.17.1` → `lightgbm 4.7.0`; also in `research/requirements-optional.txt` | **Open** for installs of `[full]`/research extras; not in the default image. Avoid loading untrusted LightGBM model files; re-check for a fixed release. |

Because the project declares `requires-python >= 3.10`, the Python 3.10 markers are real for
supported installs that use the `full` or `scale` extras. Recommended: constrain
`filelock>=4.3.0`/`transformers>=5.25.0` for Python 3.10 or raise the minimum to Python 3.11,
and decide whether `lightgbm` should be constrained/removed from the `full` extra until a fixed
release exists. These package changes were **not** made by this workstream (dependency files
were owned by other workstreams).

### 3.3 Local `.venv` audit (informational)

`.venv` contains ad-hoc research/test packages not installed from the lock (for example
`faiss-cpu`, `obp`, `torch`, `lightgbm`, newer `pillow`). pip-audit against the installed
`site-packages` reports:

| Package | Version | Advisory | Fix |
| :--- | :--- | :--- | :--- |
| `lightgbm` | 4.7.0 | CVE-2026-92786 | none listed |
| `pillow` | 13.0.0 | CVE-2026-137940 | none listed |
| `setuptools` | 78.1.0 | PYSEC-2025-49, PYSEC-2026-3447, GHSA-xmj3-9gf7-h52w | 78.1.1 / 83.0.0 / 84.1.0 |

This is developer-environment hygiene, not the shipped image. Upgrade `setuptools`/`pillow` in
the local venv when convenient.

### 3.4 npm dev-tool advisories (Studio and Ops)

`npm audit --omit=dev` is clean; full audit (including devDependencies) reports in **both**
frontends:

| Package | Locked version | Severity | Advisories (npm audit) | Fix |
| :--- | :--- | :--- | :--- | :--- |
| `vite` (direct devDependency) | 5.4.21 | Critical (aggregate) | GHSA-p4f5-76q4-ffq7 (network-exposed dev server remote code execution, critical), GHSA-4w7w-66w2-5vf9 (optimized-deps `.map` path traversal), GHSA-587h-7wmj-h5pm, GHSA-9jrq-w75r-8gcw, GHSA-rq7h-c2jc-7f22, GHSA-r825-w8mm-5pxw, GHSA-v6wh-96g9-6wx3, GHSA-698v-4r3x-3vcv, GHSA-fx2h-pf6j-xcff | `vite` 8.4.6 (semver-major) |
| `esbuild` (transitive via Vite) | 0.21.5 | Moderate | GHSA-67mh-4wv8-2f99 (any website can send requests to the dev server and read responses) | pulled in by `vite` 8.4.6 |

Impact boundary: these affect the **Vite development server** and editor launch helpers, not
the static production bundles served by a CDN/static host. However, both `package.json` scripts
run `vite --host 0.0.0.0 --port 5173`, so an attacker on a shared network can reach the dev
server. Recommended: plan and verify an upgrade of Vite to 8.4.6 (major) in both frontends
(typecheck, build, browser e2e, axe), and bind dev servers to `127.0.0.1` by default. This
workstream did not upgrade packages.

## 4. Secret scanning

Raw gitleaks over git history (`gitleaks git .`, 69 commits scanned) reported 67 findings, all
rule `generic-api-key`. Triaged by location and value type:

| Location class | Count | What the values are |
| :--- | ---: | :--- |
| `tests/*.py` and `tests/conftest.py` | 40 | Dummy test API keys/signing secrets (`cs_test_*`, `cs_durable_*`, `ops_test_secret_key_*`, `0123456789abcdef…`, etc.) |
| `research/manifests/final_test_ledger.json` | 12 | Public 64-hex final-test protocol lock keys |
| `research/experiments/*/final.json` | 11 | Public 64-hex protocol lock keys embedded in immutable final artifacts |
| `docs/acceptance/.../canonical_v2_final.log`, `docs/acceptance/downloads/ops-audit-export-2026-12-24.json` | 2 | Protocol lock key in a log; non-secret audit `key_id`/`key_hash_prefix` values |
| `docs/FINAL_COMPLETION_REPORT_20261225.md`, `README.md` | 2 | Documentation placeholders (`replace-with-ops-key-8plus-chars`) and a token variable name (`TWENTYFIRST_TOKEN`) |

No live credential pattern was found: zero `cs_live_` keys, zero cloud access keys, zero
private-key blocks, zero provider tokens, zero findings under any other gitleaks rule. Trivy
secret scanning reported zero secrets. The completed, narrowly scoped allowlist is
[`deploy/security/gitleaks.toml`](../deploy/security/gitleaks.toml). It keeps the default rules
and excludes only: non-`cs_live` test/demo prefix literals, known placeholder strings, the
non-secret `key_<12 hex>` identifier, and public protocol-lock artifacts under
`research/manifests/final_test_ledger.json`, `research/experiments/*/final.json`,
`research/cache/logs/*.log` and `docs/acceptance/`. With that config, `gitleaks git` and
`gitleaks dir` both report **0 findings**. The raw 67-finding report is retained beside it.
Recommendation: run gitleaks with this config in CI and re-review the allowlist whenever new
evidence path patterns are added; never allowlist `cs_live_` or `ops_live` prefixes.

## 5. Findings register

Severity reflects exploitability and deployment impact in this repository at assessment
time. Items marked **OPEN** still need an owner decision or fix; **FIXED** items were
remediated after the assessment and are detailed with re-verification evidence in §9
The finding text below describes the pre-fix state. **EVIDENCE/CONFIG** items are additive
controls delivered here; **INFO** items are accepted as documented or false positive.

| ID | Severity | Status | Finding | Evidence / location | Recommended fix |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SEC-NEW-01** | Critical (deployment default) | **FIXED (§9)** | Terraform adds plain HTTP forward listeners when `certificate_arn` is empty. The variable defaults to `""` and `terraform.tfvars.example` says "Leave empty to evaluate over HTTP only", so following the example exposes API keys/bearer tokens and tenant data over cleartext on both ALBs. When a certificate is set, HTTP redirects to HTTPS and TLS 1.3-1.2 policy is used. | `deploy/terraform/main.tf:251-260`, `:290-299`; `deploy/terraform/variables.tf:50-54`; `terraform.tfvars.example`; Trivy AWS-0054 ×2 | Make `certificate_arn` required (no default) or add an explicit `allow_insecure_http` flag defaulting to `false` with validation; update example/README; add ingress rule/redirect tests. |
| **SEC-NEW-02** | High | **FIXED (§9)** | ECS Exec is enabled (`enable_execute_command = true`) on both customer and Ops services. Interactive shell access into production tasks bypasses API/audit controls and exposes injected environment secrets and task network access. | `deploy/terraform/main.tf:481`, `:512` | Default to `false`; if break-glass is needed, gate with an explicit variable, IAM condition, session logging and audit. |
| **SEC-NEW-03** | High | **FIXED (§9)** | Ops task definition injects `CAUSALSTREAM_API_KEYS` (tenant keys) into the Ops container although Ops only needs its staff key/TOTP. Combined with the separate-process architecture this widens an Ops compromise and violates least privilege. | `deploy/terraform/main.tf:457` (compare customer block `:414-418`) | Remove `CAUSALSTREAM_API_KEYS` from the Ops task environment; verify Ops behavior against the shared control-plane design. |
| **SEC-NEW-04** | High | **OPEN** | Helm/Terraform run Customer API and Ops API as separate processes without a shared control-plane state backend. Process-local `PlatformState` means Ops kill switch/tenant/rollback actions do not reach Customer state across pods/tasks; Ops also bootstraps its own state from env. This is a functional and security-governance blocker for the deployment artifacts. | `deploy/helm/causalstream/templates/deployments.yaml` (two Deployments, no `CAUSALSTREAM_STATE_DB_PATH` env), `deploy/terraform/main.tf` (two task definitions/services), `src/causal_stream/internal_api.py` (builds own `PlatformState` when none passed), historical `docs/OPERATIONS_RUNBOOK.md:16` | Wire the optional PostgreSQL control-plane store (new in this pass) into both deployment artifacts with a secret-managed DSN and non-superuser role, add readiness/DB migration handling, and re-test; until then keep one combined process and do not claim a working multi-process deployment. |
| **SEC-NEW-05** | High (scope: optional extras) | **OPEN** | `lightgbm 4.7.0` has CVE-2026-92786 (out-of-bounds write via crafted model file) with no fixed version listed. Present in optional `full` extra (via `econml`) and research requirements; absent from default production image. | `pip-audit-prod-extras.json`, `pip-audit-all.json`, `pip-audit-venv.json`; Trivy `uv.lock` | Do not install `[full]` in production/serving images; avoid untrusted LightGBM models; monitor for a fix and constrain/remove when available. |
| **SEC-NEW-06** | Medium (dev only) / Critical advisory | **OPEN** | Both frontends lock `vite 5.4.21` (critical: dev-server RCE/path traversal; fix requires major upgrade to 8.4.6) and `esbuild 0.21.5` (moderate). Production bundles are static, but dev scripts bind `0.0.0.0`. | `npm-audit-studio-full.json`, `npm-audit-ops-full.json`, `frontend/package.json`, `frontend-ops/package.json` | Upgrade Vite toolchain in both frontends, fix `vite --host` default, re-run typecheck/build/e2e/axe; run `npm audit --omit=dev` in CI. |
| **SEC-NEW-07** | Medium | **FIXED (§9)** | Python 3.10 lock resolutions for optional `full` extra carry advisories (`filelock 4.1.0` 44 entries, `transformers 5.20.2` CVE-2026-145808). Python 3.12 resolves to non-flagged `filelock 4.6.1`/`transformers 5.27.1`; default runtime set is clean. | Trivy `uv.lock`; `uv.lock` resolution markers; `pyproject.toml` `requires-python >=3.10` | Raise minimum Python to 3.11 or constrain fixed versions for 3.10; document runtime support. |
| **SEC-NEW-08** | High (hardening) | **FIXED (§9)** | Both ALBs omit `drop_invalid_header_fields = true` (Trivy AWS-0052). | `deploy/terraform/main.tf` `aws_lb.customer`, `aws_lb.ops`; Trivy JSON | Add `drop_invalid_header_fields = true` to both ALBs. |
| **SEC-NEW-09** | Medium | **OPEN** | Terraform network/logging hardening gaps: no VPC Flow Logs (AWS-0178), CloudWatch log groups not KMS-encrypted (AWS-0017 ×2), public subnets `map_public_ip_on_launch = true` (AWS-0164), unrestricted security-group egress `0.0.0.0/0` on all four groups (AWS-0104 ×4; ALB egress can be narrowed to the VPC/targets, task egress to required 443/53 or VPC endpoints), missing SG rule descriptions (AWS-0124 ×4), no ALB access logs or WAF association, single NAT gateway in one AZ. | `deploy/terraform/main.tf:37`, `:95-190`, `:382-392`; Trivy JSON | Enable flow logs, KMS CMK for logs, ALB access logs (S3 encrypted), WAF for customer ALB, set public IP mapping false, add rule descriptions, scope egress, add second NAT for AZ resilience. |
| **SEC-NEW-10** | Medium | **OPEN** | ECS task definitions use `platform_version = "LATEST"`, omit `readonlyRootFilesystem`/explicit non-root user and rely on the image user; images are referenced by mutable tag in examples. | `deploy/terraform/main.tf:395-470`, `:479`, `:510`; `deploy/terraform/terraform.tfvars.example` | Pin Fargate platform version, set `readonlyRootFilesystem = true` and `user`/`linuxParameters` as appropriate, deploy by image digest. |
| **SEC-NEW-11** | Medium | **FIXED (§9; chart defaults, runtime unverified)** | Helm chart hardening gaps: no `metadata.namespace` in rendered resources (KSV-0110 ×2), readiness probe uses `/healthz` instead of `/readyz` so audit-integrity failures do not remove pods from service, no `automountServiceAccountToken: false`, NetworkPolicy or PodDisruptionBudget; Ingress TLS only when `tlsSecretName` is set (default empty); replicas fixed at 1; no env/PVC hooks for state DB/audit log; no `strategy`/anti-affinity; chart does not create the Secret (documented). | `deploy/helm/causalstream/templates/deployments.yaml:11,88-103`; `templates/ingresses.yaml:19-24`; `values.yaml:28,40,43,56`; rendered `helm-template-default.yaml` | Switch readiness to `/readyz`; add namespace metadata, automount token false, NetworkPolicy, PDB, explicit TLS requirement for Ops/customer in production values, and a documented strategy for stateful/shared backend sessions. Render/lint in CI (already present) plus policy checks. |
| **SEC-NEW-12** | Low | **OPEN** | Dockerfile has no `HEALTHCHECK` (Trivy DS-0026). Dockerfile otherwise runs as non-root `causalstream`, uses a digest-pinned base and installs locked runtime dependencies only. | `Dockerfile`; Trivy JSON | Optional: add `HEALTHCHECK` (or document that orchestrator probes replace it). |
| **SEC-NEW-13** | Low | **OPEN** | Default FastAPI `/docs`, `/redoc`, `/openapi.json` routes are enabled on both APIs; docs expose the API schema without authentication. `/healthz` and `/readyz` are also unauthenticated by design. | `src/causal_stream/api.py:770`, `src/causal_stream/internal_api.py:213` | Disable docs routes in hardened deployments or restrict them at ingress; keep health endpoints minimal and unauthenticated. |
| **SEC-NEW-14** | Info | **OPEN** | Key lifecycle helpers (expiry, rotation, grace) in `security.py` are unit-tested but not wired into request authentication or `/v1/keys` routes; keys created via API have no expiry. | `src/causal_stream/security.py:969-1246`; no references outside `security.py`; `api.py:1398-1436` | Wire lifecycle evaluation into auth and add rotation/expiry routes with audit before claiming key lifecycle management. |
| **SEC-NEW-15** | Info | **OPEN** | Scanners/SBOM generation are not yet part of CI. Existing CI has Bandit, Ruff, mypy, tests, C++ sanitizers, frontend builds, deploy validation and Docker smoke; Dependabot is configured. | `.github/workflows/ci.yml`; `deploy/security/` | Add a pinned-version CI job for `trivy fs`, `pip-audit`, gitleaks config and SBOM upload; define severity thresholds and an exception process. |
| **SEC-NEW-16** | Info | **Triaged false positive** | 67 raw gitleaks `generic-api-key` findings | `gitleaks-report.json` | Use `deploy/security/gitleaks.toml` (0 findings); keep raw report for audit trail. |
| **SEC-NEW-17** | Info | **Not applicable to tracked product** | Untracked, git-ignored reference copy `research/_inspect/karpathy_autoresearch/uv.lock` has 115 Trivy lock entries (7 critical). It is excluded from git (`.gitignore:28`) and from the app-scoped scan. | `trivy-vuln-fs.json` vs `trivy-vuln-fs-app.json` | Keep it untracked/out of packaging and CI; delete or relocate if not needed for research. |

No finding was fixed in Helm, Terraform, Docker or dependency files by this workstream because
those files were outside its ownership. The only new repository files from this workstream are
the threat model, this assessment, the evidence directory, and the scanner configs
`deploy/security/trivy.yaml` and `deploy/security/gitleaks.toml`.

## 6. Deployment validation detail

### 6.1 Helm chart (`helm v3.22.2`)

- `helm lint deploy/helm/causalstream` → exit 0, `1 chart(s) linted, 0 chart(s) failed`
  (info: icon recommended).
- `helm template causalstream deploy/helm/causalstream --namespace causalstream` → exit 0,
  314 rendered lines; TLS variant with `customer.ingress.tlsSecretName` and
  `ops.ingress.tlsSecretName` set also renders exit 0.
- Positives observed in rendered manifests: two separate Deployments/Services/Ingresses;
  pod-level `runAsNonRoot`, UID/GID 10001, `seccompProfile: RuntimeDefault`; container
  `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`, all capabilities dropped,
  `/tmp` emptyDir; liveness/readiness probes; CPU/memory requests and limits; secrets from
  existing Secret via `secretKeyRef` (no secrets rendered); Ops Ingress has internal source-range
  annotation; chart creates no Secret.
- Gaps: see **SEC-NEW-04** (no shared state backend env/volume), **SEC-NEW-11** (readiness path,
  namespace, token automount, NetworkPolicy/PDB, optional TLS defaults, single replica).

### 6.2 Terraform (`terraform v1.17.3`, cached `hashicorp/aws` 5.100.0)

- `terraform fmt -check -diff deploy/terraform` → exit 0.
- `terraform validate` → exit 0, "Success! The configuration is valid." Run on a temporary copy
  so the repository `.terraform` directory was not modified. No `plan`/`apply` was run; no AWS
  credentials exist in this environment.
- Positives: VPC with public ALBs / private tasks, Ops ALB internal, ECS Fargate with deployment
  circuit breaker, private subnets for tasks, no public IPs on tasks, Secrets Manager ARN
  references (no secrets in Terraform), TLS 1.3-1.2 policy and HTTP→HTTPS redirect support when
  `certificate_arn` is supplied, task execution role scoped to the app secret.
- Gaps: see **SEC-NEW-01**, **SEC-NEW-02**, **SEC-NEW-03**, **SEC-NEW-04**, **SEC-NEW-08**,
  **SEC-NEW-09**, **SEC-NEW-10**. Trivy's `AWS-0053` (public ALB) is expected for the customer
  ALB by design; the Ops ALB is `internal = true`. Trivy `AWS-0104` labels all egress rules
  critical; in practice ALB egress should be narrowed to targets/VPC and task egress narrowed to
  required destinations (ECR, CloudWatch Logs, Secrets Manager, DNS, any external cache).

### 6.3 CI workflow

- `actionlint -no-color .github/workflows/ci.yml` → exit 0, no findings.
- Trivy config scan of `.github` → 0 misconfigurations.
- Manual notes: actions are pinned by commit SHA; `permissions: contents: read` at workflow
  level; `persist-credentials: false` on checkout. No SAST/secret/dependency scanning job yet
  (**SEC-NEW-15**). Deployment jobs do not deploy anywhere (build/validate only).

### 6.4 Container image

Docker is not installed in this environment, so `docker build` and container scanning were not
run. Static review: digest-pinned `python:3.12-slim` base, multi-stage native C++ build, `uv`
pinned version, `uv sync --frozen --no-dev` from `uv.lock`, non-root `causalstream` user,
read-only-friendly runtime, both APIs importable (historical CI smoke). Residual: no
image-level CVE scan, SBOM attestation, image signing or registry policy in this pass.

## 7. Prioritized remediation

| Priority | Action | Owner / files |
| :---: | :--- | :--- |
| P0 | Require TLS on both ALBs; remove HTTP-forward default (**SEC-NEW-01**). | Deploy owner: `deploy/terraform/variables.tf`, `main.tf`, `terraform.tfvars.example` |
| P0 | Disable ECS Exec by default (**SEC-NEW-02**); remove tenant API keys from Ops task (**SEC-NEW-03**). | Deploy owner: `deploy/terraform/main.tf` |
| P0 | Wire shared PostgreSQL control-plane (or single combined process) into Helm and Terraform; prove Ops→Customer consistency and recovery (**SEC-NEW-04**). | Platform + deploy owners |
| P1 | Add `drop_invalid_header_fields`, ALB access logs/WAF, flow logs, KMS log encryption, egress tightening, second NAT, task hardening (**SEC-NEW-08/09/10**). | Deploy owner |
| P1 | Fix readiness probe `/readyz`, namespace metadata, automountServiceAccountToken, NetworkPolicy/PDB (**SEC-NEW-11**). | Helm owner |
| P1 | Upgrade Vite/esbuild dev toolchain and bind dev servers to localhost (**SEC-NEW-06**). | Frontend owner |
| P1 | Address Python 3.10 lock advisories and the unfixed optional `lightgbm` advisory (**SEC-NEW-05/07**). | Dependency owner |
| P1 | Wire key expiry/rotation into auth and routes (**SEC-NEW-14**); move Ops to per-user SSO, KMS signing, WORM/SIEM export (threat model §7). | Security/platform owners |
| P2 | Add pinned Trivy/gitleaks/pip-audit/SBOM job to CI and document thresholds (**SEC-NEW-15**); disable/restrict default `/docs` in hardened deployments (**SEC-NEW-13**); add Docker `HEALTHCHECK` (**SEC-NEW-12**). | CI/security owners |
| P2 | Complete independent penetration test, production load/SLO test, backup/restore exercise and second-party threat-model review. | Independent parties (not yet performed) |

## 8. Limitations and statement

- This assessment ran on 2026-12-25 against the local working tree; vulnerability data is a
  snapshot (Trivy DB updated 2026-12-25 01:16 UTC; pip-audit/npm audit queried their advisory
  services at scan time). New advisories can appear at any time.
- No independent penetration test, red-team, external IdP/KMS/SIEM/PostgreSQL/Redis or cloud
  environment test was performed. No Docker build or container image scan was possible.
- Helm and Terraform checks were static lint/render/validate only; no Kubernetes apply, no
  Terraform plan/apply, no live AWS deployment, no runtime behavior of the rendered manifests.
- Findings that touch deployment defaults and dependency resolution remain open and must be
  fixed (or formally accepted with mitigating controls) before production approval.
  Release readiness remains **not production approved**.

## 9. Post-assessment remediation addendum (2026-12-25, integration owner)

After this assessment was written, the integration owner fixed the actionable deployment and
dependency findings. The tables above remain the original assessment snapshot; this addendum
records the current status. Raw re-scan evidence is under
[`docs/acceptance/production-uplift-20261225/security-post-fix/`](acceptance/production-uplift-20261225/security-post-fix/)
and deployment validation under
[`docs/acceptance/production-uplift-20261225/deployment/`](acceptance/production-uplift-20261225/deployment/).

| ID | Current status | Change made and verified evidence |
| :--- | :--- | :--- |
| SEC-NEW-01 | **FIXED** | `certificate_arn` is now a required, regex-validated ACM ARN in `deploy/terraform/variables.tf`; plain HTTP forward listeners were removed from `main.tf`; port 80 only redirects to HTTPS on both ALBs; outputs always use `https://`; example updated. `terraform fmt -check` and `terraform validate` exit 0. Trivy `AWS-0054` findings are gone. |
| SEC-NEW-02 | **FIXED** | New `enable_ecs_exec` variable defaults to `false`; both ECS services use it. |
| SEC-NEW-03 | **FIXED** | `CAUSALSTREAM_API_KEYS` removed from the Ops task definition; tenant keys and tenant bootstrap JSON go only to the customer task. |
| SEC-NEW-04 | **OPEN (production blocker)** | A PostgreSQL control-plane store with forced RLS now exists and is tested on real PostgreSQL 16.2 (`docs/PRODUCTION_PERSISTENCE.md`), but the single-snapshot store is single-writer (two active processes can get 409 conflicts). It is intentionally not wired into Helm or Terraform, both of which keep one replica and document that Ops-to-Customer shared governance is not available across processes. |
| SEC-NEW-05 | **OPEN (accepted, optional extras only)** | `lightgbm 4.7.0` CVE-2026-92786 has no fixed version. It is absent from default production dependencies (pip-audit: 15 packages, 0 vulnerabilities) and from the default container install. Do not install `[full]` in production or load untrusted LightGBM models. |
| SEC-NEW-06 | **OPEN (dev tooling)** | Vite 5.4.21 / esbuild 0.21.5 advisories remain; upgrading Vite is a major change and was not done. Production artifacts are static files; `npm audit --omit=dev` is clean in both apps. Restrict dev servers to trusted networks. |
| SEC-NEW-07 | **FIXED** | `requires-python` raised to `>=3.11` (Python 3.10 is end-of-life); the `full` extra now floors `filelock>=4.6.1` and `transformers>=5.27.1`. `uv lock` regenerated (130 packages, `uv lock --check` passes). Post-fix `pip-audit` over all extras reports only the unfixed `lightgbm` advisory; Trivy lockfile scan dropped from 46 entries to **1 HIGH** (`lightgbm` only). |
| SEC-NEW-08 | **FIXED** | `drop_invalid_header_fields = true` on both ALBs; Trivy `AWS-0052` is gone. |
| SEC-NEW-09 | **PARTIAL** | Added VPC Flow Logs, optional KMS key for log groups, optional ALB access logs, `map_public_ip_on_launch = false`, descriptions on all rules, narrowed ALB egress to its own targets, and narrowed task egress to DNS, TCP 443, and PostgreSQL/Redis ports in `service_egress_cidrs`. Remaining: TCP 443 egress is still `0.0.0.0/0` (port-restricted via NAT; Trivy `AWS-0104` still flags it twice), no WAF association, single NAT gateway, and the public customer ALB is expected (`AWS-0053`). |
| SEC-NEW-10 | **PARTIAL** | Pinned `fargate_platform_version = "1.4.0"` and set `readonlyRootFilesystem = true` on both containers. Container user remains the image's non-root user; examples still use tags rather than digests. Not deployed, so runtime behavior of the read-only root is unverified. |
| SEC-NEW-11 | **FIXED (in chart defaults; runtime unverified)** | Readiness probe is `/readyz`; resources carry explicit `metadata.namespace`; `automountServiceAccountToken: false`; added per-component NetworkPolicy (ingress namespaces, DNS, 443, optional data-store CIDRs) and a PodDisruptionBudget rendered when replicas > 1; README requires TLS secret names. Chart still defaults to one replica because state is process-local. Helm lint and template (default, TLS, replicas=2) exit 0; Trivy Helm config scan is clean. |
| SEC-NEW-12 | **OPEN (low)** | Dockerfile `HEALTHCHECK` not added; probes are configured in Helm/Terraform instead. |
| SEC-NEW-13 | **OPEN (low)** | FastAPI `/docs`, `/redoc`, `/openapi.json` remain enabled by default; restrict at ingress or disable in hardened deployments. |
| SEC-NEW-14 | **OPEN (info)** | Key expiry/rotation helpers remain unit-tested but not wired into request authentication. |
| SEC-NEW-15 | **OPEN (info)** | Pinned scanner configuration and evidence now exist in `deploy/security/` and the acceptance folder, but scanners are not yet a CI job. |
| SEC-NEW-16 | **TRIAGED** | Raw gitleaks findings remain documented; targeted config returns 0. |
| SEC-NEW-17 | **NOT PRODUCT** | Untracked, git-ignored reference copy remains outside packaging and app-scoped scans. |

Post-fix configuration scan summary (Trivy 0.77.0): Terraform has 2 CRITICAL (`AWS-0104`
port-restricted 443 egress) and 1 HIGH (`AWS-0053` public customer ALB, expected); Helm has
0 findings; Dockerfile has 1 LOW (`DS-0026`, SEC-NEW-12). No Docker image build or image scan
was possible because Docker is not installed. No independent penetration test was performed.
Production approval remains **not granted**.
