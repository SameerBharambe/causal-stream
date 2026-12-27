# CausalStream Helm chart

Deploys the customer API (`causal_stream.api:app`, port 8000) and the separate
internal Ops API (`causal_stream.internal_api:create_app --factory`, port 8001)
as two isolated Deployments/Ingresses from one image. The chart does not create
or ship secrets.

## Before you install

Create the credentials Secret in the release namespace. Use your own values:

```bash
kubectl create secret generic causalstream-secrets \
  --from-literal=CAUSALSTREAM_OPS_API_KEY='<at-least-8-chars>' \
  --from-literal=CAUSALSTREAM_API_KEYS='acme:<tenant-key-at-least-8-chars>' \
  --from-literal=CAUSALSTREAM_TENANTS_JSON='' \
  --from-literal=CAUSALSTREAM_REDIS_URL='' \
  --from-literal=CAUSALSTREAM_OPS_TOTP_SECRET=''
```

Build and push the image from the repository root:

```bash
docker build -t <registry>/causalstream:0.2.0 .
docker push <registry>/causalstream:0.2.0
```

Build the static frontends (`npm ci && npm run build` in `frontend/` and
`frontend-ops/`) and host each `dist/` on a static host or CDN. Point Studio at
the customer API URL and Ops at the internal Ops API URL.

## Install

```bash
helm upgrade --install causalstream deploy/helm/causalstream \
  --namespace causalstream --create-namespace \
  --set image.repository=<registry>/causalstream \
  --set image.tag=0.2.0 \
  --set customer.ingress.host=api.example.com \
  --set customer.ingress.tlsSecretName=causalstream-api-tls \
  --set customer.env.CAUSALSTREAM_CORS_ORIGINS=https://studio.example.com \
  --set ops.ingress.host=ops-api.example.com \
  --set ops.ingress.tlsSecretName=causalstream-ops-tls \
  --set ops.env.CAUSALSTREAM_OPS_CORS_ORIGINS=https://ops.example.com
```

`ops.ingress.annotations` restricts Ops ingress to internal/VPN ranges by
default. Put your own SSO / passkey identity-aware proxy in front of Ops as
well; the API still requires its ops key and optional TOTP code. Always set TLS
secret names for both ingresses in production.

## Hardening defaults

- Both Deployments use `/readyz` for readiness (audit-integrity aware) and
  `/healthz` for liveness.
- Pods run as non-root UID/GID 10001 with `seccompProfile: RuntimeDefault`,
  read-only root file system, all capabilities dropped, `/tmp` as an emptyDir,
  and `automountServiceAccountToken: false`.
- Resources are set at the pod level; set `nodeSelector`, `affinity` and
  `tolerations` in values for your cluster.
- A NetworkPolicy per component allows ingress only from namespaces in
  `networkPolicy.allowedIngressNamespaces` (default `ingress-nginx`) and from
  pods in the same namespace, plus DNS, outbound TCP 443 and PostgreSQL/Redis
  only for CIDRs listed in `networkPolicy.serviceEgressCidrs` (empty by
  default). Adjust the ingress namespaces to match your controller, or set
  `networkPolicy.enabled=false` only if another controller enforces equivalent
  rules. Configure `serviceEgressCidrs` with your data-store CIDRs before
  wiring a database.
- A PodDisruptionBudget (`minAvailable: 1`) is rendered only when a component's
  `replicas` is greater than 1.

## Lint and render locally

```bash
helm lint deploy/helm/causalstream
helm template causalstream deploy/helm/causalstream --namespace causalstream
```

## Scope note

The in-memory `PlatformState` is a single-replica control plane unless a
durable shared state backend is wired. The chart keeps one replica of each
component. A PostgreSQL control-plane store exists in the application
(`docs/PRODUCTION_PERSISTENCE.md`), but this chart does not wire it and its
single-snapshot store is single-writer, so two active processes sharing it can
produce 409 revision conflicts. Customer replicas only share feature state
through `CAUSALSTREAM_REDIS_URL`; catalog, keys, OPE reports, rollout state and
audit remain process-local in this version. Do not scale replicas or claim
multi-process Ops-to-Customer governance until a conflict-safe shared state
backend is implemented and tested.
