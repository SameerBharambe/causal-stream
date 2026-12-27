# CausalStream AWS VPC deployment (Terraform)

This stack creates:

- A new VPC with public subnets (customer ALB + NAT gateway) and private subnets
  (ECS Fargate tasks + internal Ops ALB), VPC Flow Logs to CloudWatch, and no
  public IP auto-assignment on subnets.
- A public Application Load Balancer for the customer API (port 8000 target).
- An **internal** Application Load Balancer for the Ops API (port 8001 target),
  reachable only from `ops_allowed_cidrs` (corporate network, VPN or peering).
- **HTTPS is mandatory.** `certificate_arn` is a required, validated ACM
  certificate ARN. Both ALBs serve HTTPS on 443 with
  `ELBSecurityPolicy-TLS13-1-2-2021-06`; port 80 only redirects to HTTPS. There
  is no plain-HTTP forwarding listener.
- An ECS Fargate cluster running the customer API and Ops API as separate
  services with pinned platform version `1.4.0`, read-only container root file
  systems, deployment circuit breakers and ECS Exec disabled by default.
- Least-privilege task secrets: tenant API keys and tenant bootstrap JSON are
  injected only into the customer task, never into the Ops task.
- Narrow security-group egress: ALBs reach only their own target tasks; tasks
  reach DNS, HTTPS (443) and PostgreSQL/Redis ports in `service_egress_cidrs`.
- CloudWatch log groups, least-privilege task execution roles and an optional
  customer-managed KMS key (`log_kms_key_arn`) for log encryption. Optional ALB
  access logs are enabled by setting `alb_access_logs_bucket` to an existing
  bucket with the ELB access-log bucket policy.

No secrets are stored in Terraform code or state. Both task definitions read
credentials from an existing Secrets Manager secret at runtime. This
configuration has been validated with `terraform fmt -check` and
`terraform validate`; it has **not** been applied to AWS.

## 1. Create the runtime secret

The secret must be a JSON key/value secret with these keys. Set optional values
to empty strings if unused:

```json
{
  "CAUSALSTREAM_OPS_API_KEY": "<at least 8 characters>",
  "CAUSALSTREAM_OPS_TOTP_SECRET": "",
  "CAUSALSTREAM_API_KEYS": "acme:<tenant-key-at-least-8-chars>",
  "CAUSALSTREAM_TENANTS_JSON": "",
  "CAUSALSTREAM_REDIS_URL": ""
}
```

If the secret is encrypted with a customer-managed KMS key, add
`kms:Decrypt` for that key to the ECS execution role policy.

## 2. Configure and apply

```bash
cd deploy/terraform
cp terraform.tfvars.example terraform.tfvars   # edit values; never commit this file
terraform init
terraform validate
terraform plan -out tfplan
terraform apply tfplan
```

`certificate_arn` is required. Other hardened defaults: `enable_ecs_exec = false`;
`customer_desired_count = 1`; `ops_desired_count = 1`; pinned Fargate platform
version. `service_egress_cidrs` defaults to the VPC CIDR and must include the
subnets of any PostgreSQL or Redis endpoint the tasks use.

## 3. DNS, TLS and frontends

- Request or import an ACM certificate covering both API hostnames, validate
  it, and pass its ARN as `certificate_arn`. Point the API hostnames (for
  example `api.example.com` and `ops-api.example.com`) at the ALB DNS outputs.
  Route 53 record creation and certificate validation are outside this stack.
- Build the static Studio and Ops frontends (`npm ci && npm run build` in
  `frontend/` and `frontend-ops/`) and host each `dist/` on a static host or
  CDN. Customers enter the customer API URL and tenant key in Studio; staff
  enter the internal Ops URL and staff credentials in Ops.
- Put Ops behind your SSO / passkey identity-aware proxy. The Ops API still
  requires its ops key and, when `CAUSALSTREAM_OPS_TOTP_SECRET` is set, a valid
  TOTP code.
- Terraform state can contain the secret ARN and infrastructure metadata; use
  an encrypted remote backend with locking.
- Enable ALB access logs by creating an S3 bucket with the AWS ELB access-log
  bucket policy and setting `alb_access_logs_bucket`. A WAF web ACL association
  for the public customer ALB is still an operator task and is not created here.
- ECS Exec is off by default. If break-glass shell access is needed, set
  `enable_ecs_exec = true` only with an approved change, IAM conditions and
  session logging; it is not recommended for steady-state production.

## Scope note

The application control plane (`PlatformState`) is process-local in this
deployment. A PostgreSQL control-plane store now exists in the application
(`docs/PRODUCTION_PERSISTENCE.md`), but this Terraform stack does **not** wire
it and it is single-writer: two active processes sharing the snapshot can
produce 409 revision conflicts. Run one customer task and one Ops task per
control-plane instance. Multiple customer tasks do not share catalog, keys,
rollouts, OPE reports or audit state; only the online Redis cache can be shared
through `CAUSALSTREAM_REDIS_URL`. Treat multi-task deployments and
Ops-to-Customer shared governance as an open production blocker.
