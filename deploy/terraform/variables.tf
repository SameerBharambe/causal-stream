variable "aws_region" {
  description = "AWS region for the VPC and ECS services."
  type        = string
  default     = "us-east-1"
}

variable "project" {
  description = "Project prefix for resource names."
  type        = string
  default     = "causalstream"
}

variable "environment" {
  description = "Deployment environment name."
  type        = string
  default     = "prod"
}

variable "vpc_cidr" {
  description = "CIDR block for the new VPC."
  type        = string
  default     = "10.40.0.0/16"
}

variable "az_count" {
  description = "Number of availability zones to spread subnets across (2 or 3)."
  type        = number
  default     = 2
  validation {
    condition     = var.az_count >= 2 && var.az_count <= 3
    error_message = "az_count must be 2 or 3."
  }
}

variable "customer_image" {
  description = "Container image URI for the customer API (uvicorn causal_stream.api:app, port 8000)."
  type        = string
}

variable "ops_image" {
  description = "Container image URI for the internal Ops API (uvicorn causal_stream.internal_api:create_app --factory, port 8001)."
  type        = string
}

variable "secrets_manager_secret_arn" {
  description = "ARN of a Secrets Manager secret (JSON key/value) containing CAUSALSTREAM_API_KEYS, CAUSALSTREAM_TENANTS_JSON, CAUSALSTREAM_REDIS_URL, CAUSALSTREAM_OPS_API_KEY and CAUSALSTREAM_OPS_TOTP_SECRET. Customer keys are injected only into the customer task; the Ops task receives only staff credentials and Redis."
  type        = string
}

variable "certificate_arn" {
  description = "Required ACM certificate ARN covering both API hostnames. Both ALBs serve HTTPS on 443 (TLS 1.2+ policy) and redirect HTTP on 80 to HTTPS. Plain HTTP forwarding is not supported."
  type        = string
  # Required: no insecure HTTP-only default. Validation fails closed on empty or non-ACM values.
  validation {
    condition     = can(regex("^arn:aws[a-zA-Z-]*:acm:[a-z0-9-]+:[0-9]{12}:certificate/.+$", trimspace(var.certificate_arn)))
    error_message = "certificate_arn must be a non-empty ACM certificate ARN; plain HTTP listeners are not supported."
  }
}

variable "enable_ecs_exec" {
  description = "Enable ECS Exec interactive shell access on both services. Disabled by default; break-glass access must be approved, audited and session-logged."
  type        = bool
  default     = false
}

variable "fargate_platform_version" {
  description = "Pinned Fargate platform version for both ECS services."
  type        = string
  default     = "1.4.0"
}

variable "alb_access_logs_bucket" {
  description = "Optional existing S3 bucket (with the AWS ELB access-log bucket policy and encryption) for ALB access logs. Empty disables ALB access logs."
  type        = string
  default     = ""
}

variable "log_kms_key_arn" {
  description = "Optional KMS customer-managed key ARN for CloudWatch log groups (VPC flow logs and container logs). Empty uses AWS-owned log encryption."
  type        = string
  default     = ""
}

variable "service_egress_cidrs" {
  description = "CIDRs reachable by API tasks on PostgreSQL (5432) and Redis (6379), for example the VPC CIDR or a peered data-subnet CIDR. Keep this list minimal."
  type        = list(string)
  default     = ["10.40.0.0/16"]
}

variable "https_egress_cidrs" {
  description = "Destination CIDRs reachable on TCP 443 by API tasks. Defaults to the VPC CIDR for AWS VPC endpoints (Secrets Manager, CloudWatch, STS); add approved external IdP/OIDC CIDRs explicitly when required."
  type        = list(string)
  default     = ["10.40.0.0/16"]
}

variable "customer_allowed_cidrs" {
  description = "Source CIDRs allowed to reach the public customer ALB."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "ops_allowed_cidrs" {
  description = "Source CIDRs allowed to reach the internal Ops ALB (corporate network, VPN or peering)."
  type        = list(string)
  default     = ["10.0.0.0/8"]
}

variable "customer_cors_origins" {
  description = "Comma-separated browser origins allowed to call the customer API."
  type        = string
  default     = "https://studio.example.com"
}

variable "ops_cors_origins" {
  description = "Comma-separated browser origins allowed to call the Ops API."
  type        = string
  default     = "https://ops.example.com"
}

variable "customer_desired_count" {
  description = "Desired ECS task count for the customer API. Keep 1 while the control-plane snapshot is single-writer; scale only after conflict-safe multi-writer state exists."
  type        = number
  default     = 1
}

variable "ops_desired_count" {
  description = "Desired ECS task count for the Ops API."
  type        = number
  default     = 1
}

variable "log_retention_days" {
  description = "CloudWatch log retention for container logs."
  type        = number
  default     = 30
}
