output "vpc_id" {
  description = "VPC created for CausalStream."
  value       = aws_vpc.this.id
}

output "customer_api_url" {
  description = "Public customer API endpoint (HTTPS only; HTTP on port 80 redirects to 443)."
  value       = "https://${aws_lb.customer.dns_name}"
}

output "ops_api_url" {
  description = "Internal Ops API endpoint (reachable only from ops_allowed_cidrs; HTTPS only)."
  value       = "https://${aws_lb.ops.dns_name}"
}

output "customer_alb_dns_name" {
  value = aws_lb.customer.dns_name
}

output "ops_alb_dns_name" {
  value = aws_lb.ops.dns_name
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.this.name
}

output "secrets_manager_secret_arn" {
  description = "Secret read by ECS task definitions at runtime; values are never stored in Terraform state by this configuration."
  value       = var.secrets_manager_secret_arn
}
