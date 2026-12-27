locals {
  name = "${var.project}-${var.environment}"
  azs  = slice(data.aws_availability_zones.available.names, 0, var.az_count)
  tags = {
    Project     = var.project
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

data "aws_availability_zones" "available" {
  state = "available"
}

# ---------------------------------------------------------------------------
# VPC: public subnets for the customer ALB and NAT, private subnets for tasks
# and the internal Ops ALB.
# ---------------------------------------------------------------------------

resource "aws_vpc" "this" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = merge(local.tags, { Name = "${local.name}-vpc" })
}

resource "aws_internet_gateway" "this" {
  vpc_id = aws_vpc.this.id
  tags   = merge(local.tags, { Name = "${local.name}-igw" })
}

resource "aws_subnet" "public" {
  count             = length(local.azs)
  vpc_id            = aws_vpc.this.id
  cidr_block        = cidrsubnet(var.vpc_cidr, 8, count.index)
  availability_zone = local.azs[count.index]
  # Only the NAT gateway needs a public address (Elastic IP), never instances by default.
  map_public_ip_on_launch = false
  tags                    = merge(local.tags, { Name = "${local.name}-public-${count.index}", Tier = "public" })
}

resource "aws_subnet" "private" {
  count             = length(local.azs)
  vpc_id            = aws_vpc.this.id
  cidr_block        = cidrsubnet(var.vpc_cidr, 8, count.index + 10)
  availability_zone = local.azs[count.index]
  tags              = merge(local.tags, { Name = "${local.name}-private-${count.index}", Tier = "private" })
}

resource "aws_eip" "nat" {
  domain = "vpc"
  tags   = merge(local.tags, { Name = "${local.name}-nat-eip" })
}

resource "aws_nat_gateway" "this" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.public[0].id
  tags          = merge(local.tags, { Name = "${local.name}-nat" })
  depends_on    = [aws_internet_gateway.this]
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.this.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.this.id
  }
  tags = merge(local.tags, { Name = "${local.name}-public-rt" })
}

resource "aws_route_table_association" "public" {
  count          = length(local.azs)
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.this.id
  route {
    cidr_block     = "0.0.0.0/0"
    nat_gateway_id = aws_nat_gateway.this.id
  }
  tags = merge(local.tags, { Name = "${local.name}-private-rt" })
}

resource "aws_route_table_association" "private" {
  count          = length(local.azs)
  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

# ---------------------------------------------------------------------------
# Security groups
# ---------------------------------------------------------------------------

resource "aws_security_group" "alb_customer" {
  name        = "${local.name}-alb-customer"
  description = "Public customer API load balancer"
  vpc_id      = aws_vpc.this.id
  tags        = local.tags

  ingress {
    description = "HTTP (redirects to HTTPS only)"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = var.customer_allowed_cidrs
  }
  ingress {
    description = "HTTPS"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = var.customer_allowed_cidrs
  }
}

resource "aws_security_group" "alb_ops" {
  name        = "${local.name}-alb-ops"
  description = "Internal Ops API load balancer (corporate/VPN sources only)"
  vpc_id      = aws_vpc.this.id
  tags        = local.tags

  ingress {
    description = "HTTP from allowed internal ranges (redirects to HTTPS only)"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = var.ops_allowed_cidrs
  }
  ingress {
    description = "HTTPS from allowed internal ranges"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = var.ops_allowed_cidrs
  }
}

resource "aws_security_group" "tasks_customer" {
  name        = "${local.name}-tasks-customer"
  description = "Customer API ECS tasks"
  vpc_id      = aws_vpc.this.id
  tags        = local.tags

  ingress {
    description     = "Customer API from customer ALB only"
    from_port       = 8000
    to_port         = 8000
    protocol        = "tcp"
    security_groups = [aws_security_group.alb_customer.id]
  }
  # Narrow egress: HTTPS only to var.https_egress_cidrs (default: VPC CIDR for
  # AWS VPC endpoints; add approved external IdP/OIDC CIDRs explicitly), DNS to
  # the VPC resolver, and data stores in the configured service CIDRs.
  egress {
    description = "HTTPS egress to approved AWS endpoint or third-party CIDRs"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = var.https_egress_cidrs
  }
  egress {
    description = "DNS resolver"
    from_port   = 53
    to_port     = 53
    protocol    = "udp"
    cidr_blocks = [var.vpc_cidr]
  }
  egress {
    description = "DNS resolver TCP"
    from_port   = 53
    to_port     = 53
    protocol    = "tcp"
    cidr_blocks = [var.vpc_cidr]
  }
  egress {
    description = "PostgreSQL service egress"
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = var.service_egress_cidrs
  }
  egress {
    description = "Redis service egress"
    from_port   = 6379
    to_port     = 6379
    protocol    = "tcp"
    cidr_blocks = var.service_egress_cidrs
  }
}

resource "aws_security_group" "tasks_ops" {
  name        = "${local.name}-tasks-ops"
  description = "Internal Ops API ECS tasks"
  vpc_id      = aws_vpc.this.id
  tags        = local.tags

  ingress {
    description     = "Ops API from internal Ops ALB only"
    from_port       = 8001
    to_port         = 8001
    protocol        = "tcp"
    security_groups = [aws_security_group.alb_ops.id]
  }
  egress {
    description = "HTTPS egress to approved AWS endpoint or third-party CIDRs"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = var.https_egress_cidrs
  }
  egress {
    description = "DNS resolver"
    from_port   = 53
    to_port     = 53
    protocol    = "udp"
    cidr_blocks = [var.vpc_cidr]
  }
  egress {
    description = "DNS resolver TCP"
    from_port   = 53
    to_port     = 53
    protocol    = "tcp"
    cidr_blocks = [var.vpc_cidr]
  }
  egress {
    description = "PostgreSQL service egress"
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = var.service_egress_cidrs
  }
  egress {
    description = "Redis service egress"
    from_port   = 6379
    to_port     = 6379
    protocol    = "tcp"
    cidr_blocks = var.service_egress_cidrs
  }
}

# ALB egress to its own target tasks only. Separate rule resources avoid a
# security-group reference cycle with the tasks' ingress rules.
resource "aws_vpc_security_group_egress_rule" "alb_customer_to_tasks" {
  security_group_id            = aws_security_group.alb_customer.id
  referenced_security_group_id = aws_security_group.tasks_customer.id
  description                  = "Customer ALB to customer API targets only"
  ip_protocol                  = "tcp"
  from_port                    = 8000
  to_port                      = 8000
}

resource "aws_vpc_security_group_egress_rule" "alb_ops_to_tasks" {
  security_group_id            = aws_security_group.alb_ops.id
  referenced_security_group_id = aws_security_group.tasks_ops.id
  description                  = "Ops ALB to Ops API targets only"
  ip_protocol                  = "tcp"
  from_port                    = 8001
  to_port                      = 8001
}

# ---------------------------------------------------------------------------
# Load balancers: public customer ALB + internal Ops ALB
# ---------------------------------------------------------------------------

resource "aws_lb" "customer" {
  name                       = substr("${local.name}-customer", 0, 32)
  internal                   = false
  load_balancer_type         = "application"
  security_groups            = [aws_security_group.alb_customer.id]
  subnets                    = aws_subnet.public[*].id
  drop_invalid_header_fields = true
  dynamic "access_logs" {
    for_each = var.alb_access_logs_bucket == "" ? [] : [1]
    content {
      bucket  = var.alb_access_logs_bucket
      prefix  = "customer"
      enabled = true
    }
  }
  tags = local.tags
}

resource "aws_lb" "ops" {
  name                       = substr("${local.name}-ops", 0, 32)
  internal                   = true
  load_balancer_type         = "application"
  security_groups            = [aws_security_group.alb_ops.id]
  subnets                    = aws_subnet.private[*].id
  drop_invalid_header_fields = true
  dynamic "access_logs" {
    for_each = var.alb_access_logs_bucket == "" ? [] : [1]
    content {
      bucket  = var.alb_access_logs_bucket
      prefix  = "ops"
      enabled = true
    }
  }
  tags = local.tags
}

resource "aws_lb_target_group" "customer" {
  name                 = substr("${local.name}-customer", 0, 32)
  port                 = 8000
  protocol             = "HTTP"
  target_type          = "ip"
  vpc_id               = aws_vpc.this.id
  deregistration_delay = 15
  health_check {
    path                = "/readyz"
    matcher             = "200"
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
  tags = local.tags
}

resource "aws_lb_target_group" "ops" {
  name                 = substr("${local.name}-ops", 0, 32)
  port                 = 8001
  protocol             = "HTTP"
  target_type          = "ip"
  vpc_id               = aws_vpc.this.id
  deregistration_delay = 15
  health_check {
    path                = "/readyz"
    matcher             = "200"
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
  tags = local.tags
}

# TLS is mandatory: certificate_arn is required and validated, so there is no
# plain-HTTP forwarding listener. Port 80 only redirects to HTTPS.
resource "aws_lb_listener" "customer_http_redirect" {
  load_balancer_arn = aws_lb.customer.arn
  port              = 80
  protocol          = "HTTP"
  default_action {
    type = "redirect"
    redirect {
      port        = "443"
      protocol    = "HTTPS"
      status_code = "HTTP_301"
    }
  }
}

resource "aws_lb_listener" "customer_https" {
  load_balancer_arn = aws_lb.customer.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.certificate_arn
  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.customer.arn
  }
}

resource "aws_lb_listener" "ops_http_redirect" {
  load_balancer_arn = aws_lb.ops.arn
  port              = 80
  protocol          = "HTTP"
  default_action {
    type = "redirect"
    redirect {
      port        = "443"
      protocol    = "HTTPS"
      status_code = "HTTP_301"
    }
  }
}

resource "aws_lb_listener" "ops_https" {
  load_balancer_arn = aws_lb.ops.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.certificate_arn
  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.ops.arn
  }
}

# ---------------------------------------------------------------------------
# VPC Flow Logs (rejected + accepted traffic metadata, no packet payloads)
# ---------------------------------------------------------------------------

resource "aws_cloudwatch_log_group" "vpc_flow_logs" {
  name              = "/aws/vpc/flowlogs/${local.name}"
  retention_in_days = var.log_retention_days
  kms_key_id        = var.log_kms_key_arn == "" ? null : var.log_kms_key_arn
  tags              = local.tags
}

data "aws_iam_policy_document" "flow_logs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["vpc-flow-logs.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "flow_logs" {
  name               = "${local.name}-vpc-flow-logs"
  assume_role_policy = data.aws_iam_policy_document.flow_logs_assume.json
  tags               = local.tags
}

data "aws_iam_policy_document" "flow_logs_write" {
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"]
    resources = ["${aws_cloudwatch_log_group.vpc_flow_logs.arn}:*"]
  }
}

resource "aws_iam_role_policy" "flow_logs_write" {
  name   = "${local.name}-vpc-flow-logs-write"
  role   = aws_iam_role.flow_logs.id
  policy = data.aws_iam_policy_document.flow_logs_write.json
}

resource "aws_flow_log" "this" {
  vpc_id               = aws_vpc.this.id
  traffic_type         = "ALL"
  iam_role_arn         = aws_iam_role.flow_logs.arn
  log_destination_type = "cloud-watch-logs"
  log_destination      = aws_cloudwatch_log_group.vpc_flow_logs.arn
  tags                 = local.tags
}

# ---------------------------------------------------------------------------
# ECS Fargate cluster, IAM, logs and services
# ---------------------------------------------------------------------------

resource "aws_ecs_cluster" "this" {
  name = local.name
  setting {
    name  = "containerInsights"
    value = "enabled"
  }
  tags = local.tags
}

data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "execution" {
  name               = "${local.name}-ecs-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
  tags               = local.tags
}

resource "aws_iam_role_policy_attachment" "execution_managed" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

data "aws_iam_policy_document" "execution_secrets" {
  statement {
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [var.secrets_manager_secret_arn]
  }
}

resource "aws_iam_role_policy" "execution_secrets" {
  name   = "${local.name}-read-app-secret"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution_secrets.json
}

resource "aws_iam_role" "task" {
  name               = "${local.name}-ecs-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
  tags               = local.tags
}

resource "aws_cloudwatch_log_group" "customer" {
  name              = "/ecs/${local.name}-customer"
  retention_in_days = var.log_retention_days
  kms_key_id        = var.log_kms_key_arn == "" ? null : var.log_kms_key_arn
  tags              = local.tags
}

resource "aws_cloudwatch_log_group" "ops" {
  name              = "/ecs/${local.name}-ops"
  retention_in_days = var.log_retention_days
  kms_key_id        = var.log_kms_key_arn == "" ? null : var.log_kms_key_arn
  tags              = local.tags
}

resource "aws_ecs_task_definition" "customer" {
  family                   = "${local.name}-customer"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "512"
  memory                   = "1024"
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode([
    {
      name                   = "customer-api"
      image                  = var.customer_image
      essential              = true
      readonlyRootFilesystem = true
      portMappings = [
        { containerPort = 8000, protocol = "tcp" }
      ]
      environment = [
        { name = "CAUSALSTREAM_RANK_TIMEOUT_MS", value = "20" },
        { name = "CAUSALSTREAM_CORS_ORIGINS", value = var.customer_cors_origins },
      ]
      secrets = [
        { name = "CAUSALSTREAM_API_KEYS", valueFrom = "${var.secrets_manager_secret_arn}:CAUSALSTREAM_API_KEYS::" },
        { name = "CAUSALSTREAM_TENANTS_JSON", valueFrom = "${var.secrets_manager_secret_arn}:CAUSALSTREAM_TENANTS_JSON::" },
        { name = "CAUSALSTREAM_REDIS_URL", valueFrom = "${var.secrets_manager_secret_arn}:CAUSALSTREAM_REDIS_URL::" },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.customer.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "customer"
        }
      }
    }
  ])
  tags = local.tags
}

resource "aws_ecs_task_definition" "ops" {
  family                   = "${local.name}-ops"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "256"
  memory                   = "512"
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode([
    {
      name                   = "ops-api"
      image                  = var.ops_image
      essential              = true
      readonlyRootFilesystem = true
      command                = ["uvicorn", "causal_stream.internal_api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
      portMappings = [
        { containerPort = 8001, protocol = "tcp" }
      ]
      environment = [
        { name = "CAUSALSTREAM_OPS_CORS_ORIGINS", value = var.ops_cors_origins },
      ]
      # Least privilege: the Ops task never receives tenant API keys or tenant bootstrap JSON.
      secrets = [
        { name = "CAUSALSTREAM_OPS_API_KEY", valueFrom = "${var.secrets_manager_secret_arn}:CAUSALSTREAM_OPS_API_KEY::" },
        { name = "CAUSALSTREAM_OPS_TOTP_SECRET", valueFrom = "${var.secrets_manager_secret_arn}:CAUSALSTREAM_OPS_TOTP_SECRET::" },
        { name = "CAUSALSTREAM_REDIS_URL", valueFrom = "${var.secrets_manager_secret_arn}:CAUSALSTREAM_REDIS_URL::" },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.ops.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "ops"
        }
      }
    }
  ])
  tags = local.tags
}

resource "aws_ecs_service" "customer" {
  name                              = "customer"
  cluster                           = aws_ecs_cluster.this.id
  task_definition                   = aws_ecs_task_definition.customer.arn
  desired_count                     = var.customer_desired_count
  launch_type                       = "FARGATE"
  platform_version                  = var.fargate_platform_version
  health_check_grace_period_seconds = 30
  enable_execute_command            = var.enable_ecs_exec

  network_configuration {
    subnets          = aws_subnet.private[*].id
    security_groups  = [aws_security_group.tasks_customer.id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.customer.arn
    container_name   = "customer-api"
    container_port   = 8000
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  depends_on = [aws_lb_listener.customer_http_redirect, aws_lb_listener.customer_https]
  tags       = local.tags
}

resource "aws_ecs_service" "ops" {
  name                              = "ops"
  cluster                           = aws_ecs_cluster.this.id
  task_definition                   = aws_ecs_task_definition.ops.arn
  desired_count                     = var.ops_desired_count
  launch_type                       = "FARGATE"
  platform_version                  = var.fargate_platform_version
  health_check_grace_period_seconds = 30
  enable_execute_command            = var.enable_ecs_exec

  network_configuration {
    subnets          = aws_subnet.private[*].id
    security_groups  = [aws_security_group.tasks_ops.id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.ops.arn
    container_name   = "ops-api"
    container_port   = 8001
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  depends_on = [aws_lb_listener.ops_http_redirect, aws_lb_listener.ops_https]
  tags       = local.tags
}
