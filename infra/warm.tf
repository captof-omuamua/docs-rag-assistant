# Keep one copy of the function warm so a visitor does not wait for a cold start.
# Every 5 minutes EventBridge Scheduler sends a /health request to the `live` alias.
# A warm /health takes a few milliseconds: about 8,600 calls a month, well inside Lambda's
# monthly free allowance (and Scheduler's free invocations). Set keep_warm = false to stop it.

variable "keep_warm" {
  description = "Ping the live alias every 5 minutes so it stays warm."
  type        = bool
  default     = true
}

# The role Scheduler uses to call the function: invoke the live alias only.
resource "aws_iam_role" "warm" {
  count = var.keep_warm ? 1 : 0
  name  = "${var.function_name}-warm"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "scheduler.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "warm" {
  count = var.keep_warm ? 1 : 0
  role  = aws_iam_role.warm[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "lambda:InvokeFunction"
      Resource = aws_lambda_alias.live.arn
    }]
  })
}

resource "aws_scheduler_schedule" "warm" {
  count               = var.keep_warm ? 1 : 0
  name                = "${var.function_name}-warm"
  schedule_expression = "rate(5 minutes)"

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_lambda_alias.live.arn
    role_arn = aws_iam_role.warm[0].arn
    # The same event shape API Gateway sends (payload format 2.0), for GET /health.
    input = jsonencode({
      version        = "2.0"
      routeKey       = "$default"
      rawPath        = "/health"
      rawQueryString = ""
      headers        = { "user-agent" = "keep-warm" }
      requestContext = {
        http  = { method = "GET", path = "/health", protocol = "HTTP/1.1", sourceIp = "127.0.0.1", userAgent = "keep-warm" }
        stage = "$default"
      }
      isBase64Encoded = false
    })
    retry_policy {
      maximum_retry_attempts = 0
    }
  }
}
