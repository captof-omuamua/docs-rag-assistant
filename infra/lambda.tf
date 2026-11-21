# ---- Execution role: what the function itself may do ----
resource "aws_iam_role" "lambda" {
  name = "${var.function_name}-lambda" # normal path "/": the account blocks only /managed/
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Basic logging only (CreateLogStream / PutLogEvents).
resource "aws_iam_role_policy_attachment" "logs" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# Read the three secrets under /docs-rag/ and decrypt them (AWS-managed SSM key, only when called through SSM).
resource "aws_iam_role_policy" "secrets" {
  name = "read-own-parameters"
  role = aws_iam_role.lambda.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ssm:GetParameter"
        Resource = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.me.account_id}:parameter/docs-rag/*"
      },
      {
        Effect    = "Allow"
        Action    = "kms:Decrypt"
        Resource  = "*"
        Condition = { StringEquals = { "kms:ViaService" = "ssm.${var.region}.amazonaws.com" } }
      }
    ]
  })
}

# ---- Logs: kept 7 days ----
resource "aws_cloudwatch_log_group" "app" {
  name              = "/aws/lambda/${var.function_name}"
  retention_in_days = 7
}

# ---- The function ----
resource "aws_lambda_function" "app" {
  function_name = var.function_name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.app.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = 3008 # the most this account allows
  # A cold start reads the 1.2 GB search model from the image: 46-62 s once the image is cached,
  # over 120 s the very first time. So the function gets 120 s: the visitor's gateway request still
  # stops at 30 s, but the start-up finishes and the keep-warm ping (warm.tf) keeps that copy ready.
  # Warm answers take 9-17 s.
  timeout = 120
  publish = true # makes a numbered version on every change

  ephemeral_storage {
    size = 512
  }

  # Non-secret settings only. Secrets are read from Parameter Store by entry.py.
  environment {
    variables = {
      RAG_QDRANT_URL    = var.qdrant_url
      RAG_COLLECTION    = var.collection
      SSM_PREFIX        = "/docs-rag"
      RAG_ENABLE_UI     = "0"  # no Gradio page in Lambda
      RAG_ENABLE_DOCS   = "0"  # /docs, /redoc, /openapi.json need no key, so they stay off
      RAG_LLM_TIMEOUT_S = "20" # model call must end well before the gateway stops waiting at 30 s
      # The float32 search model does not fit 3008 MB with PyTorch (Max Memory Used hit 3,002 MB and
      # the call timed out); bfloat16 does (peak about 1.93 GB) with the same page recall@10 on the
      # 48 development questions (0.812 both).
      RAG_EMBED_PRECISION = "bfloat16"
      RAG_PRELOAD         = "1"                    # load the search model at start-up, not on the first question
      RAG_CALL_LOG        = "/tmp/llm_calls.jsonl" # Lambda can only write under /tmp
      SECRETS_VERSION     = var.secrets_version    # bump to make the function re-read rotated secrets
    }
  }

  # No reserved concurrency: the account limit is 10 and AWS keeps 10 unreserved.

  # The deploy pipeline pushes new code (outside Terraform), so Terraform must not roll it back.
  lifecycle {
    ignore_changes = [image_uri]
  }

  depends_on = [aws_cloudwatch_log_group.app, aws_iam_role_policy_attachment.logs]
}

# ---- Aliases: stable names that point at versions ----
# The pipeline moves both aliases with `aws lambda update-alias`, so Terraform ignores the version.
resource "aws_lambda_alias" "staging" {
  name             = "staging"
  function_name    = aws_lambda_function.app.function_name
  function_version = aws_lambda_function.app.version

  lifecycle {
    ignore_changes = [function_version]
  }
}

resource "aws_lambda_alias" "live" {
  name             = "live"
  function_name    = aws_lambda_function.app.function_name
  function_version = aws_lambda_function.app.version

  # Canary: send canary_weight of the traffic to a second version. Not set by default.
  dynamic "routing_config" {
    for_each = var.canary_version == "" ? [] : [1]
    content {
      additional_version_weights = { (var.canary_version) = var.canary_weight }
    }
  }

  lifecycle {
    ignore_changes = [function_version]
  }
}

# ---- Public door: API Gateway HTTP API with a throttle, in front of the live alias ----
# The Function URL is gone, so the function cannot be called around the throttle.
resource "aws_apigatewayv2_api" "http" {
  name          = "${var.function_name}-http"
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_integration" "live" {
  api_id                 = aws_apigatewayv2_api.http.id
  integration_type       = "AWS_PROXY" # Lambda proxy integration
  integration_uri        = aws_lambda_alias.live.invoke_arn
  payload_format_version = "2.0"
  timeout_milliseconds   = 30000 # the HTTP API maximum; a warm answer takes about 9-17 s
}

resource "aws_apigatewayv2_route" "default" {
  api_id    = aws_apigatewayv2_api.http.id
  route_key = "$default"
  target    = "integrations/${aws_apigatewayv2_integration.live.id}"
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.http.id
  name        = "$default"
  auto_deploy = true

  # Stage throttle: 1 request per second on average, bursts of up to 3 (a demo needs no more). Excess gets HTTP 429.
  default_route_settings {
    throttling_rate_limit  = 1
    throttling_burst_limit = 3
  }
}

# Only this API may invoke the function, and only the live alias (not $LATEST, not staging).
resource "aws_lambda_permission" "apigw_live" {
  statement_id  = "AllowApiGatewayInvokeLive"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.app.function_name
  qualifier     = aws_lambda_alias.live.name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.http.execution_arn}/*/*"
}
