# Cost circuit breaker: a cost alarm fires -> SNS topic -> small function -> reserved concurrency 0 on the app.
# Reset by hand: aws lambda delete-function-concurrency --function-name docs-rag-assistant

resource "aws_sns_topic" "breaker" {
  name = "docs-rag-breaker" # always created, independent of alarm_email
}

data "archive_file" "breaker" {
  type        = "zip"
  source_file = "${path.module}/breaker/handler.py"
  output_path = "${path.module}/build/breaker.zip"
}

resource "aws_iam_role" "breaker" {
  name = "${var.function_name}-breaker"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Least privilege: one action on one function, plus writing its own logs.
resource "aws_iam_role_policy" "breaker" {
  name = "stop-app-and-log"
  role = aws_iam_role.breaker.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "lambda:PutFunctionConcurrency"
        Resource = aws_lambda_function.app.arn
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.breaker.arn}:*"
      }
    ]
  })
}

resource "aws_cloudwatch_log_group" "breaker" {
  name              = "/aws/lambda/${var.function_name}-breaker"
  retention_in_days = 7
}

resource "aws_lambda_function" "breaker" {
  function_name    = "${var.function_name}-breaker"
  role             = aws_iam_role.breaker.arn
  runtime          = "python3.12"
  handler          = "handler.handler"
  filename         = data.archive_file.breaker.output_path
  source_code_hash = data.archive_file.breaker.output_base64sha256
  memory_size      = 128
  timeout          = 10

  environment {
    variables = { TARGET_FUNCTION = aws_lambda_function.app.function_name }
  }

  depends_on = [aws_cloudwatch_log_group.breaker, aws_iam_role_policy.breaker]
}

resource "aws_lambda_permission" "breaker_sns" {
  statement_id  = "AllowSnsInvokeBreaker"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.breaker.function_name
  principal     = "sns.amazonaws.com"
  source_arn    = aws_sns_topic.breaker.arn
}

resource "aws_sns_topic_subscription" "breaker" {
  topic_arn  = aws_sns_topic.breaker.arn
  protocol   = "lambda"
  endpoint   = aws_lambda_function.breaker.arn
  depends_on = [aws_lambda_permission.breaker_sns]
}

# More than one hour of total compute (3,600,000 ms summed over all calls) within 1 hour.
resource "aws_cloudwatch_metric_alarm" "compute_hour" {
  alarm_name          = "${var.function_name}-compute-hour"
  namespace           = "AWS/Lambda"
  metric_name         = "Duration"
  dimensions          = { FunctionName = var.function_name }
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 3600000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = concat(aws_sns_topic.alarms[*].arn, [aws_sns_topic.breaker.arn])
}
