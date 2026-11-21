# Alarms watch the whole function. They e-mail the owner through an SNS topic, which exists only when alarm_email is set.
locals {
  notify = var.alarm_email != ""
}

resource "aws_sns_topic" "alarms" {
  count = local.notify ? 1 : 0
  name  = "${var.function_name}-alarms"
}

resource "aws_sns_topic_subscription" "email" {
  count     = local.notify ? 1 : 0
  topic_arn = aws_sns_topic.alarms[0].arn
  protocol  = "email"
  endpoint  = var.alarm_email # the owner must click the confirmation e-mail
}

# 3 or more errors in 5 minutes.
resource "aws_cloudwatch_metric_alarm" "errors" {
  alarm_name          = "${var.function_name}-errors"
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = var.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 3
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching" # no traffic is not an error
  alarm_actions       = aws_sns_topic.alarms[*].arn
}

# Visitors waiting too long: the gateway's p99 latency above 25 s for 15 minutes in a row.
# (Not the function's own Duration: that includes the keep-warm start-ups, which take ~50 s by
# design and would e-mail on every cold start.)
resource "aws_cloudwatch_metric_alarm" "duration_p99" {
  alarm_name          = "${var.function_name}-duration-p99"
  namespace           = "AWS/ApiGateway"
  metric_name         = "Latency"
  dimensions          = { ApiId = aws_apigatewayv2_api.http.id }
  extended_statistic  = "p99"
  period              = 300
  evaluation_periods  = 3
  threshold           = 25000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = aws_sns_topic.alarms[*].arn
}

# Throttles: calls refused because of the concurrency limit (10 in this account).
resource "aws_cloudwatch_metric_alarm" "throttles" {
  alarm_name          = "${var.function_name}-throttles"
  namespace           = "AWS/Lambda"
  metric_name         = "Throttles"
  dimensions          = { FunctionName = var.function_name }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = aws_sns_topic.alarms[*].arn
}

# More than 600 calls to the function in 1 hour (the gateway throttle of 1 request per second allows at most 3,600 an hour, so this is a "look now" signal).
resource "aws_cloudwatch_metric_alarm" "invocations" {
  alarm_name          = "${var.function_name}-invocations"
  namespace           = "AWS/Lambda"
  metric_name         = "Invocations"
  dimensions          = { FunctionName = var.function_name }
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 600
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = concat(aws_sns_topic.alarms[*].arn, [aws_sns_topic.breaker.arn]) # also trips the circuit breaker (breaker.tf)
}

# More than 300 client errors (4xx: wrong keys, throttled 429s) at the API in 5 minutes: a flood.
resource "aws_cloudwatch_metric_alarm" "api_4xx" {
  alarm_name          = "${var.function_name}-api-4xx"
  namespace           = "AWS/ApiGateway"
  metric_name         = "4xx"
  dimensions          = { ApiId = aws_apigatewayv2_api.http.id }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 300
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = aws_sns_topic.alarms[*].arn
}
