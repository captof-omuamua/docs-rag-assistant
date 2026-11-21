output "api_endpoint" {
  description = "Public URL (live alias, throttled). Calls need the X-API-Key header. Has no trailing slash."
  value       = aws_apigatewayv2_api.http.api_endpoint
}

output "repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "function_name" {
  value = aws_lambda_function.app.function_name
}

output "deploy_role_arn" {
  description = "Set this as the GitHub repository variable AWS_DEPLOY_ROLE_ARN."
  value       = local.deploy ? aws_iam_role.deploy[0].arn : ""
}

output "breaker_topic_arn" {
  description = "SNS topic that trips the cost circuit breaker (publish to it to test)."
  value       = aws_sns_topic.breaker.arn
}
