# Lets GitHub Actions deploy without stored AWS keys: GitHub proves who it is with a short-lived token.
# Nothing is created when github_repo is empty.
locals {
  deploy = var.github_repo != ""
  fn_arn = aws_lambda_function.app.arn
}

# One per account. If the account already has one for GitHub, import it instead of creating it.
resource "aws_iam_openid_connect_provider" "github" {
  count          = local.deploy ? 1 : 0
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

resource "aws_iam_role" "deploy" {
  count = local.deploy ? 1 : 0
  name  = "${var.function_name}-deploy"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = aws_iam_openid_connect_provider.github[0].arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        # Only this repository, only the main branch.
        StringEquals = {
          "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          "token.actions.githubusercontent.com:sub" = "repo:${var.github_repo}:ref:refs/heads/main"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "deploy" {
  count = local.deploy ? 1 : 0
  name  = "deploy"
  role  = aws_iam_role.deploy[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "EcrLogin"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*" # this action cannot be limited to one repository
      },
      {
        Sid    = "EcrPush"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
          "ecr:InitiateLayerUpload", "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage",
          "ecr:DescribeImages",
        ]
        Resource = aws_ecr_repository.app.arn
      },
      {
        Sid    = "LambdaRelease"
        Effect = "Allow"
        Action = [
          "lambda:UpdateFunctionCode", "lambda:GetFunction", "lambda:GetFunctionConfiguration",
          "lambda:PublishVersion", "lambda:UpdateAlias", "lambda:GetAlias",
          "lambda:InvokeFunction", # for the health check on the staging alias
        ]
        Resource = [local.fn_arn, "${local.fn_arn}:*"] # the function and its aliases/versions
      },
      {
        Sid      = "ReadAlarm"
        Effect   = "Allow"
        Action   = "cloudwatch:DescribeAlarms"
        Resource = "*"
      },
    ]
  })
}
