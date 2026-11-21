# Private image repository. The Lambda image (about 1.5 GB of layers) lives here.
resource "aws_ecr_repository" "app" {
  name                 = "docs-rag-assistant"
  image_tag_mutability = "IMMUTABLE" # a tag (the git SHA) can never be overwritten

  image_scanning_configuration {
    scan_on_push = true
  }
}

# Storage is billed per GB-month: keep only the 3 newest images.
resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the 3 newest images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 3
      }
      action = { type = "expire" }
    }]
  })
}

# Lets the Lambda service pull this function's image (needed when a version is created by the deploy role).
resource "aws_ecr_repository_policy" "lambda_pull" {
  repository = aws_ecr_repository.app.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "LambdaPull"
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
      Condition = {
        StringLike = { "aws:sourceArn" = "arn:aws:lambda:${var.region}:${data.aws_caller_identity.me.account_id}:function:${var.function_name}" }
      }
    }]
  })
}

data "aws_caller_identity" "me" {}
