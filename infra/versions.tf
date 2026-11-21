terraform {
  required_version = ">= 1.11" # use_lockfile needs 1.10+

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.73"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
  }

  # State lives in the bucket made by infra/bootstrap. use_lockfile = lock with an S3 file (no DynamoDB table).
  # The bucket name holds the account id, so it is not here: pass it with
  #   terraform init -backend-config=backend.hcl   (copy backend.hcl.example; backend.hcl is git-ignored)
  backend "s3" {
    key          = "docs-rag-assistant/terraform.tfstate"
    region       = "ap-southeast-2"
    use_lockfile = true
    encrypt      = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = { project = "docs-rag-assistant", managed_by = "terraform" }
  }
}
