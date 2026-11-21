variable "region" {
  description = "The only region this account may use."
  type        = string
  default     = "ap-southeast-2"
}

variable "function_name" {
  type    = string
  default = "docs-rag-assistant"
}

variable "image_tag" {
  description = "Tag of the image in ECR that the function runs (the git SHA, or the tag of the first hand-pushed image)."
  type        = string
}

variable "qdrant_url" {
  description = "URL of the Qdrant Cloud cluster (not secret). The key is in Parameter Store."
  type        = string
}

variable "collection" {
  description = "Qdrant collection to search."
  type        = string
  default     = "financebench"
}

variable "canary_version" {
  description = "Function version that gets canary_weight of the traffic on alias live. Empty = no canary."
  type        = string
  default     = ""
}

variable "canary_weight" {
  description = "Share of traffic (0 to 1) sent to canary_version, e.g. 0.1 for 10 percent."
  type        = number
  default     = 0.1
}

variable "alarm_email" {
  description = "E-mail for alarms and budget alerts. Empty = no SNS topic and no budget are created."
  type        = string
  default     = ""
}

variable "monthly_budget_usd" {
  type    = number
  default = 10
}

variable "github_repo" {
  description = "GitHub repository allowed to deploy, as owner/name. Empty = no OIDC provider and no deploy role."
  type        = string
  default     = ""
}

variable "secrets_version" {
  description = "Change this after rotating a secret in Parameter Store: it publishes a new version, so new copies read the new value at start-up."
  type        = string
  default     = "1"
}
