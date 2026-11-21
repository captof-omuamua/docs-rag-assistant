# Monthly cost budget with e-mail alerts at 50% and 100% of actual spend. Only when alarm_email is set.
resource "aws_budgets_budget" "monthly" {
  count        = local.notify ? 1 : 0
  name         = "docs-rag-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  # Count usage BEFORE credits: with credits netted out the cost shows $0 and no alert would fire.
  cost_types {
    include_credit = false
    include_refund = false
  }

  dynamic "notification" {
    for_each = [50, 100]
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value
      threshold_type             = "PERCENTAGE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = [var.alarm_email]
    }
  }
}
