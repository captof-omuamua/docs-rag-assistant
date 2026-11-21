"""Circuit breaker: on a cost alarm, reserve 0 concurrency for the app function (stops it)."""
import json
import logging
import os

import boto3

log = logging.getLogger()
log.setLevel(logging.INFO)
lambda_client = boto3.client("lambda")


def handler(event, context):
    # SNS wraps the alarm message as a JSON string; a hand-made test message may be plain text.
    raw = event["Records"][0]["Sns"]["Message"]
    try:
        alarm = json.loads(raw).get("AlarmName", "unknown")
    except (ValueError, AttributeError):
        alarm = "unknown (test message)"
    target = os.environ["TARGET_FUNCTION"]
    log.info("breaker tripped by alarm: %s; reserving 0 concurrency for %s", alarm, target)
    # 0 reserved = every call to the function is throttled until a human deletes the setting.
    lambda_client.put_function_concurrency(FunctionName=target, ReservedConcurrentExecutions=0)
