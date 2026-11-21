"""Start-up wrapper for Lambda: read the three secrets from Parameter Store, then run the API.

The app reads its settings from environment variables, so we put the secrets there and
replace this process with uvicorn. Values are never printed or logged.
"""
import os
import sys

# Parameter name (under SSM_PREFIX) -> environment variable the app reads.
SECRETS = {
    "service_api_key": "RAG_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "qdrant_api_key": "RAG_QDRANT_API_KEY",
}


def load_secrets() -> None:
    # Only on Lambda (the execution role supplies credentials). Locally the variables are
    # passed in with `docker run -e`, so we skip the fetch.
    if "AWS_LAMBDA_FUNCTION_NAME" not in os.environ:
        return
    import boto3

    ssm = boto3.client("ssm")
    prefix = os.environ.get("SSM_PREFIX", "/docs-rag")
    for name, env_var in SECRETS.items():
        if os.environ.get(env_var):
            continue
        try:
            reply = ssm.get_parameter(Name=f"{prefix}/{name}", WithDecryption=True)
        except ssm.exceptions.ParameterNotFound:
            print(f"parameter {prefix}/{name} not found; {env_var} stays unset", file=sys.stderr)
            continue
        os.environ[env_var] = reply["Parameter"]["Value"]


if __name__ == "__main__":
    load_secrets()
    # exec: uvicorn becomes this process (same pid), so Lambda stops it cleanly.
    cmd = ["uvicorn", "docs_rag.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
    os.execvp("uvicorn", cmd)
