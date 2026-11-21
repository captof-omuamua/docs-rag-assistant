# Deploying to AWS Lambda (runbook)

Everything below is applied and running: the state bucket first, then the main stack. The numbers marked "measured" were
taken on the deployed service on 21 Nov 2026. Amazon Web Services (AWS) account `<ACCOUNT_ID>`, region ap-southeast-2 (Sydney) only.

## What each piece is

| Piece | File | What it does |
|---|---|---|
| Lambda image | `Dockerfile.lambda` | The normal API image plus the Lambda Web Adapter (turns Lambda calls into HTTP to uvicorn), the search model baked in (no download at run time) and `infra/lambda/entry.py` |
| Start-up wrapper | `infra/lambda/entry.py` | Reads 3 secrets from Parameter Store into environment variables, then starts uvicorn |
| State bucket | `infra/bootstrap/` | S3 bucket holding Terraform state (versioned, encrypted, private). Applied once, local state |
| Main stack | `infra/*.tf` | Amazon Elastic Container Registry (ECR) repository, function + `live`/`staging` aliases, API Gateway HTTP API (throttled, in front of `live`), log group, alarms, circuit breaker, keep-warm schedule, optional budget and GitHub deploy role |
| Pipeline | `.github/workflows/deploy.yml` | Tests, build, push, staging check, 10% canary, 100%. Manual trigger only; it has not been run |

Why Lambda behind an API Gateway HTTP API: no server to run, pay per call. There is no Function URL, so the API is the only public door. Its stage throttle (1 request per second, burst 3, excess gets HTTP 429) caps the cost of a flood, and the app's own `X-API-Key` check is the lock.

**Timeouts, and why they differ.** The function timeout is **120 s**. A cold start has to read the 1.2 GB search model from the image: 46.5-61.8 s once the image is cached on AWS, and over 120 s the very first time the image ever starts. With a 29 s timeout the start-up never finished. The API Gateway stops waiting at **30 s** (the HTTP API maximum), so a visitor whose request hits a cold copy gets a gateway error, but the start-up still finishes inside the 120 s and the next call finds a warm copy. `RAG_LLM_TIMEOUT_S=20` keeps the model call itself well inside the 30 s. Warm answers took 8.9-17.3 s (measured, 12 demo questions through the public address).

**Keep-warm.** Amazon EventBridge Scheduler calls the `live` alias of the function directly (not the gateway) every 5 minutes with a `GET /health` event, so one copy stays loaded and visitors rarely meet a cold start. It is switched off with `keep_warm = false`.

Lambda sets `RAG_ENABLE_UI=0` and `RAG_ENABLE_DOCS=0` (`/docs`, `/redoc`, `/openapi.json` need no key, so they are off). The daily spend cap and rate limit live in memory per Lambda instance and reset on a cold start, so the AWS budget and the circuit breaker are the real backstop.

The app refuses to start while `RAG_API_KEY` is unset or the default `change-me`, so the service key (`service_api_key` below) must be a long random value.

`tests/fixtures/mini` is committed, because the replay gate in `deploy.yml` runs on it.

## First-time setup (in this order)

Needs the signed-in AWS CLI and Terraform. Run from the repo root.

1. **State bucket** (once):
   `cd infra/bootstrap && terraform init && terraform apply` (creates 5 resources; the bucket is named `docs-rag-tfstate-<ACCOUNT_ID>`, built from your account id).
   Then point the main stack at it: `cp infra/backend.hcl.example infra/backend.hcl` and put your real account id in `infra/backend.hcl` (git-ignored, so the id stays out of the repo).
2. **Registry first.** The function cannot exist before an image does, so create only the repository:
   `cd infra && terraform init -backend-config=backend.hcl && terraform apply -target=aws_ecr_repository.app -target=data.aws_caller_identity.me -var image_tag=first -var qdrant_url=https://YOUR-CLUSTER.qdrant.io`
3. **Build the images** (the model is copied from your local Hugging Face cache):
   ```
   docker build -t docs-rag-assistant:dev .
   infra/scripts/stage_model.sh
   docker build --provenance=false -f Dockerfile.lambda -t docs-rag-assistant:lambda .
   ```
4. **Push** (replace the tag as you like; tags cannot be overwritten):
   ```
   REPO=<ACCOUNT_ID>.dkr.ecr.ap-southeast-2.amazonaws.com/docs-rag-assistant
   aws ecr get-login-password | docker login --username AWS --password-stdin ${REPO%%/*}
   docker tag docs-rag-assistant:lambda $REPO:first && docker push $REPO:first
   ```
5. **Secrets (before the full apply).** You type the values; Terraform never sees them. Hidden input; the value goes through stdin, so it never shows in `ps` or the command history (`--value file:///dev/stdin` is accepted by the installed CLI, checked):
   ```
   for n in anthropic_api_key service_api_key qdrant_api_key; do
     read -rs -p "$n: " v; echo
     printf %s "$v" | aws ssm put-parameter --name "/docs-rag/$n" --type SecureString --value file:///dev/stdin --overwrite >/dev/null
     unset v
   done
   ```
   `service_api_key` is the `X-API-Key` your callers send. The function reads them at start-up, so they must exist before the first call.
6. **Everything else:** `terraform apply -var image_tag=first -var qdrant_url=https://YOUR-CLUSTER.qdrant.io`
   Optional extras: add `-var alarm_email=you@example.com` (creates the Amazon Simple Notification Service (SNS) topic and the $10 budget; confirm the e-mail AWS sends. The subscription on this deployment is confirmed) and `-var github_repo=owner/name` (creates the GitHub OpenID Connect (OIDC) provider and the deploy role).
7. **Smoke test** (needs your service key in `$KEY`; `/health` needs no key): the answer must show `"qdrant":true`, not just `"status":"ok"`.
   ```
   curl -s $(terraform output -raw api_endpoint)/health | grep -q '"qdrant":true' && echo PASS || echo FAIL
   ```
   Then `curl -s -o /dev/null -w '%{http_code}\n' $(terraform output -raw api_endpoint)/docs` must print 404, and a call without the key to `/documents` must print 401. The first call after idle is slow (cold start, 46.5-61.8 s measured once the image is cached); `RAG_PRELOAD=1` loads the search model at start-up.
8. **GitHub:** set repository variable `AWS_DEPLOY_ROLE_ARN` to `terraform output deploy_role_arn` (Settings, Secrets and variables, Actions, Variables). It is the only value the workflow needs; no AWS keys and no account id are stored in the repo. The role exists only after you apply with `-var github_repo=owner/name`. On this deployment the role and the variable are not set.

Note: after step 5, Terraform ignores the image and the alias versions (the pipeline owns them), so `terraform apply` never undoes a release.

## Release

The workflow runs only by hand (Actions, deploy, Run workflow); the push trigger is not switched on, and it has not been run. Switching it on needs the GitHub OIDC role (Terraform variable `github_repo`) and `AWS_DEPLOY_ROLE_ARN`. It runs ruff, tests and the replay gate, builds the image, pushes it tagged with the commit SHA, publishes a version, checks `/health` through `staging`, sends 10% of `live` traffic to the new version for 5 minutes while watching the errors alarm, then moves 100%. If anything fails, `live` goes back to the old version. The canary only means something if traffic reaches `live` during those 5 minutes.

## Roll back (one command)

```
aws lambda update-alias --function-name docs-rag-assistant --name live --function-version <previous number> --routing-config 'AdditionalVersionWeights={}'
```
List versions with `aws lambda list-versions-by-function --function-name docs-rag-assistant --query 'Versions[].Version'`. ECR keeps only the 3 newest images, so roll back within the last 3 releases.

## Pause everything

- Stop public access: `aws apigatewayv2 delete-stage --api-id <id from terraform output> --stage-name '$default'` (Terraform recreates it on the next apply), or
- `aws lambda put-function-concurrency --function-name docs-rag-assistant --reserved-concurrent-executions 0` throttles **all** calls to the function, the pipeline's staging check included. Undo with `delete-function-concurrency`. This is the same setting the circuit breaker uses (tested, see Circuit breaker).

## Search model size (`RAG_EMBED_PRECISION`, `RAG_PRELOAD`)

The search model in float32 does not fit a 3,008 MB function: on Lambda, `Max Memory Used` reached 3,002 of 3,008 MB and the call timed out. With `RAG_EMBED_PRECISION=bfloat16` (half precision) the peak `Max Memory Used` was about 1.93 GB (1,926-1,939 MB over 30 calls) and page recall@10 on the 48 development questions is 0.812 for both precisions. `int8` was tried and rejected (recall 0.646). The index was built with float32, so only queries change. `RAG_PRELOAD=1` loads the model and runs one dummy query at start-up, so a warm-up call leaves the function ready. Both are off by default (float32, lazy load); the Lambda stack sets them.

## Cost

All prices below are list prices that were **not re-checked** against the AWS pricing pages; read them as estimates.

| Item | Number | Status |
|---|---|---|
| Account credit | $100, Free plan | checked |
| Lambda memory limit / concurrency | 3,008 MB / 10 | checked |
| Lambda peak memory (bfloat16) | about 1.93 GB (CloudWatch Max Memory Used, 30 calls) | measured |
| Warm answer through the gateway | 8.9-17.3 s over 12 demo questions | measured |
| Cold start | 46.5-61.8 s once the image is cached; over 120 s the first time | measured |
| Image size | 1.75 GB compressed per image | measured |
| Lambda price | about $0.0000166667 per GB-second plus $0.20 per million calls | list price, not re-checked |
| ECR storage | about $0.10 per GB-month; 3 images kept is up to about 5.3 GB, about $0.53 a month (shared layers may be stored once, so less) | estimate at list price |
| CloudWatch logs, 7 days, alarms | cents per month at low traffic | estimate |
| Qdrant Cloud free cluster, Anthropic calls | not AWS; the app's daily cap is $1 per instance | not re-checked |
| Budget alert | $10 a month, e-mails at 50% and 100% | set in Terraform, active only with `alarm_email` |

Idle cost is mostly ECR storage; there is no always-on server.

### Worst-case monthly cost under the throttle

List prices, not re-checked: Lambda $0.0000166667 per GB-second and $0.20 per million requests; API Gateway HTTP API $1.00 per million requests. 30-day month, memory 3,008 MB = 2.9375 GB, function timeout 120 s.

- API Gateway: throttle 1 request per second x 86,400 x 30 = 2,592,000 requests, about $2.59.
- Every request runs the full 120 s: 2.9375 GB x 120 s = 352.5 GB-s, about $0.0059 per request (the gateway gave up at 30 s, but the function keeps running). At 1 request per second that would be 120 running at once, so the account limit of 10 is what binds, and the ceiling is set by that limit, not by the throttle: 10 x 2.9375 GB x 2,592,000 s = 76.14 million GB-s x $0.0000166667 = about **$1,269**. (Extra calls are refused with 429 by Lambda and not billed for run time.) Lambda requests (10 per 120 s, about 216,000 a month) add $0.04.
- **Worst case with no breaker about $1,272 a month**, far over the $100 credit. Reaching a long run needs a valid key (the model call is made only after the key check), so this is the leaked-key case. The **circuit breaker** is what caps it.
- **With the breaker:** 10 busy instances cost 10 x 2.9375 GB x 3,600 s = 105,750 GB-s = about $1.76 an hour. The compute-hour alarm (summed `Duration` over 3,600,000 ms, one hour of compute, in 1 hour) is crossed well inside the first hour at 10 busy instances, and Lambda reports `Duration` only when a call ends (up to 120 s later), so the alarm check and the breaker add minutes: expect roughly **$2 to $5** before calls are throttled (estimate, the cost side was not tested; the trip itself was tested).
- **Realistic flood of wrong keys:** each request is a 401 in milliseconds, but it still runs the function (the key check is in the app). At 1 per second all month, 2.592 million x 2.9375 GB x 0.05 to 0.1 s = 0.38 to 0.76 million GB-s = $6.3 to $12.7, plus $2.59 API and $0.52 Lambda requests: about **$9 to $16 a month** (cold starts and 429s not counted). The 4xx alarm (over 300 in 5 minutes) fires within minutes of such a flood and e-mails the owner; the throttle's 429s count as 4xx too. It does not trip the breaker.

## Circuit breaker

**Plain statement about money:** this account is on the AWS Free plan. When the credit runs out the account is suspended rather than charged (AWS Free Tier FAQ, read on 21 Nov 2026). So the realistic worst outcome of a leaked key is losing the credit and the demo going down, not a bill. The breaker protects the credit.

**What trips it.** Two alarms send a message to the Amazon SNS topic `docs-rag-breaker` (and also e-mail the owner):
- `docs-rag-assistant-invocations`: more than 600 calls in 1 hour (`infra/alarms.tf`).
- `docs-rag-assistant-compute-hour`: summed run time over 3,600,000 ms (one hour of compute) in 1 hour (`infra/breaker.tf`).

The other four alarms (errors, gateway latency p99, throttles, 4xx flood) only e-mail. p99 is the 99th percentile.

**What it does.** The topic runs the function `docs-rag-assistant-breaker` (`infra/breaker/handler.py`), which logs the alarm name and calls `lambda:PutFunctionConcurrency` with `ReservedConcurrentExecutions=0` on `docs-rag-assistant` only (its role allows that one action on that one function, plus its own logs). Every call to the app is then throttled until a human removes the setting. The deploy pipeline's staging check fails while it is set.

**Tested on the deployed stack (21 Nov 2026).** A test message to the breaker topic tripped it: reserved concurrency became 0 and the public address answered HTTP 503. After `aws lambda delete-function-concurrency` (below) it answered HTTP 200 again. The account limit is 10 and AWS requires 10 unreserved; reserving 0 takes nothing from the pool, so the write is accepted.

**Reset** (after finding out why it tripped, and rotating the service key if it leaked):
```
aws lambda delete-function-concurrency --function-name docs-rag-assistant
```

**Repeat the test.** This really stops the app for a minute, so do it when nobody is using it:
```
aws sns publish --topic-arn $(cd infra && terraform output -raw breaker_topic_arn) --message '{"AlarmName":"manual-test"}'
aws logs tail /aws/lambda/docs-rag-assistant-breaker --since 5m
aws lambda get-function-concurrency --function-name docs-rag-assistant   # expect 0
aws lambda delete-function-concurrency --function-name docs-rag-assistant
```

## Rotate the access code

If the access code leaks (for example, it was pasted into a chat), replace it:

1. Store a new random value: `python3 -c "import secrets; print(secrets.token_urlsafe(24), end='')" | aws ssm put-parameter --name /docs-rag/service_api_key --type SecureString --value file:///dev/stdin --overwrite`
2. Make fresh copies read it: `terraform apply ... -var secrets_version=<new value>` (publishes a new version), then point the `staging` and `live` aliases at that version.
3. Read the new code in your own terminal only: `aws ssm get-parameter --name /docs-rag/service_api_key --with-decryption --query Parameter.Value --output text`.

The old code stops working once the new version serves traffic.
