# Architecture

This page explains how the system is put together, in plain words, with five diagrams: the whole
system, one request, a release, the evaluation, and ingestion. Numbers and results are in the
[README](../README.md) and [evaluation.md](evaluation.md). The AWS steps are in
[deploy_aws.md](deploy_aws.md).

Terms used here:

- **Retrieval-augmented generation (RAG):** search your documents first, then give a language
  model only the passages that were found.
- **Lambda:** Amazon Web Services (AWS) runs your code on demand and charges per use; nothing runs between requests.
- **API Gateway:** AWS's front door for web requests; it can limit how many get through.
- **Alarm:** a rule on a metric (for example "errors above 3 in 5 minutes") that sends a message.
- **Amazon Simple Notification Service (SNS):** AWS's message service; here it carries alarm e-mails and the breaker's trigger.
- **Amazon Elastic Container Registry (ECR):** AWS's store for container images.
- **Continuous integration (CI):** checks that run automatically on every push.
- **Alias:** a movable name (`live`, `staging`) that points at one numbered version of the function.

## What the system does

A visitor asks a question about the Securities and Exchange Commission (SEC) filings. The service searches an index of the filings,
asks a Claude model to plan extra searches and to answer in a fixed format (each fact with a
quote, then a calculation, then the answer, then a flag saying whether the filings hold the
answer), and then checks in code that every quote really appears on the page it cites. If a
quote is not found, or the model says the filings do not hold the answer, the service refuses.

## 1. System architecture

```mermaid
flowchart LR
  V[Visitor browser] --> G[API Gateway HTTP API<br/>throttle 1 per s, burst 3]
  subgraph AWS[AWS, Sydney]
    G --> L[Lambda container<br/>FastAPI<br/>access code check<br/>rate and spend caps<br/>search model bfloat16<br/>citation check]
    PS[Parameter Store<br/>3 secrets] --> L
    L --> CW[CloudWatch<br/>logs and metrics]
    CW --> AL[Alarms]
    AL --> SNS[SNS e-mail<br/>to the owner]
    AL -->|invocations and<br/>compute-hour alarms| BT[Breaker topic]
    BT --> BF[Breaker function]
    BF -->|reserved concurrency 0| L
    EB[EventBridge Scheduler<br/>every 5 min] -->|GET /health<br/>live alias| L
    BU[AWS Budgets<br/>10 USD a month] --> SNS
    ECR[ECR image<br/>immutable tags] --> VER[Lambda versions<br/>aliases live, staging]
    VER --> L
  end
  L --> Q[(Qdrant Cloud<br/>search index)]
  L --> C[Claude API<br/>Haiku 5.5]
  GH[GitHub Actions] --> ECR
```

How the parts fit:

- **Front door.** All traffic enters through API Gateway, which refuses anything above 1 request
  a second (burst 3). The function itself has no public address, so the throttle cannot be
  bypassed.
- **The function.** One Lambda container runs the FastAPI app. It checks the access code, applies
  a per-key rate limit and a daily spend cap, embeds the question with a small search model
  (Qwen3-Embedding-0.6B in bfloat16 on the CPU), searches, calls Claude, and checks the citations.
- **Search index.** The 35,691 passages live in a free Qdrant Cloud cluster, copied once from the
  laptop index. The function sends it the question's embedding and gets passages back.
- **Secrets.** Three secrets sit in AWS Parameter Store as encrypted values and are read when the
  function starts. They are not in the code, the image or the logs.
- **Watching.** Each request writes a log line (trace id, outcome, time per stage, tokens, cost;
  never the question text) and metrics. Alarms e-mail the owner: errors, slow gateway responses
  (99th percentile (p99) above 25 s for 15 minutes), throttles, more than 600 invocations in an hour, a flood of
  4xx replies, and one hour of compute used in an hour.
- **Circuit breaker.** If the invocations alarm (more than 600 calls in an hour) or the
  compute-hour alarm (one hour of compute in an hour) fires, a message goes to a separate topic;
  a small function sets the app's reserved concurrency to 0, so no new request can run (replies
  are HTTP 503). It was tested once on the deployed stack. Resetting is one command (see the
  runbook).
- **Budget.** AWS Budgets watches a $10 monthly limit and counts usage before credits are
  applied, because with credits netted out the cost would show as $0 and never alert.
- **Keep warm.** EventBridge Scheduler calls the Lambda function's `live` alias directly (not the
  gateway) with a `/health` event every 5 minutes, so one copy stays loaded; a cold start takes
  46-62 s once the image is cached. The function timeout is 120 s so that start-up can finish;
  the gateway stops waiting at 30 s.
- **Releases.** GitHub Actions builds the image and pushes it to ECR; Lambda versions and the
  `live` and `staging` aliases let a release be tried and rolled back (diagram 3).
- **Everything is Terraform.** Its state is kept in a versioned, encrypted S3 bucket with a lock
  file, so two people cannot change the stack at once.

The Gradio chat page is switched off on AWS, and so are `/docs` and `/openapi.json`: fewer
public pages means less to attack and less to load into a 3,008 MB function. The hosted service
has one small demo page at `/` instead; the page holds no key and asks the visitor for the access code.

## 2. Request flow

```mermaid
sequenceDiagram
  participant U as Visitor
  participant P as Demo page
  participant G as API Gateway
  participant F as Lambda function
  participant Q as Qdrant Cloud
  participant C as Claude API
  U->>P: type access code and question
  P->>G: POST /chat
  G->>F: forward if under the throttle
  F->>F: check access code, 401 if wrong
  F->>F: check rate limit (429 if over) and daily spend cap (503 if reached)
  F->>F: embed the question
  F->>Q: search top 10 passages
  Q-->>F: passages with pages
  F->>C: plan step, which extra figures to search
  C-->>F: extra search queries
  F->>Q: extra searches
  Q-->>F: more passages
  F->>C: answer step
  C-->>F: facts with quotes, calculation, answer, answerable flag
  F->>F: check every quote against its source passage
  F->>F: refuse if a quote is missing or answerable is false
  F->>F: log the request without the question text, update metrics
  F-->>P: answer and citations
  P-->>U: show answer with page citations
```

The two Claude calls are the plan step and the answer step. The code between them, not the
model, decides what is shown: a citation is only displayed if its quote was found in the cited
passage.

## 3. Release flow

```mermaid
flowchart TD
  A[Push to GitHub] --> B[CI: lint, unit tests,<br/>replay quality gate on a small fixture,<br/>Docker build]
  B --> C[Manual deploy workflow]
  C --> D[Build Lambda image<br/>with the pinned model]
  D --> E[Push to ECR<br/>immutable tag = commit SHA]
  E --> F[Publish a Lambda version]
  F --> G[Move staging alias to it]
  G --> H{Staging health check<br/>search index reachable?}
  H -- no --> RB[Live stays on the<br/>previous version]
  H -- yes --> I[Live gets 10 percent<br/>for 5 minutes]
  I --> J{Errors alarm<br/>stays quiet?}
  J -- no --> RB
  J -- yes --> K[Live gets 100 percent]
```

The release steps are written in `.github/workflows/deploy.yml`. They have not been run: the
workflow is manual-trigger only and no GitHub deploy role exists. The stack was deployed by hand
with Terraform.

## 4. Evaluation flow

```mermaid
flowchart TD
  A[Pre-registered spec] --> B[Reproduce v1<br/>three local runs]
  B --> C[10-question pilot<br/>per model]
  C --> D[Development rehearsal<br/>twice per model]
  D --> E[Grading control:<br/>code-first vs judge-only,<br/>and judge agreement]
  E --> F{Stop rule:<br/>kappa below 0.7?}
  F -->|yes, 0.62| G[Third judge added,<br/>majority of three fixed<br/>before test]
  F -->|no| H
  G --> H[Code frozen by hash]
  H --> I[Test runs: timed, repeats,<br/>own filing, hidden filings,<br/>gold pages by batch]
  I --> J[Three judges grade<br/>every answer]
  J --> K[Results]
```

Detail and the tables: [evaluation.md](evaluation.md).

## 5. Ingestion flow

```mermaid
flowchart LR
  A[PDF filings] --> B[Docling parse]
  B --> C[Chunks]
  C --> D[Embed on GPU]
  D --> E[(Local Qdrant)]
  E --> F[Copied once to<br/>Qdrant Cloud]
```

Filings are parsed with Docling (tables and page numbers kept), cut into chunks of about 512
tokens, embedded on the laptop GPU and stored in a local Qdrant. The hosted index was then
copied from it once; 5 of 5 test searches returned identical top-10 results from both indexes.
Ingestion is not part of the hosted service: `/ingest` is off.

## The two profiles

| | Local profile (default) | Hosted profile (AWS) |
|---|---|---|
| Search model | Qwen3-Embedding-0.6B, float32, GPU | same model, bfloat16, CPU |
| Reranker | Qwen3-Reranker-0.6B, top 50 to top 5 | none |
| Passages used | top 5 reranked, about 4,000 tokens | top 10, 5,000-token budget |
| Answering model | Gemma 4 26B (4-bit) on vLLM | Claude Haiku 5.5 |
| Needs a GPU | yes (24 GB) | no |

The hosted profile's end-to-end accuracy on the 102 test questions has not been measured.
