# ADR-0002 (architecture decision record): Optional API answering profile and a production layer

**Status:** Accepted (21 Nov 2026)
**Date:** 2026-11-21
**Deciders:** Sisir Kausthubh

## Context

ADR-0001 built a local document assistant: search, a local 4-bit Gemma 4 26B as the answering
model, cited answers and refusals, measured on FinanceBench. Three facts from that work drive
this decision:

- The gold-page diagnostic gave the local model a ceiling of 71.6% on test, so a stronger
  answering model is the lever left (docs/improvement_plan.md, step 3).
- The service runs from a Python environment on one laptop. It has no container, no
  monitoring, and no check that blocks a change that makes answers worse.
- The code path for a hosted model existed but had never run: it sent settings that current
  Claude models reject (a fixed temperature and a forced tool call).

Constraints: Python only, open licences, the local profile stays the default and keeps its
measured behaviour, every number is reported with speed, accuracy and cost together, and the
API key never appears in code, logs, images or build checks.

## Decision

1. **Add an optional "API profile".** The answering model becomes a setting: local (default)
   or a Claude model through the Anthropic API. Search, prompts, the answer format, the
   passage budget and the citation check are shared by both profiles.
2. **Add a production layer** around the service: start-up and request rules, a request log
   and metrics, a quality gate, safety tests, a load test and a CPU container.
3. **Score the CPU container as its own system.** It searches without the reranker, so its
   accuracy is reported in its own row, never borrowed from the laptop row.

## Options Considered

### Option A: Stay local only (ADR-0001 as it is)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low: nothing new |
| Cost | No API spend; needs a 24 GB GPU to serve |
| Scalability | One laptop; cannot be hosted without a GPU |
| Team familiarity | High |

**Pros:** simplest; documents never leave the machine.
**Cons:** accuracy is capped by the local model; no path to a hosted service; the unfinished
API code stays untested.

### Option B: Optional API profile plus a production layer (chosen)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Medium: one more provider path, plus operations code |
| Cost | Pay per answer for the API profile; measured and capped |
| Scalability | The API profile needs no GPU for answering, so a CPU container can serve it |
| Team familiarity | Medium: new API features and monitoring tools |

**Pros:** the two profiles are compared on the same questions; the local default is unchanged;
the service gains the checks a real deployment needs.
**Cons:** two profiles to keep working; documents are sent to a third party in the API
profile; results depend on model versions that change over time.

### Option C: Replace the local model with the API

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low to medium |
| Cost | Every answer is paid for |
| Scalability | Good |
| Team familiarity | Medium |

**Pros:** one code path.
**Cons:** loses the offline, no-data-leaves-the-machine profile and the cost comparison,
which is the point of the measurement.

## Trade-off Analysis

- **Same pipeline, not a tuned one.** The API profile reuses the v1 prompts and budget
  unchanged, with one effort level pinned for every Claude model. This under-uses the larger
  context of the hosted models, but it keeps the comparison about the model, and the 48
  development questions are too few to tune on honestly.
- **Fixed-format output instead of a forced tool call.** Current models reject forced tool
  calls. The API's structured output takes the same JSON schema the local model already uses.
- **Our own citation check instead of the API's citation feature.** The API feature cannot be
  combined with structured output, and one checker in code covers every provider the same way.
- **Batch and caching only where they fit.** Batch (half price, no timing) is used for
  single-shot runs. Prompt caching needs a shared prefix longer than the instructions here,
  so the main loop does not use it and the prompt is not padded to force it.
- **No automatic fallback between models during evaluation,** so every answer is attributed
  to the model that was asked.
- **Two gates, because each catches a different fault.** A replay gate re-runs recorded
  searches and model replies through the real code for free: it catches code regressions. A
  changed prompt has no recording, so only a small live gate can catch prompt or model changes.
- **Monitoring without storing questions.** The request log keeps lengths, timings, tokens,
  cost and outcomes, not the question text or the key.

## Consequences

- Easier: comparing answering models, hosting without a GPU, seeing cost and latency per
  request, and stopping a bad change before release.
- Harder: two profiles and more configuration to maintain; API results must be dated and
  re-measured when model versions change.
- Open questions, not decided here: the hosting choice and where the key is held; whether the
  larger context of hosted models should be used (more passages, or whole filings); routing
  between the local and hosted models, which needs a signal that predicts wrong answers (none of
  the saved v1 signals does).

## Outcome (21 Nov 2026)

**Measured results** (102 FinanceBench test questions, all filings, majority of three judges;
full tables in [docs/evaluation.md](../evaluation.md)):

| Answering model | Correct | Median s | $ per 1,000 answers |
|---|---|---|---|
| Local Gemma 4 26B (laptop GPU) | 64.7% | 3.8 | electricity only (498.8 J per answer, measured on the 48 development questions) |
| Claude Haiku 5.5 | 81.4% | 6.2 | $0.90 |
| Claude Sonnet 5.5 | 85.3% | 7.5 | $15.70 |
| Claude Opus 5.5 | 91.2% | 9.8 | $33.30 |

The more accurate the model, the slower and dearer. Routing rules computed from saved answers did
not change that picture: local first with Sonnet on refusals gives 72.5% at $2.04; local plus Haiku
with Opus on disagreement gives 84.3% at $17.48.

**Hosted model.** The pre-registered rule (cheapest within 3 points of the best) would have
picked Opus. The owner chose Haiku for cost, accepting 9.8 points less accuracy for a price 37
times lower.

**Hosting choice: Amazon Web Services (AWS) Lambda container behind API Gateway (Sydney).**

- *Why Lambda:* nothing runs between requests, so a demo with a few requests a day costs about
  nothing (inside the monthly free allowance, an estimate), and a Lambda container can hold the
  CPU profile. The account's function memory limit is 3,008 MB, so the search model runs in
  bfloat16 (half precision): on Lambda the peak `Max Memory Used` was about 1.93 GB, while
  float32 hit 3,002 of 3,008 MB and timed out; page recall@10 on the 48 development questions is
  0.812 for both. The service is throttled to 1 request a second at the gateway and has a
  circuit breaker.
- *Why not App Runner:* it is not offered for this account type (its list price for 1 vCPU and
  4 GB kept ready is about $20.44 a month).
- *Why not a container kept running (for example on Fargate):* about $42.50 a month plus a load
  balancer (list-price estimates, not re-checked), against about $0 at demo traffic; a cold start
  of 46-62 s once the image is cached is handled by a 5-minute keep-warm call.
- *Cost of the choice:* warm answers on AWS took 8.9-17.3 s over 12 demo questions (about 1.4-2.8
  times the laptop's 6.2 s median on the test set) because search runs on about 1.7 virtual CPUs and the request crosses
  Sydney, Seoul (the Qdrant Cloud index) and the Claude API.

**Production layer, as built.** Access code (401 without), rate and daily spend caps, a request
log with no question text, metrics, six CloudWatch alarms e-mailed to the owner, a cost circuit
breaker (tripped by the invocations or compute-hour alarm; tested once: tripped gives 503, reset gives 200), a $10 monthly budget counting usage
before credits, Terraform for everything, and a release workflow (staging check, 10% canary,
roll back).

**Action items**

1. [x] Reproduce v1 on a clean copy of the committed code, with energy per answer measured.
2. [x] Make the API path work with structured output, typed errors and a per-call cost log.
3. [x] Run the pre-registered comparison; report every test result once.
4. [x] Add service rules, request log, metrics, gates, safety tests, load test, container.
5. [ ] Score the hosted (CPU search, no reranker) profile on the 102 test questions: not done.
6. [x] Fill in the results table in the README; decide on hosting.
7. [ ] Run the deploy workflow: not done (no GitHub deploy role; manual trigger only).
8. [ ] Defence against hidden-instruction attacks (Haiku 3 of 50, Sonnet 23, Opus 6, local 31): not built.
