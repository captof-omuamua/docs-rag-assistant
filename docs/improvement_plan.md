# Improvement plan

Status (2026-10-29): steps 0 and 1 done. Test went from 54.9% to 61.8% (all filings) and
66.7% (own filing); the gold-page ceiling for Gemma 4 is 71.6%. Next: step 2, then step 3.

Rules: every change is judged on the 48 dev questions only. Test is run once, at the end, and
every configuration's test result is reported (including today's 54.9%).

## What is a fair target?

| Level | Who | Correct | Fair for a local 4B-active model? |
|---|---|---|---|
| Single-pass RAG, 2024–25 | GPT-4o, FinSage, Unstructured | 47–57% | Yes: **reached** (54.9%) |
| Gold page handed to the model | GPT-4-Turbo (2023 paper) | 85% | Upper bound for that model |
| Agentic search, 2026 | Frontier API models, many tool calls (partly vendor-reported) | 84–93% | No |

Even GPT-4-Turbo with the exact gold page scored 85%, so 87–93% needs frontier models plus
agentic search. 75–80% may be reachable; step 0 tells us whether locally or only with a
frontier model on the hard questions.

## Steps

0. **Gold-page diagnostic** (`scripts/run_oracle.sh` → `reports/oracle.md`). Gemma gets the gold
   pages, with the same 5-passage budget. Its score C is the ceiling for this model:
   - C well above 55% → retrieval is the gap → step 1 first.
   - C around 55–65% → the model is the gap → steps 2 and 3.
1. **Find the missing figures** (retrieval).
   - Re-search loop: when the model says a figure is missing ("total assets 2017"), search the
     same filing for each one, add the best chunks, ask again (max 2 rounds). Targets ~10 of
     the 18 test refusals.
   - Whole statements: add the neighbouring chunks of a table, so a balance sheet arrives whole.
   - More room: fp8 KV cache in vLLM (~2x context) to pass 8–10 chunks instead of 5.
2. **Reason better** (model).
   - Thinking mode on for numeric questions (vLLM reasoning parser), A/B on dev.
   - Check the arithmetic in code: re-compute the model's `calculation` with Python.
3. **Cascade for the last stretch** (the route to 75–80%). Local model first; send refused,
   unverified or low-confidence questions to a frontier API model; log cost per 1,000
   questions. Same small-to-large idea as visual-product-tagging.
4. **Final**: run test once with the chosen setup; update README tables and the ADR.
