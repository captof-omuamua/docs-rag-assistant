# Dev log: answer-step iterations (dev split only)

Every change below was judged on the 48 dev questions with all 84 filings in one index. The
102 test questions were run once, after the last change.

| Version | Change | Answered | Refused: model said unanswerable | Refused: quote not found | Number-check correct |
|---|---|---|---|---|---|
| v1 | `{answerable, answer, citations}`; "refuse if sources lack what is needed" | 21 | 20 | 6 | 4 |
| v2 | Prompt: "compute ratios from figures in the sources"; looser quote check (numbers must match, 80% of words) | 26 | 21 | 1 | 7 |
| v3 | Schema starts with free-text `working` so the model reasons before deciding | 25 | 9 | 14 | 5 |
| v4 | Citations parsed from `[n]` lines inside `working` | 20 | 13 | 15 | 8 |
| v5 | `facts: [{source, quote}]` first, then `calculation`, `answer`, `answerable` | **36** | 12 | **0** | **10** |

What each step taught:

- **v1:** the first schema field was `answerable`, so the model decided before looking at the
  figures. It refused ratio questions because the ratio itself isn't printed in the filing.
- **v3:** reasoning first cut false refusals (21 → 9), but the model then wrote its sources
  inside `working` and left `citations` empty.
- **v4:** a free-text field was the wrong shape: the model kept trying to start a JSON list
  inside the string (`":["`).
- **v5:** giving it the list it wanted (`facts` as an array, first) fixed both problems.

Other fixes found along the way:

- vLLM structured output let Gemma 4 emit blank lines until `max_tokens` when it wanted to stop
  early; fixed with `--structured-outputs-config '{"backend": "xgrammar",
  "disable_any_whitespace": true}'`.
- The Qwen3 reranker built a (batch × tokens × 150k vocab) logits tensor; `logits_to_keep=1`
  cut ~1.5 GB, which made it fit next to vLLM on 24 GB.
- Qwen3.5-27B GPTQ does not load on 24 GB, so the judges are Qwen3-VL-8B and Qwen3.5-4B.

## Retrieval: search per figure (dev, after the gold-page diagnostic)

The gold-page diagnostic (`reports/oracle.md`) showed Gemma reaches 75.0% on dev when given the
gold pages, against 47.9% with our retrieval, so retrieval was the main gap.

| Strategy (dev, 48 questions) | Correct | Wrong | Refused | p50 s |
|---|---|---|---|---|
| single: one search | 45.8% | 29.2% | 25.0% | 2.6 |
| plan: + one search per figure the LLM says it needs | 54.2% | 35.4% | 10.4% | 4.1 |
| plan+retry: + one more search for a figure still missing | **58.3%** | 31.2% | 10.4% | 4.1 |
| plan+retry, company hidden (should refuse) | – | 2.1% | 97.9% refused | 5.3 |

plan+retry was chosen and run once on test: 61.8% (all filings), 66.7% (own filing), 98.0%
refusals with the company hidden.
