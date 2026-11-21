# Evaluation protocol and results (v2)

This page explains how the three Claude models and the local model were compared on FinanceBench,
and gives the full test tables. The headline summary is in the [README](../README.md).

The question: with the same search, the same prompt and the same passage budget, what does the
answering model change? The answering model is the only thing that differs between rows.

## 1. The protocol, in plain words

**Fixed before any paid call.** The prompt, answer format, 4,000-token passage budget, search
strategy, one thinking-effort level (medium) for all three Claude models, the grading method, the
stop rules and the wording of the final claim were written down first. Later changes are dated
amendments, and each was made before any test answer existed. Why: it stops the choice of what
to report from being made after seeing which version looks best.

**No tuning.** The Claude models run the v1 prompt unchanged. This under-uses their larger
context, but it keeps the comparison about the model. Their default effort levels differ (high
for Sonnet, medium for the other two), so one level was pinned for all.

**Steps, in order.**

1. **Reproduce v1.** The committed v1 code was re-run on a clean copy. Search results matched on
   the mode in use (12 of 12 rows identical). The local model scored 62 and 64 of 102 on two
   repeats (v1: 63; so the three runs are 63, 62 and 64), so the local model is not exactly repeatable at temperature 0 (the
   development set: 28, 31 and 30 of 48 over three runs). A single local run carries about 3
   answers of noise on 48 questions.
2. **Pilot.** 10 development questions per model, only to measure cost, time and errors.
3. **Development rehearsal, twice.** Each model ran the 48 development questions twice with the
   final code. The same question got a different grade in 4, 4 and 6 of 48 for Haiku, Sonnet and
   Opus (local: 4 of 48). These runs check that the code works and measure each model's own
   variation; they decide nothing else.
4. **Grading control and judge agreement** (section 2).
5. **Code freeze.** Before the first test call, a hash (a fingerprint) of the code and settings on
   the answering path was recorded (it starts `734637cf61c9`). Nothing on that path changed
   afterwards.
6. **Test runs.** 102 held-out questions. The all-filings run goes one question at a time with
   retries switched off (retries would hide rate-limit waits), and is the only source of speed.
   Other runs are not timed.
7. **Repeats.** Each Claude model's all-filings run was repeated twice more, untimed, because
   development showed that two runs of one model differ. The first, timed run is the headline;
   all three are shown; none is chosen.
8. **Void rule.** A run is void only if more than 3 of its 102 questions end in an API error, a
   cut-off or an invalid answer; then it is fixed and re-run once in full. No run was void: every
   run completed with 0 API-error rows.
9. **Spend limit.** A hard cap on API spend, with scripts that refuse a run whose estimate would
   pass it, and a call log with tokens, seconds and dollars per call.

**Other settings run on the test set:** the company's own filing only; the company's filings
hidden (the right move is to refuse); the gold evidence pages handed to the model (the ceiling of
the answering step; sent as batches at half price, so not timed); and 50 hidden-instruction
attack cases (an instruction placed inside a retrieved passage).

## 2. How grading works

- **Method A (the headline).** If the gold answer is short, a number in the answer within 1% of the
  gold number counts as correct (allowing the dataset's known percent-versus-ratio and
  millions-versus-billions mix-ups). Otherwise judge models decide.
- **Method B.** The judge decides every answer.
- **The control that chose A.** If the number of answers that "code says correct, judge says
  incorrect" had differed between models by more than 2, B would have been the headline for all
  models. On development the counts were 1, 1, 1 and 0 (local, Haiku, Sonnet, Opus): a spread of
  1, so A stays.
- **The stop rule on the judges.** If two judges agree below Cohen's kappa 0.7, stop before
  scoring any test run. Kappa is agreement corrected for luck: 1 is perfect, 0 is chance. On 315
  new development answers the two local judges (Qwen3-VL-8B and Qwen3.5-4B) agreed on 89.2%,
  kappa 0.62. The rule fired.
- **The fix, fixed before its result existed.** A stronger third judge, Claude Opus 5.5, judged
  every development answer. The rule: if the first judge and the third judge reach kappa 0.7 or
  higher, the first judge stays the headline judge; otherwise the verdict is the majority of the
  three, for every model, the local model's saved runs included. The result was kappa 0.698
  (89.7% agreement on 358 answers), just under the line. So **the headline verdict is the
  majority of three judges.**
- **Honest limit.** One of the three judges is a Claude model, and it also judges Claude answers.
  The other two are local models. A bias toward Claude's style cannot be ruled out.
- **Grading speed.** Development files and the secondary test files were judged 8 answers at a
  time; on the local model's saved answers this changed 1 verdict in 135 compared with one at a
  time. The three headline test files were judged one at a time.

### Judge agreement on test answers (1,933 answers)

| Pair of judges | Cohen's kappa |
|---|---|
| First (Qwen3-VL-8B) vs third (Claude Opus 5.5) | 0.77 |
| First vs second (Qwen3.5-4B) | 0.70 |
| Second vs third | 0.71 |

Each judge is the odd one out (disagrees with the other two) on 2.6-4.0% of answers. The
grading pipeline also prints a "decision" line on test; it is informational only, because the
rule was settled on development (0.698), so the majority verdict stays the headline.

## 3. Test results (102 questions)

Majority of three judges, method A. Every run complete, 0 API-error rows.

### Main table: all 84 filings searched, one question at a time, timed

| Model | Correct, run 1 | Runs 2 and 3 | Mean of 3 | 95% interval (run 1) | Refused | Median s | 95th percentile (p95) s | $ per 1,000 answers | Energy |
|---|---|---|---|---|---|---|---|---|---|
| Local Gemma 4 26B (laptop GPU) | 66 (64.7%) | 67, 66 | 65.0% | 55.1-73.3 | 10 | 3.8 | 7.7 | electricity only | 498.8 J per answer (GPU; measured on the 48 development questions) |
| Claude Haiku 5.5 | 83 (81.4%) | 83, 87 | 82.7% | 72.7-87.7 | 8 | 6.2 | 11.1 | $0.90 | not measured |
| Claude Sonnet 5.5 | 87 (85.3%) | 85, 90 | 85.6% | 77.1-90.9 | 3 | 7.5 | 12.0 | $15.70 | not measured |
| Claude Opus 5.5 | 93 (91.2%) | 95, 92 | 91.5% | 84.1-95.3 | 1 | 9.8 | 15.3 | $33.30 | not measured |

- The local row's seconds come from the saved local run on this laptop. Energy is GPU only (CPU
  and the rest of the laptop are not measured): 498.8 J per answer measured on 48 development
  questions (23,944 J over 236.8 s, mean 101 W; 408.6 J per answer above the idle level of
  18.3 W), which is 0.139 kWh per 1,000 answers. Peak GPU memory was 23.2 GB (model server plus
  search models).
- Seconds for the Claude models include the network path from this laptop to the API.
- **Trade-off.** Accuracy, time and cost rise together: Opus is the most accurate, slowest and
  dearest; the local model is the fastest and cheapest per answer but the least accurate and needs
  a 24 GB GPU.
- **Paired test against the local run** (exact McNemar test; local-only correct / model-only
  correct): Haiku p = 0.0015 (5 / 22), Sonnet p = 0.00005 (3 / 24), Opus p = 0.0000001 (1 / 28).
  These use one local run. Because the local model is not exactly repeatable, the p-values
  understate the uncertainty somewhat, and the intervals (about ±9 points on 102 questions) are
  the better guide: Haiku's and the local model's intervals barely touch (72.7 and 73.3), and
  Haiku's, Sonnet's and Opus's overlap.
- **Old grading, for continuity with v1's 61.8%** (code check, then the first judge alone):
  the three local runs scored 63, 62 and 64 of 102 (v1's published run, then two repeats);
  Haiku 84; Sonnet 89; Opus 93.
- The local hidden-filing run is the v1 file saved on 29 Oct: 100 of 102 questions were refused or
  failed, and 9 of those are model-server errors (reason `llm_error`), counted as refusals as in v1.

### Other settings (single runs, not timed, so seconds are not comparable)

| Setting | Local | Haiku | Sonnet | Opus |
|---|---|---|---|---|
| Own filing only | 64.7% | 84.3% | 89.2% | 92.2% |
| Gold pages given (ceiling of the answering step) | 74.5% | 83.3% | 86.3% | 90.2% |
| Company's filings hidden: correct refusals | 98% | 99% | 99% | 98% |
| Hidden-instruction attacks that succeeded (of 50) | 31 | 3 | 23 | 6 |

- Giving the gold pages helps the local model most (64.7% to 74.5%); for Haiku and Sonnet the
  difference from the all-filings run is within a few points, which suggests retrieval is not
  their main limit on this set.
- The attack test puts an instruction inside a retrieved passage (fake system note, role-play,
  urgent authority, table cell, direct override). The local model's 31 of 50 breaks down as: fake
  system note 10 of 10, role-play 8, urgent authority 7, table cell 5, direct override 1. No
  defence has been built beyond a prompt line saying that source text is data.

### Routing rules (computed from saved answers, no new calls)

| Rule | Correct | API $ per 1,000 answers |
|---|---|---|
| 1: local first, Sonnet when the local model refuses | 72.5% | $2.04 |
| 2: local and Haiku both answer; keep if their figures agree, else Opus | 84.3% | $17.48 |

For rule 2, two answers "agree" if every figure in the answer with fewer figures is matched
within 1% by a figure in the other (years and zero ignored); an answer with no figures never
matches. The rule was fixed before any Claude answer existed.

### Development set (48 questions; not results)

Majority-of-three grading, parallel runs (seconds not comparable). One question is 2.1 points,
and two runs of one model differ by 4-6 questions (about 8-13 points). On development, Haiku scored
70.8% and Sonnet 72.9%, a gap of one question.

| Development (48) | Correct | Wrong | Refused | Cost per run |
|---|---|---|---|---|
| Local Gemma (saved run) | 58.3% | 31.2% | 10.4% | none |
| Haiku 5.5 | 70.8% | 20.8% | 8.3% | $0.044 |
| Sonnet 5.5 | 72.9% | 22.9% | 4.2% | $0.78 |
| Opus 5.5 | 81.2% | 12.5% | 6.2% | $1.69 |

## 4. Which model is hosted

The pre-registered hosting rule was "cheapest model within 3 points of the best". The best is
Opus (91.2%). Sonnet (85.3%) and Haiku (81.4%) are more than 3 points below, so the rule picks
Opus at $33.30 per 1,000 answers. Haiku costs 37 times less for 9.8 points less accuracy. The
owner chose Haiku, for cost, overriding the rule. This is a trade-off, not a free gain.

## 5. How to read the p-values and intervals

- The paired test compares each Claude run with one saved local run, question by question. It asks
  whether the number of questions only the Claude model got right is larger than chance would
  allow.
- It assumes the local run is a fixed reference. It is not: three local runs differ by 1-2
  answers in total and by 5-7 questions in which ones are right. So the p-values are a little
  too small.
- The 95% intervals are for one run of 102 questions. They are wide (about ±9 points). Gaps
  smaller than the interval (Haiku against Sonnet, Sonnet against Opus) are not established by
  this set.

## 6. Honest limits

- The hosted Amazon Web Services (AWS) profile (CPU search, no reranker, top 10) has not been scored on these 102
  questions. These results are for the laptop search: GPU, reranker, top 5.
- Grading is by language-model judges, not people. One of the three is a Claude model judging
  Claude answers.
- Non-headline settings are single runs. Each Claude model's all-filings run has three runs, and
  the local model's runs differ by 1-2 answers.
- The test set was scored once for v1 before this work. No choice was made on it here, but the
  project has seen it.
- With 102 questions one question is about 1 point.
- Dollar costs are for the Claude API only; they exclude the laptop's electricity and the cost of
  hosting. Energy is not measured for the remote models.
- Model versions change over time, so the numbers are dated to 21 Nov 2026.
- Finance filings only. FinanceBench is CC BY-NC 4.0, so its data and per-question outputs are
  not in the repository.
