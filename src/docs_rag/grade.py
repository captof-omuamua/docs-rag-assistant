"""Grade an answer against the FinanceBench gold answer.

Step 1 (code): if a number in the answer matches a gold number within 1% — allowing the
dataset's known % vs ratio mix-up (x100) and millions vs billions (x1000) — it's correct.
Step 2 (LLM judge): only when step 1 can't confirm it, a different LLM decides
correct / incorrect, using the FinanceBench paper's rubric.
Refusals are graded "refused" without either step.
"""

from docs_rag.metrics import numbers

SCALES = (1, 100, 0.01, 1000, 0.001)

JUDGE_SYSTEM = """You grade answers to financial questions against a gold answer.
Say "correct" if the candidate answer reaches the same conclusion and any key figures match
the gold answer (small rounding or unit differences are fine). Extra correct detail is fine.
Say "incorrect" if a key figure or the conclusion differs, or the answer is evasive."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "incorrect"]},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}


def numeric_match(pred: str, gold: str, tol: float = 0.01) -> bool:
    # Only short, figure-style gold answers ("$1577.00", "12.5%"). Longer explanations can
    # share a stray number with a wrong answer, so they go to the judge instead.
    if len(gold) > 40:
        return False
    gold_nums = {g for g in numbers(gold) if g != 0 and not (g.is_integer() and 1990 <= g <= 2030)}
    for p in numbers(pred):
        for g in gold_nums:
            if any(abs(p * s - g) <= tol * abs(g) for s in SCALES):
                return True
    return False


def judge_prompt(question: str, gold: str, pred: str) -> str:
    return f"Question: {question}\n\nGold answer: {gold}\n\nCandidate answer: {pred}"
