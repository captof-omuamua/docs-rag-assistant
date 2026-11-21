"""Answer every question in a split and save the predictions (grading is a separate step).

Runs with threshold 0 so gate 1 never fires; each row keeps the top reranker score, so any
threshold can be applied afterwards without re-running the LLM.

  --scope shared        search all 84 filings
  --scope single        search only the question's filing (the paper's "single vector store")
  --unanswerable        hide every filing of the question's company: the right move is to refuse
  --timed               timing run: one question at a time, SDK retries off
  --workers N           answer N questions at a time (untimed runs only)

Example: python scripts/eval_answers.py --split dev --scope shared --provider anthropic \
             --model claude-haiku-5-5 --limit 10
Output:  outputs/answers_v2/<run>.jsonl  (v1 results in outputs/answers/ are never touched)
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient

from docs_rag import answer as answer_mod
from docs_rag.answer import answer, generate
from docs_rag.config import ROOT, settings
from docs_rag.financebench import load_questions
from docs_rag.llm import set_context

try:
    from docs_rag.llm import LLMFatal  # auth, billing or wrong model id: stop the whole run
except ImportError:  # llm.py without LLMFatal: a class nothing raises

    class LLMFatal(Exception):
        pass


from docs_rag.provenance import code_hash
from docs_rag.retrieve import gold_hits, rerank

MODEL_SHORT = {
    "claude-haiku-5-5": "haiku55",
    "claude-sonnet-5-5": "sonnet55",
    "claude-opus-5-5": "opus55",
}
DEFAULT_OUT_DIR = ROOT / "outputs" / "answers_v2"
# Error kinds that say nothing about the model: a re-run should ask the question again.
INFRA_KINDS = {"bad_request", "rate_limit", "api_error", "connection"}
MAX_INFRA_IN_A_ROW = 5
EXIT_INFRA, EXIT_FATAL = 6, 7


def run_name(
    split, scope, mode, reranker, provider, model, unanswerable=False, oracle=False,
    strategy="single",
) -> str:  # fmt: skip
    """Claude runs: <split>_<scope>[_unans]_<model>, or <split>_oracle_<model> for gold pages.

    Other providers: the v1 name. The strategy is not in the Claude name; it is stored in
    every row and checked on resume (see check_resume).
    """
    if provider == "anthropic":
        short = MODEL_SHORT.get(model, model)
        if oracle:
            return f"{split}_oracle_{short}"
        return f"{split}_{scope}{'_unans' if unanswerable else ''}_{short}"
    return (
        f"{split}_{scope}_{mode}_{reranker.split('/')[-1]}_"
        f"{model.split('/')[-1]}{'_unans' if unanswerable else ''}"
        f"{'_oracle' if oracle else ''}"
        f"{'' if strategy == 'single' else '_' + strategy.replace('+', '-')}"
    )


def pick_questions(qs: list, ids: set, limit: int | None) -> list:
    """The split's questions in file order (as v1); with a limit, the first N by sorted id."""
    chosen = [q for q in qs if q.id in ids]
    if limit:
        return sorted(chosen, key=lambda q: q.id)[:limit]
    return chosen


def is_infra_failure(row: dict) -> bool:
    """Did any call of this question fail for a service reason (not the model's answer)?

    Any error counts, whatever the final reason: a failed planning call leaves a row that was
    answered without its extra searches, which is not a fair score.
    """
    return any(k in INFRA_KINDS for k in row.get("errors", []))


def done_ids(out: Path) -> set[str]:
    """Question ids already saved in the output file (so a re-run resumes)."""
    return {json.loads(line)["id"] for line in out.open()} if out.exists() else set()


def check_resume(out: Path, strategy, model, effort, chash, timed) -> None:
    """Refuse to append to a file written with different settings (it would mix two runs)."""
    if not out.exists() or out.stat().st_size == 0:
        return
    first = json.loads(out.open().readline())
    now_all = (
        ("strategy", strategy), ("model", model), ("effort", effort),
        ("code_hash", chash), ("timed", timed),
    )  # fmt: skip
    for key, now in now_all:
        if first.get(key) != now:
            raise SystemExit(f"{out} has {key}={first.get(key)!r}, now {now!r}: use another --name")


def make_row(
    q, ans, wall: float, *, run: str, model: str, effort, unanswerable: bool, chash: str,
    strategy: str = "single", timed: bool = False,
):  # fmt: skip
    """One output row: every v1 field plus the v2 fields."""
    return {
        "id": q.id,
        "question": q.question,
        "gold": q.answer,
        "question_type": q.question_type,
        "unanswerable": unanswerable,
        "pred": ans.text,
        "refused": ans.refused,
        "reason": ans.reason,
        "top_score": round(ans.top_score, 4),
        "citations": [asdict(c) for c in ans.citations],
        "raw": ans.raw,
        "retrieved": [[h.doc_name, h.pages] for h in ans.sources],
        "plan": ans.plan,
        "cost_usd": ans.cost_usd,
        "seconds": round(ans.seconds, 2),
        # wall_s: from the start of answer_one() to the finished Answer: search, rerank, every
        # LLM call and the citation check. Not the warm-up, not the file write.
        "wall_s": round(wall, 2),
        "run": run,
        "model": model,
        "effort": effort,
        "strategy": strategy,
        "timed": timed,
        "n_calls": ans.n_calls,
        "in_tokens": ans.in_tokens,
        "out_tokens": ans.out_tokens,
        "usd": ans.cost_usd,
        "errors": ans.errors,
        "timings": ans.timings,
        "code_hash": chash,
    }


def run_oracle(client, q, a, effort):
    """Diagnostic: perfect retrieval (gold pages), same 5-passage budget."""
    timings = {}
    with answer_mod._GPU_LOCK:  # same lock as answer(): the embedder/reranker are not thread-safe
        t = time.time()
        hits = gold_hits(client, settings.collection, q.doc_name, q.gold_pages)
        timings["search"] = time.time() - t
        t = time.time()
        hits = rerank(q.question, hits, a.reranker, 5)
        timings["rerank"] = time.time() - t
    kw = {"effort": effort, "timed": a.timed} if a.provider == "anthropic" else {}
    ans = generate(q.question, hits, a.provider, a.model, **kw)
    ans.timings = {**timings, **ans.timings}
    return ans


def answer_one(client, q, a, effort):
    if a.oracle:
        return run_oracle(client, q, a, effort)
    return answer(
        q.question,
        client,
        include_docs=[q.doc_name] if a.scope == "single" and not a.unanswerable else None,
        exclude_companies=[q.company] if a.unanswerable else None,
        mode=a.mode,
        rerank_model=a.reranker,
        provider=a.provider,
        model=a.model,
        strategy=a.strategy,
        **({"effort": effort, "timed": a.timed} if a.provider == "anthropic" else {}),
    )


def warm_up(client, q, a) -> None:
    """One search + rerank, no model call, so the first timed question does not pay for loading
    the search models."""
    with answer_mod._GPU_LOCK:
        hits = answer_mod.search(
            client, settings.collection, q.question, settings.embed_model, a.mode, 5
        )
        rerank(q.question, hits, a.reranker, 5)
        answer_mod._count_tokens("warm up")


def run_questions(
    qs, out: Path, process, workers: int, log=print, skip_infra: bool = True
) -> tuple[int, int]:
    """Run process(q) -> row for every question not yet in `out`; append rows as they finish.

    skip_infra: the "not saved" rule (Claude runs only; local runs save every row, as v1).

    Returns (questions not saved, exit code). Not saved = crashed or infrastructure failure
    (a re-run asks them again). Code 6: five infrastructure failures in a row. Code 7: LLMFatal.
    After either, no new question is started.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    todo = [q for q in qs if q.id not in done]
    stop = threading.Event()
    lock = threading.Lock()  # guards the file and the counters below
    state = {"streak": 0, "code": 0}
    unsaved = 0

    def guarded(q):
        """Runs in the worker thread, so a stop takes effect before the next question starts."""
        if stop.is_set():
            return None
        try:
            row = process(q)
        except LLMFatal:  # not a per-question problem: every question would fail
            with lock:
                state["code"] = EXIT_FATAL
            stop.set()
            raise
        with lock:
            state["streak"] = state["streak"] + 1 if skip_infra and is_infra_failure(row) else 0
            if state["streak"] >= MAX_INFRA_IN_A_ROW:
                state["code"] = state["code"] or EXIT_INFRA
                stop.set()
        return row

    with out.open("a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(guarded, q): q for q in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            q = futures[fut]
            try:
                row = fut.result()
            except LLMFatal as e:
                log(f"FATAL at {q.id}: {e}. Fix the key, billing or model id, then re-run.")
                continue
            except Exception as e:  # keep going: one bad question must not stop the run
                unsaved += 1
                log(f"[{n}/{len(todo)}] {q.id} CRASHED: {type(e).__name__}: {e}")
                continue
            if row is None:  # skipped after a stop
                continue
            if skip_infra and is_infra_failure(row):
                unsaved += 1
                log(f"[{n}/{len(todo)}] {q.id} infra failure, will retry on re-run")
                continue
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
            log(f"[{n}/{len(todo)}] {q.id} {row['reason']}: {row['pred'][:80]!r}")
    if state["code"] == EXIT_INFRA:
        log(f"{MAX_INFRA_IN_A_ROW} infrastructure failures in a row: stopped.")
    code = state["code"]
    return unsaved, code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--scope", default="shared", choices=["shared", "single"])
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid"])
    ap.add_argument("--reranker", default=settings.rerank_model)
    ap.add_argument("--unanswerable", action="store_true")
    ap.add_argument("--provider", default=settings.llm_provider)
    ap.add_argument("--model", default=settings.llm_model)
    ap.add_argument("--oracle", action="store_true", help="give the LLM the gold pages")
    ap.add_argument("--strategy", default="single", choices=["single", "plan", "plan+retry"])
    ap.add_argument("--name", default=None, help="run name (default: built from the options)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--effort", default=settings.llm_effort, help="Claude effort level")
    ap.add_argument("--timed", action="store_true", help="timing run: no retries, one worker")
    ap.add_argument("--workers", type=int, default=1, help="questions answered at a time")
    ap.add_argument(
        "--limit", type=int, default=None, help="only the first N questions (by sorted id)"
    )
    a = ap.parse_args()
    if a.timed:
        a.workers = 1  # parallel questions would distort the timings

    ids = set(json.load(open(ROOT / "eval" / "splits.json"))[a.split])
    all_qs = load_questions(settings.data_dir / "financebench" / "questions.jsonl")
    qs = pick_questions(all_qs, ids, a.limit)
    name = a.name or run_name(
        a.split, a.scope, a.mode, a.reranker, a.provider, a.model, a.unanswerable, a.oracle,
        a.strategy,
    )  # fmt: skip
    out = a.out_dir / f"{name}.jsonl"
    effort = a.effort if a.provider == "anthropic" else None
    chash = code_hash()  # once per run; shared with the stage 1 freeze check
    check_resume(out, a.strategy, a.model, effort, chash, a.timed)
    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)

    def process(q):
        set_context(run=name, qid=q.id)  # tags every LLM call in the call log
        t0 = time.time()
        ans = answer_one(client, q, a, effort)
        return make_row(
            q, ans, time.time() - t0, run=name, model=a.model, effort=effort,
            unanswerable=a.unanswerable, chash=chash, strategy=a.strategy,
            timed=a.timed,
        )  # fmt: skip

    if a.timed and qs:
        warm_up(client, qs[0], a)
    unsaved, code = run_questions(qs, out, process, a.workers, skip_infra=a.provider == "anthropic")
    print(f"done -> {out}" + (f" ({unsaved} not saved, re-run to retry)" if unsaved else ""))
    raise SystemExit(code or (1 if unsaved else 0))


if __name__ == "__main__":
    main()
