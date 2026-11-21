"""The "gold pages" run as a Message Batch (half price): the LLM reads the gold pages only.

  submit: build one request per question (same prompt and settings as the live
          `eval_answers.py --oracle` run), send them as one batch, remember the batch id.
  collect: when the batch has ended, turn its results into the usual answer rows.

Examples:
  python scripts/batch_oracle.py submit --split dev --model claude-haiku-5-5 --limit 5
  python scripts/batch_oracle.py collect --run dev_oracle_haiku55
Files (outputs/answers_v2/): batches.json (one entry per batch), <run>.hits.jsonl (the pages
each question was given, needed to check the citations), <run>.jsonl (the rows).
Submit needs the search database and the GPU reranker; both commands need ANTHROPIC_API_KEY.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from docs_rag import llm
from docs_rag.answer import REFUSAL, SCHEMA, Answer, finish, prepare
from docs_rag.config import ROOT, settings
from docs_rag.financebench import load_questions
from docs_rag.llm import LLMError, build_anthropic_request, parse_anthropic_message, price_usd
from docs_rag.provenance import code_hash
from docs_rag.retrieve import Hit

# llm.log_call is public in the final llm.py; fall back to its private writer until then.
log_call = getattr(llm, "log_call", None) or llm._log

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `import eval_answers` works
from eval_answers import (  # noqa: E402
    DEFAULT_OUT_DIR,
    MODEL_SHORT,
    make_row,
    pick_questions,
)

MAX_TOKENS = 8000  # same as the live Claude answer call (thinking counts toward it)
NOT_ENDED = 3  # exit code of `collect` while the batch is still running


def oracle_run_name(split: str, model: str, limit: int | None = None) -> str:
    """Batch runs end in _batch (the live gold-page run is <split>_oracle_<model>)."""
    return f"{split}_oracle_{MODEL_SHORT.get(model, model)}_batch" + (f"_n{limit}" if limit else "")


def check_freeze(root: Path, chash: str) -> None:
    """A test-split submit needs a freeze record that matches the code as it is now."""
    path = root / "reports" / "v2" / "freeze.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: freeze the code before touching the test split")
    if json.loads(path.read_text()).get("code_hash") != chash:
        raise SystemExit("code changed since the freeze (code_hash differs): refusing to submit")


def build_request(q, hits: list[Hit], model: str, effort: str) -> dict:
    """One batch entry. custom_id is the question id, so results can be matched back."""
    system, user = prepare(q.question, hits)
    params = build_anthropic_request(system, user, SCHEMA, model, effort, MAX_TOKENS)
    return {"custom_id": q.id, "params": params}


def hits_from_json(rows: list[dict]) -> list[Hit]:
    return [Hit(**r) for r in rows]


def save_hits(path: Path, hits_by_id: dict[str, list[Hit]]) -> None:
    with path.open("w") as f:
        for qid, hits in hits_by_id.items():
            f.write(json.dumps({"id": qid, "hits": [asdict(h) for h in hits]}) + "\n")


def load_hits(path: Path) -> dict[str, list[Hit]]:
    rows = (json.loads(line) for line in path.open())
    return {r["id"]: hits_from_json(r["hits"]) for r in rows}


def load_batches(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def find_batch(batches: list[dict], run: str) -> dict:
    """The newest entry for this run name."""
    found = [b for b in batches if b["run"] == run]
    if not found:
        raise SystemExit(f"no batch for run {run!r} in batches.json")
    return found[-1]


def batch_usd(model: str, info: dict) -> float:
    """Cost at the half batch price from a usage dict (keys in, out, cache_read, cache_write)."""
    args = (info.get(k, 0) for k in ("in", "out", "cache_read", "cache_write"))
    return price_usd(model, *args, batch=True)


def failed_answer(hits: list[Hit], kind: str, info: dict | None = None, model: str = "") -> Answer:
    """A question whose request failed counts as a refusal, as in the live runs.

    A refused or cut-off answer was still generated, so its tokens are costed from `info`.
    """
    top = hits[0].score if hits else 0.0
    info = info or {}
    return Answer(
        REFUSAL, True, "llm_error", sources=hits, top_score=top, n_calls=1, errors=[kind],
        in_tokens=info.get("in", 0), out_tokens=info.get("out", 0),
        cost_usd=batch_usd(model, info),
    )  # fmt: skip


def answer_from_result(result, hits: list[Hit], model: str) -> tuple[Answer, dict]:
    """Turn one batch result entry into (Answer, call-log fields)."""
    log = {
        "model_answered": "", "stop_reason": "", "request_id": "", "error": None,
        "cache_read": 0, "cache_write": 0,
    }  # fmt: skip
    if result is None:  # the batch has no entry for this question
        log["error"] = "batch_missing"
        return failed_answer(hits, "batch_missing", model=model), log
    if result.type != "succeeded":  # errored, expired or canceled
        log["error"] = f"batch_{result.type}"
        return failed_answer(hits, log["error"], model=model), log
    try:
        data, info = parse_anthropic_message(result.message)
    except LLMError as e:  # refusal, cut-off or invalid JSON: the model did answer (and was paid)
        log |= {"error": e.kind, "request_id": e.request_id}
        return failed_answer(hits, e.kind, e.info, model), log | _info_fields(e.info)
    ans = finish(data, hits, cost_usd=batch_usd(model, info))
    ans.n_calls, ans.in_tokens, ans.out_tokens = 1, info["in"], info["out"]
    return ans, log | _info_fields(info)


def _info_fields(info: dict) -> dict:
    keys = ("model_answered", "stop_reason", "request_id", "cache_read", "cache_write")
    return {k: info[k] for k in keys if k in info}


def log_line(run, qid, model, effort, ans: Answer, fields: dict) -> dict:
    """One call-log line for a batch result (same keys as live calls, plus batch: true)."""
    return {
        "run": run, "qid": qid, "step": "answer", "provider": "anthropic", "model": model,
        "model_answered": fields["model_answered"], "effort": effort,
        "in": ans.in_tokens, "out": ans.out_tokens,
        "cache_read": fields["cache_read"], "cache_write": fields["cache_write"],
        "s": 0.0, "usd": ans.cost_usd,
        "stop_reason": fields["stop_reason"], "error": fields["error"],
        "request_id": fields["request_id"], "attempt": 1, "batch": True,
    }  # fmt: skip


def submit(a) -> None:
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    from qdrant_client import QdrantClient

    from docs_rag.retrieve import gold_hits, rerank

    if a.split == "test":  # the test split is only touched with frozen code
        check_freeze(ROOT, code_hash())
    run = oracle_run_name(a.split, a.model, a.limit)
    out_dir = a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    batches_path = out_dir / "batches.json"
    batches = load_batches(batches_path)
    if any(b["run"] == run for b in batches):  # a second submit would pay twice
        raise SystemExit(f"run {run!r} was already submitted; use collect")

    ids = set(json.load(open(ROOT / "eval" / "splits.json"))[a.split])
    qs = pick_questions(
        load_questions(settings.data_dir / "financebench" / "questions.jsonl"), ids, a.limit
    )
    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    hits_by_id = {}
    for q in qs:  # same pages as `eval_answers.py --oracle`: gold chunks, reranked to 5
        hits = gold_hits(client, settings.collection, q.doc_name, q.gold_pages)
        hits_by_id[q.id] = rerank(q.question, hits, settings.rerank_model, 5)
    requests = [
        Request(custom_id=r["custom_id"], params=MessageCreateParamsNonStreaming(**r["params"]))
        for r in (build_request(q, hits_by_id[q.id], a.model, a.effort) for q in qs)
    ]
    save_hits(out_dir / f"{run}.hits.jsonl", hits_by_id)  # before the batch, so no id is lost
    try:
        # max_retries=0: a silent retry after a dropped connection could create a second paid batch
        client = anthropic.Anthropic().with_options(max_retries=0)
        batch = client.messages.batches.create(requests=requests)
    except Exception:
        print("submit failed: run `batch_oracle.py list` first to see whether a batch was created")
        raise
    batches.append(
        {
            "run": run,
            "batch_id": batch.id,
            "model": a.model,
            "effort": a.effort,
            "split": a.split,
            "limit": a.limit,
            "code_hash": code_hash(),  # collect stamps this one on every row
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    batches_path.write_text(json.dumps(batches, indent=2))
    print(f"submitted {len(requests)} requests as {batch.id} (run {run})")


def build_rows(qs, hits_by_id, results, entry, chash, write_log) -> list[dict]:
    """One answer row per question that was submitted; one call-log line per result."""
    rows = []
    for q in (q for q in qs if q.id in hits_by_id):
        ans, fields = answer_from_result(results.get(q.id), hits_by_id[q.id], entry["model"])
        write_log(log_line(entry["run"], q.id, entry["model"], entry["effort"], ans, fields))
        rows.append(
            make_row(
                q,
                ans,
                0.0,
                run=entry["run"],
                model=entry["model"],
                effort=entry["effort"],
                unanswerable=False,
                chash=chash,
            )  # fmt: skip
        )
    return rows


def collect(a) -> None:
    import anthropic

    out_dir = a.out_dir
    entry = find_batch(load_batches(out_dir / "batches.json"), a.run)
    out = out_dir / f"{a.run}.jsonl"
    if out.exists():  # never overwrite saved results (the call log would get duplicate lines)
        raise SystemExit(f"{out} already exists: collect was done")
    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(entry["batch_id"])
    if batch.processing_status != "ended":
        print(f"batch {entry['batch_id']}: {batch.processing_status} {batch.request_counts}")
        raise SystemExit(NOT_ENDED)

    results = {r.custom_id: r.result for r in client.messages.batches.results(batch.id)}
    hits_by_id = load_hits(out_dir / f"{a.run}.hits.jsonl")
    ids = set(json.load(open(ROOT / "eval" / "splits.json"))[entry["split"]])
    qs = pick_questions(
        load_questions(settings.data_dir / "financebench" / "questions.jsonl"), ids, None
    )
    rows = build_rows(qs, hits_by_id, results, entry, entry["code_hash"], log_call)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n_bad = sum(r["reason"] == "llm_error" for r in rows)
    print(f"wrote {out} ({n_bad} failed requests counted as refusals)")


def list_batches(a) -> None:
    import anthropic

    for b in anthropic.Anthropic().messages.batches.list(limit=20):
        print(b.id, b.processing_status, b.created_at, b.request_counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--split", required=True, choices=["dev", "test"])
    s.add_argument("--model", required=True)
    s.add_argument("--effort", default=settings.llm_effort)
    s.add_argument("--limit", type=int, default=None)
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True)
    sub.add_parser("list", help="recent batches: id, status, created time, request counts")
    a = ap.parse_args()
    {"submit": submit, "collect": collect, "list": list_batches}[a.cmd](a)


if __name__ == "__main__":
    main()
