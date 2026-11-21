"""Quality gate: block a change that breaks citations, refusals, correctness, cost or speed.

Three modes:

  python scripts/gate.py --replay DIR
      No database, GPU or network. DIR holds a recording of one run (see --record). The REAL
      docs_rag.answer.answer() code runs, but search, rerank, search_more, token counting and
      chat are replaced by functions that return the recorded values. So a change to the
      answering code (prompt building, citation checking, refusal logic, the plan/retry loop)
      is exercised on every question, for free. Exits 1 on any violation.

  python scripts/gate.py --record DIR --split dev [--limit N]
      Needs the database, the search models on the GPU and the configured LLM provider.
      Runs the questions through the real pipeline and writes the recording + baseline.json.
      The recording contains licensed FinanceBench text: never commit it.

  python scripts/gate.py --live N [--update-baseline]
      Runs the first N ids of eval/gate_live_ids.json through the real pipeline and compares
      with eval/gate_baseline.json. Correctness here is a PROXY (a full grade needs the judge
      model): an answer is "kept" if numeric_match(pred, gold) is true, or if the baseline
      answer was marked correct and numeric_match(pred, baseline_pred) is true (same figure as
      the old good answer). A baseline-correct answer that is not kept is "lost".

Recording layout (DIR):
  questions.jsonl  {id, question, gold, expected: {refused, correct}}
  calls.jsonl      {id, searches: [[hit, ...], ...], token_counts: {sha1: n},
                    replies: {plan|answer|retry: {data, seconds, usd}}}
                   searches[0] = reranked top hits of the question; searches[1:] = the hits
                   returned by each search_more call, in call order.
  baseline.json    {mean_usd, p95_seconds, strategy}
"""

import argparse
import hashlib
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from docs_rag import answer as answer_mod
from docs_rag.grade import numeric_match
from docs_rag.retrieve import Hit

# Keep the real checker: a broken (patched) quote_found must not blind the gate.
REAL_QUOTE_FOUND = answer_mod.quote_found

MAX_LOST = 2  # this many lost answers (or more) fails the gate
MAX_COST_UP = 0.20
MAX_P95_UP = 0.30
ROOT = Path(__file__).resolve().parents[1]
LIVE_IDS = ROOT / "eval" / "gate_live_ids.json"
LIVE_BASELINE = ROOT / "eval" / "gate_baseline.json"


# ---------- small pure helpers ----------


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile (always an observed value)."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def hit_to_dict(h: Hit) -> dict:
    return {
        "chunk_id": h.chunk_id,
        "doc_name": h.doc_name,
        "pages": list(h.pages),
        "text": h.text,
        "context": h.context,
        "score": h.score,
    }


def hit_from_dict(d: dict) -> Hit:
    return Hit(
        d["chunk_id"],
        d["doc_name"],
        d["pages"],
        d.get("text", d["context"]),
        d["context"],
        d["score"],
    )


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def cost_speed_violations(mean_usd, p95_s, base_usd, base_p95, label="") -> list[str]:
    """Cost up more than 20% or p95 seconds up more than 30% over the baseline."""
    out = []
    if mean_usd > base_usd * (1 + MAX_COST_UP) + 1e-12:
        out.append(
            f"{label}mean cost per answer {mean_usd:.5f} USD vs baseline {base_usd:.5f} "
            f"(limit +{MAX_COST_UP:.0%})"
        )
    if p95_s > base_p95 * (1 + MAX_P95_UP) + 1e-12:
        out.append(
            f"{label}p95 seconds {p95_s:.2f} vs baseline {base_p95:.2f} (limit +{MAX_P95_UP:.0%})"
        )
    return out


# ---------- replay ----------


class ReplayMiss(Exception):
    """The pipeline asked for something the recording does not hold."""


class PromptDiverged(Exception):
    """A model call's prompt differs from the recorded one: the recorded reply no longer applies."""

    def __init__(self, qid: str, step: str):
        super().__init__(f"replay diverged at {qid}/{step}: prompt differs")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def llm_error(kind: str, info: dict, usd: float, seconds: float) -> Exception:
    """Rebuild a recorded model failure (LLMError if it exists, else a plain error)."""
    try:
        from docs_rag.llm import LLMError

        e = LLMError(kind, info=info)
    except ImportError:
        e = RuntimeError(kind)
    e.kind, e.info, e.usd, e.seconds = kind, info, usd, seconds
    return e


class Replayer:
    """Answers search/rerank/search_more/chat/_count_tokens from one question's recording."""

    def __init__(self, call: dict):
        self.qid = call["id"]
        self.searches = [[hit_from_dict(h) for h in s] for s in call["searches"]]
        self.replies = call["replies"]
        self.token_counts = call.get("token_counts", {})
        self.next_search = 1  # searches[0] is the question's own search
        self.answer_calls = 0
        self.usd = 0.0
        self.seconds = 0.0

    def search(self, *args, **kwargs):
        return self.searches[0]

    def rerank(self, query, hits, model, top_k):
        return list(hits)[:top_k]  # the recording already holds the reranked hits

    def search_more(self, *args, **kwargs):
        if self.next_search >= len(self.searches):
            raise ReplayMiss("pipeline searched more times than the recording")
        hits = self.searches[self.next_search]
        self.next_search += 1
        return list(hits)

    def count_tokens(self, text: str) -> int:
        key = text_key(text)
        if key not in self.token_counts:  # a guess here could change which passages fit
            raise ReplayMiss("token count not in the recording (the passages changed)")
        return self.token_counts[key]

    def chat(self, system, user, schema, *args, **kwargs):
        if schema == answer_mod.PLAN_SCHEMA:
            step = "plan"
        else:
            step = "answer" if self.answer_calls == 0 else "retry"
            self.answer_calls += 1
        if step not in self.replies:
            raise ReplayMiss(f"pipeline made a '{step}' call that is not in the recording")
        r = self.replies[step]
        if r.get("system_sha256") != sha(system) or r.get("user_sha256") != sha(user):
            raise PromptDiverged(self.qid, step)
        self.usd += r["usd"]
        self.seconds += r["seconds"]
        if r.get("error"):  # the recorded call failed: fail the same way
            raise llm_error(r["error"], r.get("info", {}), r["usd"], r["seconds"])
        return fake_reply(r["data"], r["usd"], r["seconds"])


def fake_reply(data: dict, usd: float, seconds: float) -> SimpleNamespace:
    """Same fields as docs_rag.llm.Reply; token counts are not recorded, so they are 0."""
    return SimpleNamespace(
        data=data,
        cost_usd=usd,
        seconds=seconds,
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
        model_answered=None,
        stop_reason=None,
        error=None,
        request_id=None,
    )


@contextmanager
def patched(**names):
    """Temporarily replace names on docs_rag.answer."""
    old = {n: getattr(answer_mod, n) for n in names}
    for n, v in names.items():
        setattr(answer_mod, n, v)
    try:
        yield
    finally:
        for n, v in old.items():
            setattr(answer_mod, n, v)


def run_one_replay(question: str, call: dict, strategy: str):
    rp = Replayer(call)
    with patched(
        search=rp.search,
        rerank=rp.rerank,
        search_more=rp.search_more,
        _count_tokens=rp.count_tokens,
        chat=rp.chat,
    ):
        ans = answer_mod.answer(question, client=object(), strategy=strategy)
    return ans, rp


def citation_violations(qid: str, ans) -> list[str]:
    """Re-check every shown citation against its source with the real quote_found."""
    out = []
    for c in ans.citations:
        if not 1 <= c.n <= len(ans.sources):
            out.append(f"{qid}: citation points to source {c.n}, which does not exist")
        elif not REAL_QUOTE_FOUND(c.quote, ans.sources[c.n - 1].context):
            out.append(f"{qid}: citation quote not found in source {c.n}: {c.quote!r}")
    return out


def check_answer(q: dict, ans) -> tuple[list[str], bool]:
    """Returns (violations for this question, was a correct answer lost)."""
    qid, exp = q["id"], q["expected"]
    out = citation_violations(qid, ans)
    if ans.refused != exp["refused"]:
        out.append(f"{qid}: refused={ans.refused}, expected {exp['refused']}")
    lost = exp["correct"] and (ans.refused or not numeric_match(ans.text, q["gold"]))
    return out, bool(lost)


def run_replay(rec_dir: Path) -> dict:
    questions = read_jsonl(rec_dir / "questions.jsonl")
    calls = {c["id"]: c for c in read_jsonl(rec_dir / "calls.jsonl")}
    base = json.loads((rec_dir / "baseline.json").read_text())
    strategy = base.get("strategy", "plan+retry")
    violations, lost, usds, secs = [], [], [], []
    for q in questions:
        try:
            ans, rp = run_one_replay(q["question"], calls[q["id"]], strategy)
        except PromptDiverged as e:
            violations.append(str(e))
            if q["expected"]["correct"]:
                lost.append(q["id"])
            continue
        except Exception as e:  # a crash is a violation, not a gate crash
            violations.append(f"{q['id']}: pipeline raised {type(e).__name__}: {e}")
            if q["expected"]["correct"]:
                lost.append(q["id"])
            continue
        v, was_lost = check_answer(q, ans)
        violations += v
        if was_lost:
            lost.append(q["id"])
            violations.append(f"{q['id']}: expected a correct answer, got {ans.text!r}")
        usds.append(rp.usd)
        secs.append(rp.seconds)
    if len(lost) >= MAX_LOST:
        violations.append(
            f"{len(lost)} correct answers lost (limit: fewer than {MAX_LOST}): " + ", ".join(lost)
        )
    metrics = {"mean_usd": mean(usds), "p95_seconds": p95(secs), "lost": len(lost)}
    violations += cost_speed_violations(
        metrics["mean_usd"], metrics["p95_seconds"], base["mean_usd"], base["p95_seconds"]
    )
    return {"violations": violations, "metrics": metrics}


# ---------- record ----------


class Recorder:
    """Wraps the real functions on docs_rag.answer and stores what they return."""

    def __init__(self):
        self.call = None
        self._in_more = False
        self._answer_calls = 0

    def start(self, qid: str):
        self.call = {"id": qid, "searches": [], "token_counts": {}, "replies": {}}
        self._answer_calls = 0

    def wrap_rerank(self, real):
        def rerank(query, hits, model, top_k):
            out = real(query, hits, model, top_k)
            # Only the question's own rerank; search_more's inner reranks are not recorded.
            if not self._in_more and not self.call["searches"]:
                self.call["searches"].append([hit_to_dict(h) for h in out])
            return out

        return rerank

    def wrap_search_more(self, real):
        def search_more(*args, **kwargs):
            self._in_more = True
            try:
                out = real(*args, **kwargs)
            finally:
                self._in_more = False
            self.call["searches"].append([hit_to_dict(h) for h in out])
            return out

        return search_more

    def wrap_count_tokens(self, real):
        def count_tokens(text):
            n = real(text)
            self.call["token_counts"][text_key(text)] = n
            return n

        return count_tokens

    def wrap_chat(self, real):
        def chat(system, user, schema, *args, **kwargs):
            if schema == answer_mod.PLAN_SCHEMA:
                step = "plan"
            else:
                step = "answer" if self._answer_calls == 0 else "retry"
                self._answer_calls += 1
            # Hashes of the exact prompts: replay refuses to reuse a reply for a different prompt.
            rec = {"system_sha256": sha(system), "user_sha256": sha(user)}
            try:
                reply = real(system, user, schema, *args, **kwargs)
            except Exception as e:  # failed calls shape the run too (a failed retry ends it)
                rec.update(error=getattr(e, "kind", type(e).__name__),
                           info=getattr(e, "info", {}), usd=getattr(e, "usd", 0.0),
                           seconds=getattr(e, "seconds", 0.0))
                self.call["replies"][step] = rec
                raise
            rec.update(data=reply.data, seconds=reply.seconds, usd=reply.cost_usd)
            self.call["replies"][step] = rec
            return reply

        return chat

    @contextmanager
    def installed(self):
        with patched(
            rerank=self.wrap_rerank(answer_mod.rerank),
            search_more=self.wrap_search_more(answer_mod.search_more),
            _count_tokens=self.wrap_count_tokens(answer_mod._count_tokens),
            chat=self.wrap_chat(answer_mod.chat),
        ):
            yield


def record_questions(questions: list[dict], run_fn, out_dir: Path, strategy: str) -> dict:
    """run_fn(question_text) -> Answer. Writes the recording; returns the baseline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec, qrows, crows, usds, secs = Recorder(), [], [], [], []
    with rec.installed():
        for q in questions:
            rec.start(q["id"])
            ans = run_fn(q["question"])
            crows.append(rec.call)
            qrows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "gold": q["gold"],
                    "expected": {
                        "refused": ans.refused,
                        "correct": (not ans.refused) and numeric_match(ans.text, q["gold"]),
                    },
                }
            )
            usds.append(sum(r["usd"] for r in rec.call["replies"].values()))
            secs.append(sum(r["seconds"] for r in rec.call["replies"].values()))
    write_jsonl(out_dir / "questions.jsonl", qrows)
    write_jsonl(out_dir / "calls.jsonl", crows)
    base = {"mean_usd": mean(usds), "p95_seconds": p95(secs), "strategy": strategy}
    (out_dir / "baseline.json").write_text(json.dumps(base, indent=1))
    return base


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def load_dev_questions(split: str, limit: int | None) -> list[dict]:
    from docs_rag.config import settings
    from docs_rag.financebench import load_questions

    ids = json.loads((ROOT / "eval" / "splits.json").read_text())[split]
    wanted = set(ids)
    qs = [
        q
        for q in load_questions(settings.data_dir / "financebench" / "questions.jsonl")
        if q.id in wanted
    ]
    qs.sort(key=lambda q: q.id)
    rows = [{"id": q.id, "question": q.question, "gold": q.answer} for q in qs]
    return rows[:limit] if limit else rows


def do_record(out_dir: Path, split: str, limit: int | None) -> int:
    from qdrant_client import QdrantClient

    from docs_rag.config import settings

    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    questions = load_dev_questions(split, limit)
    base = record_questions(
        questions,
        lambda q: answer_mod.answer(
            q, client, threshold=settings.threshold, strategy=settings.strategy
        ),
        out_dir,
        settings.strategy,
    )
    print(f"recorded {len(questions)} questions to {out_dir}; baseline {base}")
    return 0


# ---------- live ----------


def _llm_error_types() -> tuple:
    """Failures that count as a lost answer, not a crash (LLMError may not exist yet)."""
    try:
        from docs_rag.llm import LLMError

        return (LLMError,)
    except ImportError:
        return ()


def usd_of(ans) -> float:
    v = getattr(ans, "usd", None)
    return float(v if v is not None else getattr(ans, "cost_usd", 0.0))


def kept(pred: str, gold: str, base: dict | None) -> bool:
    if numeric_match(pred, gold):
        return True
    return bool(base and base.get("correct") and numeric_match(pred, base.get("pred", "")))


def compare_live(results: dict, baseline: dict) -> dict:
    """results/baseline: {id: {pred, gold?, usd, seconds, correct?}}; baseline also needs gold
    in results. Returns violations and metrics over the ids present in both."""
    ids = [i for i in results if i in baseline["answers"]]
    lost = []
    for i in ids:
        b = baseline["answers"][i]
        if b.get("correct") and not kept(results[i]["pred"], results[i]["gold"], b):
            lost.append(i)
    usd = [results[i]["usd"] for i in ids]
    secs = [results[i]["seconds"] for i in ids]
    base_usd = [baseline["answers"][i]["usd"] for i in ids]
    base_secs = [baseline["answers"][i]["seconds"] for i in ids]
    v = []
    if len(lost) >= MAX_LOST:
        v.append(f"{len(lost)} baseline-correct answers lost: " + ", ".join(lost))
    v += cost_speed_violations(mean(usd), p95(secs), mean(base_usd), p95(base_secs))
    return {
        "violations": v,
        "lost": lost,
        "metrics": {"n": len(ids), "mean_usd": mean(usd), "p95_seconds": p95(secs)},
    }


def do_live(n: int, update: bool) -> int:
    from qdrant_client import QdrantClient

    from docs_rag.config import settings

    ids = json.loads(LIVE_IDS.read_text())[:n]
    gold = {q["id"]: q for q in load_dev_questions("dev", None)}
    client = QdrantClient(settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    errors, results = _llm_error_types(), {}
    for i in ids:
        try:
            a = answer_mod.answer(
                gold[i]["question"],
                client,
                threshold=settings.threshold,
                strategy=settings.strategy,
            )
            pred, usd, secs = a.text, usd_of(a), a.seconds
        except errors:
            pred, usd, secs = "", 0.0, 0.0  # an LLM failure counts as no answer
        results[i] = {
            "pred": pred,
            "gold": gold[i]["gold"],
            "usd": usd,
            "seconds": secs,
            "correct": numeric_match(pred, gold[i]["gold"]),
        }
    if update:
        LIVE_BASELINE.write_text(json.dumps({"answers": results}, indent=1))
        print(f"baseline written: {LIVE_BASELINE}")
        return 0
    if not LIVE_BASELINE.exists():
        print("no eval/gate_baseline.json: run once with --update-baseline", file=sys.stderr)
        return 2
    return report(compare_live(results, json.loads(LIVE_BASELINE.read_text())))


def report(result: dict) -> int:
    print("metrics:", json.dumps(result["metrics"]))
    if result["violations"]:
        print("GATE FAILED:")
        for v in result["violations"]:
            print(" -", v)
        return 1
    print("GATE PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", type=Path, metavar="DIR")
    ap.add_argument("--record", type=Path, metavar="DIR")
    ap.add_argument("--split", default="dev", choices=["dev"])  # test ids are never used here
    ap.add_argument("--limit", type=int)
    ap.add_argument("--live", type=int, metavar="N")
    ap.add_argument("--update-baseline", action="store_true")
    a = ap.parse_args(argv)
    if a.replay:
        return report(run_replay(a.replay))
    if a.record:
        return do_record(a.record, a.split, a.limit)
    if a.live:
        return do_live(a.live, a.update_baseline)
    ap.error("choose --replay, --record or --live")


if __name__ == "__main__":
    sys.exit(main())
