import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gc = load_script("grade_control")
ga = load_script("grade_answers")


def b_row(i, grade, num):
    return {"id": i, "grade": grade, "numeric_match": num, "unanswerable": False}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_model(tmp_path, name, n_code_yes_judge_no):
    a_rows = [{"id": str(i), "grade": "correct", "unanswerable": False} for i in range(5)]
    b_rows = [
        b_row(str(i), "incorrect" if i < n_code_yes_judge_no else "correct", True) for i in range(5)
    ]
    b_rows.append(b_row("r", "refused", False))
    write(tmp_path / f"{name}.graded.jsonl", a_rows)
    write(tmp_path / f"{name}.gradedB.jsonl", b_rows)
    return tmp_path / f"{name}.graded.jsonl"


def test_counts():
    a = [{"id": "1", "grade": "correct"}, {"id": "2", "grade": "incorrect"}]
    b = [b_row("1", "incorrect", True), b_row("2", "correct", False), b_row("3", "refused", False)]
    c = gc.counts(a, b)
    assert (c["answered"], c["code_yes_judge_no"], c["judge_yes_code_no"]) == (2, 1, 1)


def test_decision_threshold():
    same = {"x": {"code_yes_judge_no": 1}, "y": {"code_yes_judge_no": 3}}
    assert gc.decide(same) == ("A", 2)  # a difference of exactly 2 is not "more than 2"
    diff = {"x": {"code_yes_judge_no": 0}, "y": {"code_yes_judge_no": 3}}
    assert gc.decide(diff) == ("B", 3)


def test_main_writes_and_refuses_test_files(tmp_path, monkeypatch):
    f1 = make_model(tmp_path, "dev_shared_haiku55", 0)
    f2 = make_model(tmp_path, "dev_shared_opus55", 4)
    out = tmp_path / "rep"
    monkeypatch.setattr(sys, "argv", ["x", str(f1), str(f2), "--out-dir", str(out)])
    gc.main()
    assert json.loads((out / "grade_control.json").read_text())["headline"] == "B"
    assert "Decision" in (out / "grade_control.md").read_text()
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "test_a.graded.jsonl")])
    with pytest.raises(SystemExit):
        gc.main()


def test_grade_answers_modes(tmp_path):
    rows = [
        {
            "id": "1",
            "question": "q",
            "gold": "$10",
            "pred": "It is $10.",
            "refused": False,
            "unanswerable": False,
        },
        {
            "id": "2",
            "question": "q",
            "gold": "$10",
            "pred": "no idea",
            "refused": True,
            "unanswerable": False,
        },
    ]
    src = tmp_path / "run.jsonl"
    write(src, rows)
    calls = []

    def fake_judge(r):
        calls.append(r["id"])
        return {"verdict": "incorrect", "reason": "x"}

    out_a = ga.grade_file(src, "a", fake_judge)
    assert out_a.name == "run.graded.jsonl" and calls == []  # code confirmed, judge unused
    out_b = ga.grade_file(src, "b", fake_judge)
    assert out_b.name == "run.gradedB.jsonl" and calls == ["1"]
    b = [json.loads(line) for line in out_b.open()]
    assert b[0]["numeric_match"] is True and b[0]["grade"] == "incorrect"
    assert b[1]["grade"] == "refused"
    assert ga.is_graded_file(out_b) and ga.is_graded_file(out_a)


def test_judge_retries_after_llm_error(monkeypatch):
    from docs_rag import llm

    seen = []

    class Reply:
        data = {"verdict": "correct", "reason": "ok"}

    def fake_chat(system, user, schema, provider, model, max_tokens):
        seen.append(max_tokens)
        if len(seen) == 1:
            raise llm.LLMError("cut_off")
        return Reply()

    monkeypatch.setattr(llm, "chat", fake_chat)
    r = {"id": "1", "question": "q", "gold": "g", "pred": "p"}
    assert ga.judge(r, "vllm", "m")["verdict"] == "correct"
    assert seen == [400, 1000]
    assert llm.call_context.get()["step"] == "judge"


def test_skips_side_files():
    for n in ("a.hits.jsonl", "a.graded.jsonl", "a.gradedB.jsonl", "a.control.jsonl"):
        assert ga.is_graded_file(Path(n))
    assert not ga.is_graded_file(Path("a.jsonl"))
