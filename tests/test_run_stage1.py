import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_stage1", Path(__file__).resolve().parents[1] / "scripts" / "run_stage1.py"
)
rs = importlib.util.module_from_spec(spec)
sys.modules["run_stage1"] = rs
spec.loader.exec_module(rs)

from docs_rag.provenance import ANSWER_PATH_FILES, code_hash  # noqa: E402


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_repo(tmp_path, spent=0.0, pilot_usd=0.1, frozen=None, with_dev=True):
    for rel in ANSWER_PATH_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"# {rel}\n")
    h = frozen or code_hash(tmp_path)
    for m in rs.MODEL_IDS:
        rows = [
            {"id": str(i), "usd": pilot_usd, "wall_s": 2.0, "errors": [], "code_hash": h}
            for i in range(10)
        ]
        write_rows(tmp_path / "outputs" / "answers_v2" / f"pilot_{m}.jsonl", rows)
    if with_dev:  # a freeze needs the development rehearsal rows too
        for m in rs.MODEL_IDS:
            write_rows(
                tmp_path / "outputs" / "answers_v2" / f"dev_shared_{m}.jsonl",
                [{"id": "d", "usd": 0.1, "errors": [], "code_hash": h}],
            )
    write_rows(tmp_path / "logs" / "llm_calls_v2.jsonl", [{"usd": spent}])
    return tmp_path


class FakeRunner:
    def __init__(self, root, error_rows=0, rc=0, n_rows=102):
        self.root, self.error_rows, self.rc, self.n_rows, self.cmds = (
            root,
            error_rows,
            rc,
            n_rows,
            [],
        )

    def __call__(self, cmd, log_path, cwd):
        self.cmds.append(cmd)
        name = cmd[cmd.index("--name") + 1]
        rows = [
            {
                "id": str(i),
                "errors": [],
                "reason": "llm_error" if i < self.error_rows else "answered",
            }
            for i in range(self.n_rows)
        ]
        write_rows(self.root / "outputs" / "answers_v2" / f"{name}.jsonl", rows)
        return self.rc


def test_build_cmd():
    cmd = rs.build_cmd("test", "shared", "opus55", "test_shared_opus55", timed=True)
    assert "--timed" in cmd and "--workers" not in cmd
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5"
    cmd = rs.build_cmd("test", "shared", "opus55", "n", unans=True, workers=4)
    assert "--unanswerable" in cmd and cmd[cmd.index("--workers") + 1] == "4"


def test_spend_guard_refuses(tmp_path, capsys):
    root = make_repo(tmp_path, spent=80.0)  # dev estimate 48 x 0.1 = 4.8; 80 + 4.8 stays under 85
    runner = FakeRunner(root)
    assert rs.run_phase("dev", ["haiku55"], 85.0, root, runner) == 0
    root2 = make_repo(tmp_path / "b", spent=81.0)
    runner2 = FakeRunner(root2)
    assert rs.run_phase("dev", ["haiku55"], 85.0, root2, runner2) == 2
    assert runner2.cmds == [] and "cap" in capsys.readouterr().out


def test_spend_log_written(tmp_path):
    root = make_repo(tmp_path)
    rs.run_phase("dev", ["haiku55"], 85.0, root, FakeRunner(root))
    lines = (root / "spend_log.csv").read_text().splitlines()
    assert len(lines) == 2 and "dev_shared_haiku55" in lines[1]


def test_dry_run_runs_nothing(tmp_path):
    root = make_repo(tmp_path)
    runner = FakeRunner(root)
    assert rs.run_phase("dev", ["haiku55"], 85.0, root, runner, dry_run=True) == 0
    assert runner.cmds == []


def test_test_phase_freeze_mismatch(tmp_path, capsys):
    root = make_repo(tmp_path, frozen="deadbeef")  # rows carry a different hash
    runner = FakeRunner(root)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 2
    assert runner.cmds == [] and "different code" in capsys.readouterr().out
    assert not (root / "reports" / "v2" / "freeze.json").exists()  # never frozen on stale rows


def test_test_phase_order_and_freeze_file(tmp_path):
    root = make_repo(tmp_path)
    runner = FakeRunner(root)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 0
    names = [c[c.index("--name") + 1] for c in runner.cmds]
    assert names == ["test_shared_haiku55", "test_single_haiku55", "test_shared_unans_haiku55"]
    assert "--timed" in runner.cmds[0] and "--timed" not in runner.cmds[1]
    frozen = json.loads((root / "reports" / "v2" / "freeze.json").read_text())
    assert frozen["code_hash"] == code_hash(root)


def test_void_rule(tmp_path, capsys):
    root = make_repo(tmp_path)
    runner = FakeRunner(root, error_rows=4)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 4
    assert "VOID: test_shared_haiku55" in capsys.readouterr().out
    assert len(runner.cmds) == 1
    root2 = make_repo(tmp_path / "ok")
    assert rs.run_phase("test", ["haiku55"], 85.0, root2, FakeRunner(root2, error_rows=3)) == 0


def test_pilot_summary(tmp_path):
    root = make_repo(tmp_path)
    out = rs.pilot_summary(root, ["haiku55"])
    assert "$0.1000/question" in out and "projected dev $4.80" in out


def test_retry_once_then_complete(tmp_path):
    root = make_repo(tmp_path)

    class Flaky(FakeRunner):
        def __call__(self, cmd, log_path, cwd):
            self.cmds.append(cmd)
            name = cmd[cmd.index("--name") + 1]
            n = 40 if len(self.cmds) == 1 else 102  # first call crashes part-way
            write_rows(
                self.root / "outputs" / "answers_v2" / f"{name}.jsonl",
                [{"id": str(i), "errors": []} for i in range(n)],
            )
            return 1 if len(self.cmds) == 1 else 0

    runner = Flaky(root)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 0
    assert runner.cmds[0] == runner.cmds[1] and "--timed" in runner.cmds[1]


def test_incomplete_after_retry_exits_5(tmp_path, capsys):
    root = make_repo(tmp_path)
    runner = FakeRunner(root, n_rows=100, rc=1)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 5
    assert len(runner.cmds) == 2 and "missing 2 questions" in capsys.readouterr().out


def test_void_counts_only_final_llm_errors(tmp_path, capsys):
    root = make_repo(tmp_path)

    class Retried(FakeRunner):  # many rows with retried errors, but all answered: not void
        def __call__(self, cmd, log_path, cwd):
            self.cmds.append(cmd)
            name = cmd[cmd.index("--name") + 1]
            rows = [
                {"id": str(i), "errors": ["rate_limit"], "reason": "answered"} for i in range(102)
            ]
            write_rows(self.root / "outputs" / "answers_v2" / f"{name}.jsonl", rows)
            return 0

    assert rs.run_phase("test", ["haiku55"], 85.0, root, Retried(root)) == 0


def test_void_reported_again_on_rerun(tmp_path, capsys):
    root = make_repo(tmp_path)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, FakeRunner(root, error_rows=4)) == 4
    runner = FakeRunner(root)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 4  # run is complete: skipped
    assert runner.cmds == []
    assert capsys.readouterr().out.count("VOID: test_shared_haiku55") == 2


def test_test_order_all_models_per_setting(tmp_path):
    root = make_repo(tmp_path)
    runner = FakeRunner(root)
    assert rs.run_phase("test", list(rs.MODEL_IDS), 85.0, root, runner) == 0
    names = [c[c.index("--name") + 1] for c in runner.cmds]
    assert names[:3] == [f"test_shared_{m}" for m in rs.MODEL_IDS]
    assert names[3:6] == [f"test_single_{m}" for m in rs.MODEL_IDS]
    assert names[6:] == [f"test_shared_unans_{m}" for m in rs.MODEL_IDS]


def test_freeze_checked_before_each_run(tmp_path, capsys):
    root = make_repo(tmp_path)

    class Editor(FakeRunner):  # the code changes after the first test run
        def __call__(self, cmd, log_path, cwd):
            rc = super().__call__(cmd, log_path, cwd)
            (self.root / "src/docs_rag/llm.py").write_text("changed")
            return rc

    runner = Editor(root)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 2
    assert len(runner.cmds) == 1 and "code changed" in capsys.readouterr().out
    frozen = json.loads((root / "reports" / "v2" / "freeze.json").read_text())
    assert frozen["strategy"] == "plan+retry" and frozen["models"]["haiku55"] == "claude-haiku-5-5"


def test_freeze_ignores_other_files(tmp_path):
    root = make_repo(tmp_path)
    write_rows(root / "outputs" / "answers_v2" / "dev_shared_haiku55.hits.jsonl", [{"id": "1"}])
    assert rs.check_freeze(root, ["haiku55"]) is None


def test_infra_and_fatal_exit_codes_stop_at_once(tmp_path, capsys):
    for code in (6, 7):
        root = make_repo(tmp_path / str(code))
        runner = FakeRunner(root, rc=code, n_rows=0)
        assert rs.run_phase("dev", list(rs.MODEL_IDS), 85.0, root, runner) == code
        assert len(runner.cmds) == 1  # no retry, other models not started
        assert "STOP" in capsys.readouterr().out


def test_pilot_stops_on_zero_cost(tmp_path, capsys):
    root = make_repo(tmp_path, pilot_usd=0.0)
    runner = FakeRunner(root, n_rows=10)
    # pilot files exist with usd 0 and 10 rows, so the runs are skipped and the check fires
    assert rs.run_phase("pilot", ["haiku55"], 85.0, root, runner) == 2
    assert "mean usd of 0" in capsys.readouterr().out


def test_freeze_phase_writes_once_and_no_secret(tmp_path, capsys):
    root = make_repo(tmp_path)
    write_rows(
        root / "outputs/answers_v2/dev_shared_haiku55.jsonl",
        [{"id": "1", "code_hash": code_hash(root)}],
    )
    assert rs.run_phase("freeze", ["haiku55"], 85.0, root, FakeRunner(root)) == 0
    text = (root / "reports/v2/freeze.json").read_text()
    assert "api_key" not in text and "embed_model" in json.loads(text)["settings"]
    assert rs.run_phase("freeze", ["haiku55"], 85.0, root, FakeRunner(root)) == 2
    assert "never overwritten" in capsys.readouterr().out


def test_freeze_phase_needs_dev_rows(tmp_path):
    root = make_repo(tmp_path, with_dev=False)  # pilot rows only
    assert rs.run_phase("freeze", ["haiku55"], 85.0, root, FakeRunner(root)) == 2
    assert not (root / "reports/v2/freeze.json").exists()


def test_settings_change_refused(tmp_path, capsys, monkeypatch):
    from docs_rag.config import settings

    root = make_repo(tmp_path)
    assert rs.check_freeze(root, ["haiku55"]) is None
    monkeypatch.setattr(settings, "llm_retries", settings.llm_retries + 1)
    runner = FakeRunner(root)
    assert rs.run_phase("test", ["haiku55"], 85.0, root, runner) == 2
    assert runner.cmds == [] and "settings.llm_retries" in capsys.readouterr().out


def test_stray_env_settings_caught(tmp_path, monkeypatch):
    from docs_rag.config import settings

    root = make_repo(tmp_path)
    assert rs.check_freeze(root, ["haiku55"]) is None
    for field, value in (("device", "cpu"), ("top_k", settings.top_k + 5)):
        monkeypatch.setattr(settings, field, value)
        assert f"settings.{field}" in rs.check_freeze(root, ["haiku55"])
        monkeypatch.undo()
