from docs_rag.provenance import ANSWER_PATH_FILES, code_hash


def make(tmp_path):
    for rel in ANSWER_PATH_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(rel)
    (tmp_path / "src/docs_rag/api.py").write_text("service")
    return tmp_path


def test_hash_tracks_listed_files_only(tmp_path):
    root = make(tmp_path)
    h = code_hash(root)
    (root / "src/docs_rag/api.py").write_text("changed service")
    assert code_hash(root) == h
    (root / "src/docs_rag/llm.py").write_text("changed")
    assert code_hash(root) != h
