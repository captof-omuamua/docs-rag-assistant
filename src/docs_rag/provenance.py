"""One hash of the code on the answer path, shared by the runner and the stage 1 driver."""

import hashlib
from pathlib import Path

from docs_rag.config import ROOT

# Service files (api.py, observe.py) are left out on purpose: editing them must not change it.
ANSWER_PATH_FILES = (
    "src/docs_rag/answer.py",
    "src/docs_rag/llm.py",
    "src/docs_rag/retrieve.py",
    "src/docs_rag/models.py",
    "src/docs_rag/config.py",
    "src/docs_rag/metrics.py",
    "src/docs_rag/grade.py",
    "src/docs_rag/financebench.py",
    "src/docs_rag/chunk.py",
    "scripts/eval_answers.py",
    "scripts/batch_oracle.py",
)


def code_hash(root: Path = ROOT) -> str:
    """sha256 over, for each path in sorted order: the path text, a newline, the file bytes."""
    h = hashlib.sha256()
    for rel in sorted(ANSWER_PATH_FILES):
        h.update(rel.encode() + b"\n")
        h.update((root / rel).read_bytes())
    return h.hexdigest()
