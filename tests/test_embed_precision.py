"""RAG_EMBED_PRECISION and RAG_PRELOAD: code paths only, no model download."""

import os

os.environ["RAG_ALLOW_DEFAULT_KEY"] = "1"  # api.py checks the key at import
os.environ["RAG_ENABLE_UI"] = "0"

import pytest  # noqa: E402

torch = pytest.importorskip("torch")  # heavy `ml` extra, not installed in CI

from docs_rag import api, models  # noqa: E402
from docs_rag.config import Settings  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(8, 4)


def fake_loader(seen):
    def load(name, device, model_kwargs):
        seen.update(model_kwargs)
        return Tiny()

    return load


@pytest.fixture(autouse=True)
def fresh_cache():
    models.embedder.cache_clear()
    yield
    models.embedder.cache_clear()


def test_default_is_float32(monkeypatch):
    assert Settings().embed_precision == "float32"
    monkeypatch.setenv("RAG_EMBED_PRECISION", "bfloat16")
    assert Settings().embed_precision == "bfloat16"


def test_dtype_choice():
    assert models.embed_dtype("cpu", "float32") == torch.float32
    assert models.embed_dtype("cpu", "bfloat16") == torch.bfloat16
    assert models.embed_dtype("cuda", "bfloat16") == torch.float16  # GPU path unchanged


def test_bfloat16_is_passed_to_the_loader(monkeypatch):
    seen = {}
    monkeypatch.setattr(models, "SentenceTransformer", fake_loader(seen))
    monkeypatch.setattr(models.settings, "device", "cpu")
    monkeypatch.setattr(models.settings, "embed_precision", "bfloat16")
    models.embedder("tiny")
    assert seen["torch_dtype"] == torch.bfloat16


def test_float32_is_passed_to_the_loader(monkeypatch):
    seen = {}
    monkeypatch.setattr(models, "SentenceTransformer", fake_loader(seen))
    monkeypatch.setattr(models.settings, "device", "cpu")
    monkeypatch.setattr(models.settings, "embed_precision", "float32")
    models.embedder("tiny")
    assert seen["torch_dtype"] == torch.float32


def test_unknown_precision_is_refused(monkeypatch):
    monkeypatch.setattr(models.settings, "embed_precision", "fp4")
    with pytest.raises(ValueError):
        models.embedder("tiny")


def test_preload_runs_one_query_only_when_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "embed_query", lambda name, text: calls.append(text))
    import asyncio

    async def run(flag):
        monkeypatch.setattr(api._svc, "preload", flag)
        async with api.lifespan(api.app):
            pass

    asyncio.run(run(False))
    assert calls == []
    asyncio.run(run(True))
    assert len(calls) == 1
