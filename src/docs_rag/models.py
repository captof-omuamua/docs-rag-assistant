"""Embedder and rerankers, loaded once and run in-process (GPU by default, CPU optional)."""

from functools import cache

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from docs_rag.config import settings


def dtype_for(device: str) -> torch.dtype:
    """float16 on the GPU (as always); CPU kernels are not reliable in half precision."""
    return torch.float16 if device == "cuda" else torch.float32


def embed_dtype(device: str, precision: str) -> torch.dtype:
    """Weight dtype for the embedder. Only the CPU path changes with RAG_EMBED_PRECISION."""
    if device == "cuda":
        return torch.float16
    return torch.bfloat16 if precision == "bfloat16" else torch.float32


@cache
def embedder(name: str) -> SentenceTransformer:
    precision = settings.embed_precision
    if precision not in ("float32", "bfloat16"):
        raise ValueError(f"RAG_EMBED_PRECISION must be float32 or bfloat16, not {precision}")
    return SentenceTransformer(
        name,
        device=settings.device,
        model_kwargs={"torch_dtype": embed_dtype(settings.device, precision)},
    )


def embed_docs(name: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
    vecs = embedder(name).encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return vecs.tolist()


def embed_query(name: str, text: str) -> list[float]:
    # Qwen3-Embedding expects an instruction on the query side only ("query" prompt).
    model = embedder(name)
    prompt = "query" if "query" in (model.prompts or {}) else None
    return model.encode(text, prompt_name=prompt, normalize_embeddings=True).tolist()


class QwenReranker:
    """Qwen3-Reranker scores a (query, passage) pair as P("yes"): "does this passage answer it?"."""

    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
        'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    TASK = "Given a question about a company's financial filing, find passages that answer it"

    def __init__(self, name: str):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype_for(settings.device)
        ).to(settings.device)
        self.model.eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    @torch.no_grad()
    def score(self, query: str, passages: list[str], batch_size: int = 4) -> list[float]:
        scores = []
        for i in range(0, len(passages), batch_size):
            texts = [
                f"{self.PREFIX}<Instruct>: {self.TASK}\n<Query>: {query}\n"
                f"<Document>: {p}{self.SUFFIX}"
                for p in passages[i : i + batch_size]
            ]
            enc = self.tok(
                texts, padding=True, truncation=True, max_length=1024, return_tensors="pt"
            )
            # Only the last position's yes/no logits matter; logits_to_keep=1 avoids building
            # a (batch x tokens x 150k-vocab) tensor, which would take ~1.5 GB.
            out = self.model(**enc.to(settings.device), logits_to_keep=1)
            logits = out.logits[:, -1, [self.no, self.yes]]
            scores += torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        return scores


class BgeReranker:
    def __init__(self, name: str = "BAAI/bge-reranker-v2-m3"):
        self.model = CrossEncoder(
            name, device=settings.device, model_kwargs={"torch_dtype": dtype_for(settings.device)}
        )

    def score(self, query: str, passages: list[str]) -> list[float]:
        return self.model.predict(
            [(query, p) for p in passages], activation_fn=torch.sigmoid
        ).tolist()


@cache
def reranker(name: str):
    return QwenReranker(name) if "Qwen3-Reranker" in name else BgeReranker(name)
