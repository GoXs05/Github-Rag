from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.retrieve import RetrieveConfig, retrieve_top_k

Mode = Literal["vanilla", "rag"]


@dataclass(frozen=True)
class AnswerConfig:
    mode: Mode = "rag"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    top_k: int = 5

    # embedding provider used for the query vector
    provider: Literal["st", "openai"] = "st"
    st_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_model: str = "text-embedding-3-small"


def _format_citation(rel_path: str, start_line: int, end_line: int) -> str:
    return f"[{rel_path}:{start_line}-{end_line}]"


def build_context_block(retrieved: list[dict]) -> str:
    """Prefix every context line with its real file line number so the model cites instead of guessing."""
    blocks = []
    for r in retrieved:
        rel = r["rel_path"]
        start = int(r["start_line"])
        lines = r["text"].splitlines()
        numbered = []
        for i, line in enumerate(lines):
            numbered.append(f"{start + i}: {line}")
        cite_tag = _format_citation(rel, int(r["start_line"]), int(r["end_line"]))
        blocks.append(f"{cite_tag}\n" + "\n".join(numbered))
    return "\n---\n".join(blocks)


RAG_SYSTEM = """You are a codebase Q&A assistant.
Answer the user's question using ONLY the provided context snippets from the repository.
If the context does not contain the answer, say "I don't know".

CITATION RULES:
- Every non-trivial claim MUST have an exact line citation in the format: [path/to/file.py:LINE]
- Do NOT cite ranges like [file:10-20].
- Do NOT invent line numbers. Only cite line numbers that appear in the provided context (each line is prefixed like "42: ...").
- Do NOT mention line ranges in prose (e.g., "lines 24-27"). Just cite exact lines like [file:24].

Keep the answer direct and technical.
"""


VANILLA_SYSTEM = """You are a helpful software engineering assistant.
Answer the user's question as best you can.
If you are unable to answer properly, say "I don't know".
Keep the answer direct and technical.
"""

_CIT_RE = re.compile(r"\[([^\]:]+):(\d+)\]")

def extract_line_citations(text: str) -> list[tuple[str, int]]:
    """Match [file:LINE] only. Ranges fall through to has_range_citations."""
    out = []
    for m in _CIT_RE.finditer(text):
        out.append((m.group(1), int(m.group(2))))
    return out


_RANGE_CIT_RE = re.compile(r"\[[^\]]+:\d+-\d+\]")

def has_range_citations(text: str) -> list[str]:
    return _RANGE_CIT_RE.findall(text)


def build_allowed_line_citations(retrieved: list[dict]) -> set[str]:
    allowed = set()
    for r in retrieved:
        rel = r["rel_path"]
        s = int(r["start_line"])
        e = int(r["end_line"])
        for ln in range(s, e + 1):
            allowed.add(f"[{rel}:{ln}]")
    return allowed


def validate_citations(answer_text: str, retrieved: list[dict]) -> list[str]:
    invalid = []

    # ranges are never acceptable here
    invalid.extend(has_range_citations(answer_text))

    allowed = build_allowed_line_citations(retrieved)
    for rel, ln in extract_line_citations(answer_text):
        tag = f"[{rel}:{ln}]"
        if tag not in allowed:
            invalid.append(tag)

    return invalid


def answer_question(
    question: str,
    cfg: AnswerConfig,
    *,
    index_path: str,
    meta_path: str,
    chunks_path: str,
) -> dict:
    """
    Returns a dict with mode, answer, citations, and retrieved.
    retrieved is empty in vanilla mode.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set. Put it in .env")

    llm = ChatOpenAI(model=cfg.model, temperature=cfg.temperature, api_key=api_key)

    if cfg.mode == "vanilla":
        msgs = [
            SystemMessage(content=VANILLA_SYSTEM),
            HumanMessage(content=question),
        ]
        resp = llm.invoke(msgs)
        return {
            "mode": "vanilla",
            "answer": resp.content,
            "citations": [],
            "retrieved": [],
        }

    r_cfg = RetrieveConfig(
        provider=cfg.provider,
        top_k=cfg.top_k,
        st_model_name=cfg.st_model_name,
        openai_model=cfg.openai_model,
        normalize=True,
    )
    retrieved = retrieve_top_k(
        question=question,
        index_path=Path(index_path),
        embeddings_meta_path=Path(meta_path),
        chunks_path=Path(chunks_path),
        cfg=r_cfg,
    )

    context = build_context_block(retrieved)

    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context snippets:\n{context}\n\n"
        "Answer now. Remember: citations must be [file:LINE] only."
    )

    msgs = [
        SystemMessage(content=RAG_SYSTEM),
        HumanMessage(content=user_prompt),
    ]
    resp = llm.invoke(msgs)

    invalid = validate_citations(resp.content, retrieved)
    if invalid:
        raise ValueError(f"Model produced invalid citations: {invalid}\n\nAnswer:\n{resp.content}")


    used = sorted({f"[{rel}:{ln}]" for rel, ln in extract_line_citations(resp.content)})

    return {
        "mode": "rag",
        "answer": resp.content,
        "citations": used,
        "retrieved": retrieved,
    }
