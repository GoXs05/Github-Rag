from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal


CitationMode = Literal["none", "line", "range"]


@dataclass(frozen=True)
class QueryExample:
    qid: str
    question: str
    relevant_chunk_ids: list[str]

    requires_citations: bool
    citation_mode: CitationMode  # "line" is [file:LINE], "range" is [file:start-end]


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _norm_q(s: str) -> str:
    """Collapse whitespace so near-identical questions de-dupe."""
    return re.sub(r"\s+", " ", s.strip())


def build_queries_from_chunks(chunks_path: Path, max_q: int = 50) -> list[QueryExample]:
    chunks = read_jsonl(chunks_path)

    out: list[QueryExample] = []
    seen: set[str] = set()

    def add(q: str, cid: str, *, requires_citations: bool, citation_mode: CitationMode):
        qn = _norm_q(q)
        if qn in seen:
            return
        seen.add(qn)
        out.append(
            QueryExample(
                qid=f"q{len(out)+1:04d}",
                question=q,
                relevant_chunk_ids=[cid],
                requires_citations=requires_citations,
                citation_mode=citation_mode,
            )
        )

    # question templates that work on any repo
    def q_def_fn(fn: str) -> str:
        return f"Where is `{fn}` defined? Answer with exact [file:LINE] citations."

    def q_def_class(cn: str) -> str:
        return f"Where is `{cn}` defined? Answer with exact [file:LINE] citations."

    def q_callsite(needle: str) -> str:
        # match on a syntactic pattern rather than a repo-specific name
        return f"Where is `{needle}` called/used? Answer with exact [file:LINE] citations."

    COMMON_NEEDLES: list[str] = [
        ".fit(",
        "Pipeline(",
        "train_test_split(",
        "classification_report(",
        "argparse.ArgumentParser(",
        "__name__ == '__main__'",
        "if __name__ == \"__main__\"",
        "load_dotenv(",
        "pd.read_csv(",
        "json.loads(",
        "Path(",
    ]

    for c in chunks:
        text = c.get("text", "") or ""
        cid = c["chunk_id"]

        for m in re.finditer(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", text, flags=re.MULTILINE):
            fn = m.group(1)
            add(q_def_fn(fn), cid, requires_citations=True, citation_mode="line")

        for m in re.finditer(r"^\s*class\s+([A-Za-z_]\w*)\s*[\(:]", text, flags=re.MULTILINE):
            cn = m.group(1)
            add(q_def_class(cn), cid, requires_citations=True, citation_mode="line")

        for needle in COMMON_NEEDLES:
            if needle in text:
                add(q_callsite(needle), cid, requires_citations=True, citation_mode="line")

        # broader questions stay grounded because citations are still required
        if "import " in text or "from " in text:
            add(
                "Where are imports declared in this file snippet? Answer with exact [file:LINE] citations.",
                cid,
                requires_citations=True,
                citation_mode="line",
            )

        if "return " in text:
            add(
                "Where does this snippet return a value? Answer with exact [file:LINE] citations.",
                cid,
                requires_citations=True,
                citation_mode="line",
            )

        if len(out) >= max_q:
            break

    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--chunks", default="artifacts/chunks.jsonl")
    p.add_argument("--out", default="artifacts/eval_queries.jsonl")
    p.add_argument("--max-q", type=int, default=50)
    args = p.parse_args()

    examples = build_queries_from_chunks(Path(args.chunks), max_q=args.max_q)
    write_jsonl([e.__dict__ for e in examples], Path(args.out))
    print(f"Wrote {len(examples)} queries -> {args.out}")


if __name__ == "__main__":
    main()
