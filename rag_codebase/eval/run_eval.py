from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.answer import AnswerConfig, answer_question
from app.retrieve import RetrieveConfig, retrieve_top_k
from eval.gpt_grade import GradeConfig, gpt_grade
from eval.metrics import aggregate_metrics


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def build_reference_context(retrieved: list[dict]) -> str:
    """Line-numbered context for the grader. Ranges are fine here since the grader only reads it."""
    parts = []
    for r in retrieved:
        rel = r["rel_path"]
        start = int(r["start_line"])
        end = int(r["end_line"])
        lines = (r.get("text") or "").splitlines()

        numbered = []
        for i, line in enumerate(lines):
            numbered.append(f"{start + i}: {line}")

        parts.append(f"[{rel}:{start}-{end}]\n" + "\n".join(numbered))

    return "\n---\n".join(parts)


def _rubric_ok(grade: dict[str, Any]) -> dict[str, bool]:
    r = grade.get("rubric") or {}
    return {
        "answers_question": bool(r.get("answers_question", False)),
        "grounded_in_context": bool(r.get("grounded_in_context", False)),
        "citation_format_ok": bool(r.get("citation_format_ok", False)),
        "citation_support_ok": bool(r.get("citation_support_ok", False)),
    }


def _is_correct(grade: dict[str, Any]) -> bool:
    """final_correct includes the deterministic checks, so prefer it over the raw judge verdict."""
    if "final_correct" in grade:
        return bool(grade["final_correct"])
    return bool(grade.get("correct", False))


def _print_verbose_side(label: str, grade: dict[str, Any], rubric: dict[str, bool], ok: bool) -> None:
    print(f"\n{label} summary:", grade.get("summary", ""))

    print(f"{label} rubric:", rubric)

    sc = grade.get("supported_claims") or []
    if sc:
        print(f"{label} supported_claims (sample):", sc[:3])

    afr = grade.get("auto_fail_reasons") or []
    if afr:
        print(f"{label} auto_fail_reasons:", afr)

    dce = grade.get("detected_citation_errors") or []
    if dce:
        print(f"{label} detected_citation_errors:", dce)

    uc = grade.get("unsupported_claims") or []
    if uc:
        print(f"{label} unsupported_claims:", uc)

    ci = grade.get("citation_issues") or []
    if ci:
        print(f"{label} citation_issues:", ci)

    mi = grade.get("missing_info") or []
    if mi:
        print(f"{label} missing_info:", mi)

    if not ok:
        ans = grade.get("_answer_preview")
        if ans:
            print(f"{label} answer preview:", ans)

    analysis = grade.get("analysis") or {}
    if analysis:
        print(f"{label} analysis:")
        for k in ["answers_question", "grounded_in_context", "citation_format_ok", "citation_support_ok"]:
            if k in analysis:
                print(f"  - {k}: {analysis[k]}")

    dt = grade.get("decision_trace") or []
    if dt:
        print(f"{label} decision_trace:", dt)

    if "score" in grade:
        print(f"{label} score:", grade.get("score"))


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--queries", default="artifacts/eval_queries.jsonl")
    p.add_argument("--k", type=int, default=5)

    p.add_argument("--index", default="artifacts/index.faiss")
    p.add_argument("--meta", default="artifacts/chunks_meta.jsonl")
    p.add_argument("--chunks", default="artifacts/chunks.jsonl")

    p.add_argument("--provider", choices=["st", "openai"], default="st")
    p.add_argument("--judge-model", default="gpt-4o-mini")
    p.add_argument("--limit", type=int, default=0, help="0 = no limit")

    p.add_argument("--verbose", action="store_true", help="Print per-question grading details")
    p.add_argument("--save", default="", help="Optional: write detailed results JSON to this path")
    args = p.parse_args()

    queries = read_jsonl(Path(args.queries))
    if args.limit and args.limit > 0:
        queries = queries[: args.limit]
    if not queries:
        raise ValueError("No queries loaded. Run build_queries first.")

    metric_rows = []

    rag_correct = 0
    vanilla_correct = 0

    rag_rubric_counts = {"answers_question": 0, "grounded_in_context": 0, "citation_format_ok": 0, "citation_support_ok": 0}
    van_rubric_counts = {"answers_question": 0, "grounded_in_context": 0, "citation_format_ok": 0, "citation_support_ok": 0}

    detailed_rows: list[dict[str, Any]] = []

    for ex in queries:
        qid = ex.get("qid", "")
        q = ex["question"]
        relevant = set(ex["relevant_chunk_ids"])

        # retrieval feeds both the metrics and the grader's reference context
        r_cfg = RetrieveConfig(provider=args.provider, top_k=args.k)
        retrieved = retrieve_top_k(
            question=q,
            index_path=Path(args.index),
            embeddings_meta_path=Path(args.meta),
            chunks_path=Path(args.chunks),
            cfg=r_cfg,
        )
        retrieved_ids = [r["chunk_id"] for r in retrieved]
        metric_rows.append((retrieved_ids, relevant, args.k))

        rag_out = answer_question(
            question=q,
            cfg=AnswerConfig(mode="rag", top_k=args.k, provider=args.provider),
            index_path=str(Path(args.index).resolve()),
            meta_path=str(Path(args.meta).resolve()),
            chunks_path=str(Path(args.chunks).resolve()),
        )
        van_out = answer_question(
            question=q,
            cfg=AnswerConfig(mode="vanilla"),
            index_path=str(Path(args.index).resolve()),
            meta_path=str(Path(args.meta).resolve()),
            chunks_path=str(Path(args.chunks).resolve()),
        )

        ref_ctx = build_reference_context(retrieved)
        judge_cfg = GradeConfig(model=args.judge_model)

        req = ex.get("requires_citations")
        mode = ex.get("citation_mode")

        # query citation_mode maps onto the grader's own names
        if mode == "line":
            cm = "line_only"
        elif mode == "range":
            cm = "line_or_range"
        else:
            cm = None

        rag_grade = gpt_grade(q, ref_ctx, rag_out["answer"], judge_cfg, requires_citations=req, citation_mode=cm)
        van_grade = gpt_grade(q, ref_ctx, van_out["answer"], judge_cfg, requires_citations=req, citation_mode=cm)

        # preview is for verbose output only and never reaches the grader
        rag_grade["_answer_preview"] = rag_out["answer"][:500]
        van_grade["_answer_preview"] = van_out["answer"][:500]

        rag_ok = _is_correct(rag_grade)
        van_ok = _is_correct(van_grade)

        rag_correct += 1 if rag_ok else 0
        vanilla_correct += 1 if van_ok else 0

        rag_r = _rubric_ok(rag_grade)
        van_r = _rubric_ok(van_grade)

        for k in rag_rubric_counts:
            rag_rubric_counts[k] += 1 if rag_r[k] else 0
            van_rubric_counts[k] += 1 if van_r[k] else 0

        row = {
            "qid": qid,
            "question": q,
            "relevant_chunk_ids": list(relevant),
            "retrieved_chunk_ids": retrieved_ids,
            "rag": {"answer": rag_out["answer"], "grade": rag_grade},
            "vanilla": {"answer": van_out["answer"], "grade": van_grade},
        }
        detailed_rows.append(row)

        if args.verbose:
            print("\n" + "=" * 80)
            print(f"{qid}  correct: rag={rag_ok}  vanilla={van_ok}")
            print("Q:", q)

            _print_verbose_side("RAG", rag_grade, rag_r, rag_ok)
            _print_verbose_side("Vanilla", van_grade, van_r, van_ok)

    metrics = aggregate_metrics(metric_rows)
    n = len(queries)

    print("\n==== Retrieval Metrics ====")
    print(f"Recall@{args.k}: {metrics.recall_at_k:.3f}")
    print(f"MRR:       {metrics.mrr:.3f}")

    print("\n==== GPT-Graded Answer Accuracy ====")
    print(f"RAG:     {rag_correct}/{n} = {rag_correct/n:.3f}")
    print(f"Vanilla: {vanilla_correct}/{n} = {vanilla_correct/n:.3f}")

    print("\n==== Rubric Breakdown (pass rates) ====")
    def pct(x: int) -> float:
        return x / n if n else 0.0

    print("RAG:")
    for k, v in rag_rubric_counts.items():
        print(f"  {k}: {v}/{n} = {pct(v):.3f}")

    print("Vanilla:")
    for k, v in van_rubric_counts.items():
        print(f"  {k}: {v}/{n} = {pct(v):.3f}")

    if args.save:
        outp = Path(args.save)
        outp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "args": vars(args),
            "retrieval_metrics": {"recall_at_k": metrics.recall_at_k, "mrr": metrics.mrr},
            "accuracy": {
                "rag": rag_correct / n,
                "vanilla": vanilla_correct / n,
                "n": n,
            },
            "rubric_pass_rates": {
                "rag": {k: rag_rubric_counts[k] / n for k in rag_rubric_counts},
                "vanilla": {k: van_rubric_counts[k] / n for k in van_rubric_counts},
            },
            "rows": detailed_rows,
        }
        outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote detailed results -> {outp}")


if __name__ == "__main__":
    main()
