from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


@dataclass(frozen=True)
class GradeConfig:
    model: str = "gpt-4o-mini"
    temperature: float = 0.0


_CIT_RE = re.compile(r"\[([^\]:]+):(\d+)(?:-(\d+))?\]")


def extract_citations(answer: str) -> list[tuple[str, int, int | None]]:
    out: list[tuple[str, int, int | None]] = []
    for m in _CIT_RE.finditer(answer):
        path = m.group(1).strip()
        a = int(m.group(2))
        b = int(m.group(3)) if m.group(3) else None
        out.append((path, a, b))
    return out


def _build_present_line_set(reference_context: str) -> set[tuple[str, int]]:
    present: set[tuple[str, int]] = set()
    current_file: str | None = None

    for raw in reference_context.splitlines():
        line = raw.strip("\n")
        if not line:
            continue

        if line.startswith("[") and line.endswith("]") and ":" in line:
            inner = line[1:-1]
            parts = inner.split(":", 1)
            if len(parts) == 2:
                current_file = parts[0].strip()
            continue

        if current_file:
            m = re.match(r"^(\d+):\s", line)
            if m:
                present.add((current_file, int(m.group(1))))

    return present


def validate_citations_exist(
    reference_context: str, citations: list[tuple[str, int, int | None]]
) -> list[str]:
    present = _build_present_line_set(reference_context)
    issues: list[str] = []

    for path, a, b in citations:
        if b is None:
            if (path, a) not in present:
                issues.append(f"Missing cited line: [{path}:{a}] not present in reference context")
        else:
            if b < a:
                issues.append(f"Invalid range: [{path}:{a}-{b}] (end < start)")
                continue
            if (path, a) not in present:
                issues.append(f"Missing cited range start: [{path}:{a}-{b}] start line not present")
            if (path, b) not in present:
                issues.append(f"Missing cited range end: [{path}:{a}-{b}] end line not present")

    return issues


def _question_requires_citations(question: str) -> bool:
    q = question.lower()
    triggers = [
        "[file:line]",
        "[file:line] citations",
        "citations",
        "cite",
        "answer with exact [",
        "file+line",
        "file+line citations",
    ]
    return any(t in q for t in triggers)


def _question_line_only(question: str) -> bool:
    q = question.lower()
    return "[file:line]" in q or "exact [file:line]" in q or "answer with exact [" in q


JUDGE_SYSTEM = """You are a STRICT grader for codebase Q&A.

You will be given:
- Question
- Reference context snippets (the ONLY allowed evidence). The reference context is line-numbered. Those line numbers are the ground truth.
  If an answer cites [file:LINE], that LINE must appear exactly in the reference context. Do not infer or recompute line numbers yourself.
- Answer

You MUST evaluate with this rubric:

(1) answers_question:
- True only if the answer directly addresses what the question asked.
- If the question requires citations and the answer does not include the required citation format, answers_question MUST be false.
- Exception: If the answer is exactly "I don't know" (optionally with a trailing period) AND the given context is not enough to answer the question, do NOT require citations.
- If the answer says "I don't know" but the reference context contains enough information to answer, answers_question MUST be false.

(2) grounded_in_context:
- Every non-trivial claim must be supported by the reference context.

(3) citation_format_ok (only if the question requests citations):
- If the question requests [file:LINE] citations, the answer contains citations in that exact format.
- If the question requests exact [file:LINE] only, then any range citation [file:START-END] does NOT satisfy the requirement.

(4) citation_support_ok (only if citations are required):
- Each citation points to lines present in the reference context and supports the nearby claim.

Special rule:
- If the reference context does not contain enough info to answer, the ONLY correct response is "I don't know".
  Any attempt to guess is incorrect.

Return ONLY valid JSON using this exact schema:

{
  "correct": true/false,
  "score": 0-10,
  "rubric": {
    "answers_question": true/false,
    "grounded_in_context": true/false,
    "citation_format_ok": true/false,
    "citation_support_ok": true/false
  },
  "analysis": {
    "answers_question": "1-3 sentences explaining why",
    "grounded_in_context": "1-3 sentences explaining why",
    "citation_format_ok": "1-3 sentences explaining why (or 'N/A')",
    "citation_support_ok": "1-3 sentences explaining why (or 'N/A')"
  },
  "decision_trace": [
    "bullet-like short reasons in order of importance (max 6)"
  ],
  "summary": "1-2 sentences",
  "supported_claims": [
    {"claim": "...", "evidence": ["[path:LINE]", "..."]}
  ],
  "unsupported_claims": [
    {"claim": "...", "why": "..."}
  ],
  "citation_issues": ["..."],
  "missing_info": ["..."]
}

Notes:
- If citations are NOT requested, set citation_format_ok=true and citation_support_ok=true and set their analysis fields to "N/A".
- Keep supported_claims and unsupported_claims short (max ~5 each).
- Evidence strings must be citations from the provided context (e.g. [file.py:17]) whenever possible.
- decision_trace should reference failures first, then secondary notes.
"""


def _parse_json_strict(txt: str) -> dict[str, Any]:
    txt = txt.strip()
    try:
        return json.loads(txt)
    except Exception:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(txt[start : end + 1])
        raise


def gpt_grade(
    question: str,
    reference_context: str,
    answer: str,
    cfg: GradeConfig,
    *,
    requires_citations: bool | None = None,
    citation_mode: Literal["line_only", "line_or_range"] | None = None,
) -> dict[str, Any]:
    if requires_citations is None:
        requires_citations = _question_requires_citations(question)

    if citation_mode is None:
        citation_mode = "line_only" if _question_line_only(question) else "line_or_range"

    ans_norm = answer.strip()
    is_idk = re.fullmatch(r"(?i)i\s*don['’]t\s*know\.?\s*", ans_norm) is not None

    detected = extract_citations(answer)
    citation_errors = []
    if (not is_idk) and detected:
        citation_errors = validate_citations_exist(reference_context, detected)

    auto_fail_reasons: list[str] = []

    if requires_citations and not is_idk:
        if not detected:
            auto_fail_reasons.append("Missing citations in answer (citations required).")
        else:
            if citation_mode == "line_only":
                has_line = any(b is None for _, _, b in detected)
                if not has_line:
                    auto_fail_reasons.append(
                        "Citations required as [file:LINE], but answer provided no line citations."
                    )
            if citation_errors:
                auto_fail_reasons.append(
                    "One or more citations refer to lines not present in reference context."
                )

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set")

    llm = ChatOpenAI(model=cfg.model, temperature=cfg.temperature, api_key=api_key)

    user = f"""Question:
{question}

CITATION REQUIREMENTS:
- requires_citations: {requires_citations}
- citation_mode: {citation_mode}  # "line_only" means citations must be [file:LINE] (ranges don't count)

DETECTED CITATIONS IN ANSWER:
{detected}

DETERMINISTIC CITATION CHECK ISSUES (if any):
{citation_errors}

Reference context:
{reference_context}

Answer:
{answer}
"""
    resp = llm.invoke([SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=user)])
    out = _parse_json_strict(resp.content)

    rubric = out.get("rubric") or {}
    if not isinstance(rubric, dict):
        rubric = {}
        out["rubric"] = rubric

    if "correct" not in out:
        out["correct"] = bool(
            rubric.get("answers_question")
            and rubric.get("grounded_in_context")
            and rubric.get("citation_format_ok")
            and rubric.get("citation_support_ok")
        )

    final_correct = bool(out["correct"]) and not auto_fail_reasons

    out["detected_citations"] = [{"path": p, "start": a, "end": b} for (p, a, b) in detected]
    out["detected_citation_errors"] = citation_errors
    out["auto_fail_reasons"] = auto_fail_reasons
    out["final_correct"] = final_correct
    out["correct"] = final_correct

    if "score" not in out:
        out["score"] = 10 if bool(out.get("correct")) else 0

    out.setdefault("analysis", {})
    if not isinstance(out["analysis"], dict):
        out["analysis"] = {}
    out.setdefault("decision_trace", [])
    if not isinstance(out["decision_trace"], list):
        out["decision_trace"] = []

    if not requires_citations:
        rubric.setdefault("citation_format_ok", True)
        rubric.setdefault("citation_support_ok", True)
        out["analysis"].setdefault("citation_format_ok", "N/A")
        out["analysis"].setdefault("citation_support_ok", "N/A")

    if auto_fail_reasons:
        if not out["decision_trace"]:
            out["decision_trace"] = []
        for r in auto_fail_reasons[:3]:
            out["decision_trace"].insert(0, f"Deterministic fail: {r}")

    if auto_fail_reasons and requires_citations and not is_idk:
        if any("Missing citations" in r for r in auto_fail_reasons) or any(
            "no line citations" in r for r in auto_fail_reasons
        ):
            rubric["citation_format_ok"] = False
            rubric["answers_question"] = False
        if any("not present in reference context" in r for r in auto_fail_reasons):
            rubric["citation_support_ok"] = False

    return out
