"""Session-level aggregation and the downloadable report."""
from __future__ import annotations

from datetime import datetime

import numpy as np

from .cv_parser import CandidateProfile
from .job_matcher import JobRole, MatchResult
from .llm import LLM, LLMError
from .question_gen import Question
from .scorer import CRITERIA, ScoreResult

BANDS = [(8.5, "Excellent", "Interview-ready"), (7.0, "Good", "Nearly there"), (5.0, "Fair", "Needs practice"), (0.0, "Needs work", "Keep practising")]


def band(score: float) -> tuple[str, str]:
    for threshold, label, note in BANDS:
        if score >= threshold:
            return label, note
    return BANDS[-1][1:]


def summarise(questions: list[Question], answers: list[str], results: list[ScoreResult]) -> dict:
    finals = [r.final for r in results]
    criteria = {k: round(float(np.mean([r.criteria.get(k, 0) for r in results])), 2) for k in CRITERIA}
    by_kind: dict[str, list[float]] = {}
    for q, r in zip(questions, results):
        by_kind.setdefault(q.kind, []).append(r.final)
    words = sum(r.delivery.words for r in results)
    timed = [r.delivery.wpm for r in results if r.delivery.wpm]
    overall = round(float(np.mean(finals)), 2) if finals else 0.0
    ranked = sorted(zip(questions, results), key=lambda x: x[1].final)
    return {
        "overall": overall,
        "band": band(overall)[0],
        "criteria": criteria,
        "by_kind": {k: round(float(np.mean(v)), 2) for k, v in by_kind.items()},
        "weakest": [q.category or q.kind for q, r in ranked[:2] if r.final < 7],
        "strongest": [q.category or q.kind for q, r in ranked[::-1][:2] if r.final >= 6],
        "total_words": words,
        "avg_wpm": round(float(np.mean(timed))) if timed else 0,
        "filler_count": sum(r.delivery.filler_count for r in results),
        "low_confidence": sum(r.disagreement for r in results),
    }


def coach_summary(llm: LLM, role: JobRole, match: MatchResult, questions: list[Question], results: list[ScoreResult], summary: dict) -> str:
    """Overall coaching paragraph + practice plan. Rule-based when no LLM is available."""
    if llm.available:
        lines = "\n".join(
            f"- [{q.kind}/{q.category}] {q.text[:110]} -> {r.final}/10. Improve: {'; '.join(r.improvements[:2])}" for q, r in zip(questions, results)
        )
        prompt = f"""A candidate just finished a mock interview for the role "{role.title}".
Overall score {summary['overall']}/10. Criteria averages out of 5: {summary['criteria']}.
CV skills missing for the role: {', '.join(match.missing[:8]) or 'none'}.
Per-question results:
{lines}

Write for the candidate, addressing them as "you", in plain markdown:
1. A three-sentence honest overall assessment.
2. "**Top 3 priorities**" as a numbered list, each specific and actionable.
3. "**7-day practice plan**" as a short bullet list tied to the weak areas above.
Keep it under 220 words. Do not invent facts about the candidate."""
        try:
            return llm.complete(prompt, system="You are a supportive, direct interview coach.", temperature=0.5, tier="smart").strip()
        except LLMError:
            pass
    label, note = band(summary["overall"])
    crit_sorted = sorted(summary["criteria"].items(), key=lambda kv: kv[1])
    out = [f"Overall you scored **{summary['overall']}/10 ({label} - {note})**."]
    if summary["strongest"]:
        out.append(f"Your strongest areas were **{', '.join(dict.fromkeys(summary['strongest']))}**.")
    out.append("\n**Top priorities**")
    n = 1
    for area in dict.fromkeys(summary["weakest"]):
        out.append(f"{n}. Revise **{area}**: re-read the model answer, then re-record your answer without notes.")
        n += 1
    out.append(f"{n}. Work on **{crit_sorted[0][0]}** ({CRITERIA[crit_sorted[0][0]].lower()}), your lowest criterion at {crit_sorted[0][1]}/5.")
    if match.missing:
        out.append(f"{n + 1}. Close the skill gap for this role: **{', '.join(match.missing[:4])}**. Build one small project that uses them.")
    if summary["filler_count"] > 8:
        out.append(f"- You used {summary['filler_count']} filler words in total. Practise pausing silently.")
    return "\n".join(out)


def markdown_report(profile: CandidateProfile, role: JobRole, match: MatchResult, questions: list[Question], answers: list[str],
                    results: list[ScoreResult], summary: dict, coach: str, voices: list | None = None) -> str:
    from . import voice as voice_mod

    voices = voices or []
    vsum = voice_mod.summarise([v for v in voices if v is not None])
    md = [
        "# PrepTalk Interview Report",
        f"*{datetime.now():%d %B %Y, %H:%M}*\n",
        f"**Candidate:** {profile.name or 'Candidate'}  ",
        f"**Target role:** {role.title}{' at ' + role.company if role.company else ''}  ",
        f"**CV-job match:** {match.overall}% (semantic {match.semantic}%, skill coverage {match.skill_coverage}%)  ",
        f"**Overall score:** {summary['overall']}/10 ({summary['band']})\n",
        "## Coach summary", coach, "",
        "## Skills",
        f"- Matched: {', '.join(match.matched) or '-'}",
        f"- Missing for this role: {', '.join(match.missing) or '-'}\n",
        "## Criteria (average, out of 5)",
    ]
    md += [f"- {CRITERIA[k]}: {v}" for k, v in summary["criteria"].items()]
    if vsum.get("available"):
        md += ["\n## Voice, delivery and confidence",
               f"- Confidence index (estimate): {vsum['confidence']:.0f}/100",
               f"- Clarity (speech understood, accent not scored): {vsum['clarity']:.0%}",
               f"- Pace: {vsum['wpm']:.0f} words per minute (target 120-160)",
               f"- Average time before starting to answer: {vsum['response_delay_s']:.1f} s",
               f"- Long pauses: {vsum['long_pauses']}, filler words: {vsum['filler_count']}"]
        tips = list(dict.fromkeys(t for v in voices if v is not None for t in v.tips))
        md += [f"- Tip: {t}" for t in tips[:6]]
    md.append("\n## Question by question")
    for i, (q, a, r) in enumerate(zip(questions, answers, results), 1):
        md += [
            f"### Q{i}. {q.text}",
            f"*{'follow-up' if q.kind == 'followup' else q.kind} | {q.category} | {q.difficulty}*\n",
            f"**Your answer:** {a or '(no answer)'}\n",
            f"**Score:** {r.final}/10 (semantic {r.semantic}" + (f", rubric {r.rubric}" if r.rubric is not None else "") + ")\n",
            f"**Feedback:** {r.feedback}\n",
        ]
        if r.strengths:
            md.append("**Strengths:** " + "; ".join(r.strengths) + "\n")
        if r.improvements:
            md.append("**To improve:** " + "; ".join(r.improvements) + "\n")
        md.append(f"**Model answer:** {r.model_answer}\n")
    return "\n".join(md)
