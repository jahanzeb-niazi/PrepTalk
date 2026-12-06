"""Builds a personalised, varied interview plan from the CV, the target job and the question bank.

Why questions differ between candidates and between sessions:
  * The plan is grounded in this CV (its project / internship lines) and this job (its duties and required skills).
  * Questions already asked to the same candidate in earlier sessions are remembered and avoided.
  * With an LLM (Gemini "smart" tier) the whole plan is written for the candidate, with a randomly chosen
    interview style and focus each time; bank questions are offered only as inspiration.
  * Offline, technical questions are chosen across several of the job's skills with maximal marginal relevance
    (relevant but not similar to each other), and CV / role questions quote the candidate's and the job's own text.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from . import config, embeddings, skills
from .cv_parser import CandidateProfile
from .job_matcher import JobRole, MatchResult
from .llm import LLM, LLMError
from .question_bank import QuestionBank

log = logging.getLogger(__name__)

INTERVIEWER_SYSTEM = (
    "You are PrepTalk, a friendly but rigorous interviewer for students and fresh graduates in Pakistan. "
    "Questions are spoken aloud, so each is one or two natural sentences with no lists, code or markdown."
)
KINDS = {"intro", "technical", "cv", "gap", "behavioural", "situational", "followup"}
HISTORY_DIR = config.CACHE / "history"


@dataclass
class Question:
    text: str
    kind: str  # intro | technical | cv | gap | behavioural | situational | followup
    category: str = ""
    difficulty: str = "Medium"
    reference: str = ""  # model answer (dataset) or ideal key points (LLM / template)
    source: str = "bank"  # bank | llm | template
    key_points: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ question history (anti-repetition)
def candidate_key(profile: CandidateProfile) -> str:
    basis = f"{profile.name}|{profile.email}|{profile.raw_text[:600]}"
    return hashlib.sha1(basis.encode("utf-8", "ignore")).hexdigest()[:16]


def load_history(key: str) -> list[str]:
    try:
        return json.loads((HISTORY_DIR / f"{key}.json").read_text())[-200:]
    except (OSError, json.JSONDecodeError):
        return []


def save_history(key: str, questions: list[str]) -> None:
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        old = load_history(key)
        (HISTORY_DIR / f"{key}.json").write_text(json.dumps((old + [q for q in questions if q not in old])[-200:]))
    except OSError as exc:
        log.warning("Could not save question history: %s", exc)


def _too_similar(texts: list[str], history: list[str], threshold: float = 0.88) -> list[bool]:
    """True for each text that is a near-duplicate of a question in the history."""
    if not texts or not history:
        return [False] * len(texts)
    v = embeddings.embed(texts + history)
    sims = v[: len(texts)] @ v[len(texts):].T
    return list(sims.max(axis=1) >= threshold)


# ------------------------------------------------------------------ facts from the CV and the job
_BULLET = re.compile(r"^[\s\-•*●▪>·]+")
_DUTY = re.compile(r"\b(build|develop|design|maintain|analy[sz]e|manage|implement|collaborate|support|test|deploy|write|create|lead|own|"
                   r"improve|optimi[sz]e|ensure|integrate|troubleshoot|monitor|automate|research|prepare|coordinate|deliver|review|document)\w*", re.I)


def cv_highlights(profile: CandidateProfile, k: int = 10) -> list[str]:
    """Concrete lines from the CV's projects / experience sections (what the candidate says they did)."""
    lines = []
    action = re.compile(r"\b(built|build|developed|designed|led|created|implemented|improved|reduced|increased|deployed|wrote|ran|"
                        r"analy[sz]ed|organi[sz]ed|fine-tuned|trained|automated|managed|presented|integrated|migrated|optimi[sz]ed)\b", re.I)
    for sec in ("projects", "experience"):
        for raw in profile.sections.get(sec, "").splitlines():
            line = _BULLET.sub("", raw).strip(" .;")
            words = line.split()
            if not (6 <= len(words) <= 40) or re.search(r"@|\bwww\.|https?://", line):
                continue
            # skip job-title / date lines such as "Junior Web Developer, Folio3, Karachi (2024 - Present)"
            if re.search(r"\b(19|20)\d{2}\b", line) and len(words) < 12 and not action.search(line):
                continue
            has_skill, has_action = bool(skills.extract_skills(line)), bool(action.search(line))
            if not (has_action or (has_skill and len(words) >= 8)):
                continue
            specific = has_skill + bool(re.search(r"\d", line)) + 2 * has_action
            lines.append((specific, line))
    lines.sort(key=lambda x: -x[0])
    return list(dict.fromkeys(l for _, l in lines))[:k]


def job_duties(role: JobRole, k: int = 8) -> list[str]:
    """Sentences from the job description that describe what the person will do."""
    text = re.sub(r"\s+", " ", role.description)
    sents = re.split(r"(?<=[.!?;•])\s+|\s[-•]\s", text)
    out = []
    for s in sents:
        s = _BULLET.sub("", s).strip(" .;:")
        if 6 <= len(s.split()) <= 35 and _DUTY.search(s) and not re.search(r"\b(salary|benefit|equal opportunity|apply|visa|insurance)\b", s, re.I):
            out.append(s)
    return list(dict.fromkeys(out))[:k]


def _shorten(text: str, words: int = 18) -> str:
    w = text.split()
    return " ".join(w[:words]) + ("..." if len(w) > words else "")


# ------------------------------------------------------------------ offline question material
INTROS = [
    "Let's start. Please introduce yourself and tell me why you are interested in the {role} role.",
    "To begin, walk me through your background and what led you to apply for this {role} position.",
    "Tell me a little about yourself, and which part of your experience best prepares you for the {role} role.",
    "Before we get technical, how would you describe yourself in two minutes, and why {company_or_role}?",
    "Let's begin with your story: what have you studied and built so far, and where does the {role} role fit in?",
    "Start by telling me about the project you are proudest of, and how it connects to this {role} position.",
    "What attracted you to the {role} role, and what do you think you would bring to the team from day one?",
    "Give me a quick tour of your CV, highlighting the experience most relevant to a {role}.",
]
INTRO_REF = ("A strong introduction is concise (about a minute), covers education and the most relevant projects or experience, highlights "
             "two or three skills that match the role, and gives a genuine, specific reason for wanting this role.")

BEHAVIOURAL = [
    "Tell me about a time you faced a difficult problem in a project and how you solved it.",
    "Describe a situation where you disagreed with a teammate. How did you handle it?",
    "Tell me about a time you had to learn a new technology or skill quickly.",
    "Describe a time you missed a deadline or made a mistake. What did you do?",
    "Tell me about a time you had to explain something technical to someone without a technical background.",
    "Describe a project where the requirements changed halfway through. How did you adapt?",
    "Tell me about a time you took the lead on something without being asked.",
    "Describe a time you received critical feedback. What did you do with it?",
    "Tell me about the most challenging group project you have worked on and your role in it.",
    "Describe a time you had several deadlines at once. How did you prioritise?",
    "Tell me about a time you noticed a problem that others had missed.",
    "Describe a situation where you had to work with incomplete information to make a decision.",
    "Tell me about a time you helped a teammate who was struggling.",
    "Describe something you started that failed. What did you learn from it?",
    "Tell me about a time you improved a process or made something work better.",
    "Describe a time you had to persuade others to accept your idea.",
    "Tell me about a time you worked under real pressure. How did you keep the quality up?",
    "Describe a time you had to balance your studies with another major commitment.",
    "Tell me about a time you went beyond what the assignment or task required.",
    "Describe how you handled a situation where a team member was not contributing.",
]
def behavioural_pool() -> list[str]:
    """Built-in behavioural questions plus 150 from the AskedBefore dataset (prepared by scripts/prepare_data.py)."""
    extra = []
    path = config.PROCESSED / "behavioural_questions.csv"
    if path.exists():
        import pandas as pd

        extra = [q for q in pd.read_csv(path)["question"].astype(str) if q.endswith("?") or q.lower().startswith(("tell", "describe", "give"))]
    return list(dict.fromkeys(BEHAVIOURAL + extra))


BEHAVIOURAL_REF = ("A strong answer uses the STAR structure: a specific situation and task, the actions the candidate personally took, "
                   "and a concrete result with what they learned.")
CV_TEMPLATES = [
    "Your CV says: \"{line}\". Walk me through how you did that and what the hardest part was.",
    "I see on your CV: \"{line}\". What was your exact role there, and what would you do differently now?",
    "Tell me more about this from your CV: \"{line}\". What decisions did you make, and why?",
    "Let's talk about \"{line}\". What problem were you solving, and how did you measure success?",
    "Your CV mentions \"{line}\". If I asked a teammate about your contribution, what would they say?",
    "About \"{line}\" on your CV: what was technically the most interesting part?",
]
CV_REF = ("A strong answer explains the specific context, the candidate's own contribution, the technical decisions and trade-offs, "
          "and a concrete, ideally measurable, result.")
GAP_TEMPLATES = [
    "This role asks for {skill}, which I don't see on your CV. What do you know about it, and how would you get up to speed?",
    "The team uses {skill}. Have you had any exposure to it, and how would you learn it in your first month?",
    "{skill} is part of this job. How would you explain what it is used for, and what is your plan to learn it?",
    "Suppose you were asked to use {skill} next week. How would you prepare?",
    "How does {skill} relate to what you already know, and how quickly could you become productive with it?",
]
GAP_REF = ("A strong answer is honest about the current level, shows real understanding of what {skill} is for, connects it to "
           "existing skills, and gives a concrete learning plan with a timeline.")
SITUATIONAL_TEMPLATES = [
    "The job description says you would {duty}. How would you approach that in your first few weeks?",
    "One responsibility here is to {duty}. Walk me through how you would do it, step by step.",
    "Imagine your manager asks you to {duty}. What questions would you ask first, and what would you do?",
    "This role involves the need to {duty}. What experience or skills would you draw on?",
]
SITUATIONAL_REF = ("A strong answer breaks the task into clear steps, asks sensible clarifying questions, names the tools or skills "
                   "they would use, mentions how they would check quality, and relates it to their own experience.")


def _duty_phrase(duty: str) -> str:
    """Turn a job-description sentence into a verb phrase usable after 'you would'."""
    m = _DUTY.search(duty)
    phrase = duty[m.start():] if m else duty
    return _shorten(phrase[0].lower() + phrase[1:], 22).rstrip(".")


# ------------------------------------------------------------------ offline plan
def _plan_counts(n: int, has_gap: bool, has_cv: bool, has_duty: bool) -> dict[str, int]:
    n = max(3, n)
    counts = {"intro": 1, "behavioural": 1, "gap": 0, "cv": 0, "situational": 0}
    rest = n - 2
    if has_cv and rest > 2:
        counts["cv"] = max(1, round(n * 0.2)); rest -= counts["cv"]
    if has_gap and n >= 5:
        counts["gap"] = 1; rest -= 1
    if has_duty and n >= 7:
        counts["situational"] = 1; rest -= 1
    counts["technical"] = rest
    return counts


def mmr_bank_questions(bank: QuestionBank, facets: list[str], k: int, rng: random.Random, exclude: set[str], difficulty: str = "Mixed",
                       lam: float = 0.7) -> list[Question]:
    """Pick k bank questions covering several facets (skills) with maximal marginal relevance + a little randomness."""
    if k <= 0 or not facets:
        return []
    df = bank.df
    rel = np.max(bank._emb @ embeddings.embed(facets).T, axis=1)  # relevance to the closest facet
    ok = ~df["question"].isin(exclude).to_numpy()
    if difficulty in ("Easy", "Medium", "Hard") and (ok & (df["difficulty"] == difficulty).to_numpy()).sum() >= k:
        ok &= (df["difficulty"] == difficulty).to_numpy()
    cand = [i for i in np.argsort(-rel)[:60] if ok[i]]
    chosen: list[int] = []
    noise = {i: rng.uniform(0, 0.06) for i in cand}
    while cand and len(chosen) < k:
        def score(i):
            red = max((float(bank._emb[i] @ bank._emb[j]) for j in chosen), default=0.0)
            return lam * rel[i] - (1 - lam) * red + noise[i]
        best = max(cand, key=score)
        chosen.append(best)
        cand.remove(best)
    return [Question(text=df.at[i, "question"], kind="technical", category=df.at[i, "category"], difficulty=df.at[i, "difficulty"] or "Medium",
                     reference=df.at[i, "answer"], source="bank") for i in chosen]


def _offline_plan(profile: CandidateProfile, role: JobRole, match: MatchResult, bank: QuestionBank, n: int, difficulty: str,
                  history: list[str], rng: random.Random) -> list[Question]:
    seen = set(history)
    highlights = [h for h in cv_highlights(profile) if not any(h in q for q in seen)]
    duties = job_duties(role)
    gaps = [s for s in match.missing if skills.category_of(s) not in ("Business & Soft Skills",)]
    counts = _plan_counts(n, bool(gaps), bool(highlights), bool(duties))

    def fresh(options: list[str]) -> list[str]:
        new = [o for o in options if o not in seen]
        rng.shuffle(new)
        return new or rng.sample(options, len(options))

    company_or_role = f"{role.company}" if role.company else f"this {role.title} role"
    intro = fresh([t.format(role=role.title, company_or_role=company_or_role) for t in INTROS])[0]
    plan = [Question(intro, "intro", "Introduction", "Easy", INTRO_REF, "template")]

    cv_qs = []
    for line in rng.sample(highlights, min(counts["cv"], len(highlights))):
        cv_qs.append(Question(rng.choice(CV_TEMPLATES).format(line=_shorten(line, 16)), "cv", "Your CV", "Medium", CV_REF, "template"))
    gap_qs = []
    for s in rng.sample(gaps, min(counts["gap"], len(gaps))):
        gap_qs.append(Question(rng.choice(GAP_TEMPLATES).format(skill=s), "gap", s, "Medium", GAP_REF.format(skill=s), "template"))
    sit_qs = []
    for d in rng.sample(duties, min(counts["situational"], len(duties))):
        sit_qs.append(Question(rng.choice(SITUATIONAL_TEMPLATES).format(duty=_duty_phrase(d)), "situational", "Role scenario", "Medium",
                               SITUATIONAL_REF, "template"))
    # Technical topics depend on BOTH the job and this candidate: skills they share first, then the candidate's own strongest
    # technical skills, then the job's missing skills.
    tech_cv = [s for s in profile.skills if skills.category_of(s) not in ("Business & Soft Skills", "Other")]
    facets = match.matched[:5] + tech_cv[:4] + match.missing[:3] + role.skills
    facets = [s for s in dict.fromkeys(facets) if skills.category_of(s) not in ("Business & Soft Skills",)][:10] or [role.title]
    rng.shuffle(facets)
    n_tech = n - 2 - len(cv_qs) - len(gap_qs) - len(sit_qs)
    tech = mmr_bank_questions(bank, facets + [role.title], n_tech, rng, seen, difficulty)
    order = {"Easy": 0, "Medium": 1, "Hard": 2}
    tech.sort(key=lambda q: order.get(q.difficulty, 1))
    behav = Question(fresh(behavioural_pool())[0], "behavioural", "Behavioural", "Medium", BEHAVIOURAL_REF, "template")
    if not sit_qs and duties and rng.random() < 0.4:  # shorter interviews: sometimes close with a role scenario instead
        behav = Question(rng.choice(SITUATIONAL_TEMPLATES).format(duty=_duty_phrase(rng.choice(duties))), "situational", "Role scenario",
                         "Medium", SITUATIONAL_REF, "template")

    middle, personal = [], cv_qs + gap_qs
    rng.shuffle(personal)
    t = list(tech)
    while t or personal:
        if t:
            middle.append(t.pop(0))
        if personal:
            middle.append(personal.pop(0))
    return plan + middle + sit_qs + [behav]


# ------------------------------------------------------------------ LLM plan
STYLES = ["a friendly startup interview", "a structured corporate interview", "a technical deep-dive interview",
          "a graduate-scheme interview at a large company", "an interview with a small product team"]
FOCUSES = ["practical problem solving", "depth of understanding", "real project experience", "learning ability and growth",
           "communication and teamwork", "system thinking"]


def _llm_plan(llm: LLM, profile: CandidateProfile, role: JobRole, match: MatchResult, bank: QuestionBank, n: int, difficulty: str,
              history: list[str], rng: random.Random) -> list[Question]:
    style, focus = rng.choice(STYLES), rng.choice(FOCUSES)
    highlights = cv_highlights(profile)
    duties = job_duties(role)
    facets = list(dict.fromkeys(match.matched + match.missing + role.skills))[:10] or [role.title]
    inspiration = mmr_bank_questions(bank, [role.title] + facets, 6, rng, set(history))
    prompt = f"""Plan a spoken mock interview of exactly {n} main questions for this candidate and job. Make it feel like {style},
with extra attention to {focus}. Difficulty: {difficulty}.

CANDIDATE
{profile.brief(900)}
Concrete lines from the CV:
{chr(10).join('- ' + h for h in highlights[:8]) or '- (none found)'}

JOB: {role.title}{' at ' + role.company if role.company else ''}
{_shorten(role.description, 260)}
Duties mentioned: {'; '.join(duties[:6]) or 'not listed'}
Skills the job needs that the CV shows: {', '.join(match.matched[:10]) or 'none detected'}
Skills the job needs that the CV lacks: {', '.join(match.missing[:10]) or 'none detected'}

Optional inspiration from a software-engineering question bank (adapt, combine or ignore):
{chr(10).join('- ' + q.text for q in inspiration)}

Questions this candidate was already asked in earlier sessions - do NOT repeat them or ask near-identical ones:
{chr(10).join('- ' + h for h in history[-40:]) or '- (none)'}

Rules:
- Question 1 is a personalised opener (not always "introduce yourself"); the last question is behavioural or a role scenario.
- About 40% technical questions on the skills this job needs, at the right level for a student or fresh graduate.
- About 25% about specific projects or experience from the CV lines above, naming them.
- At least one question probing a missing skill, if any, in an encouraging way, and one scenario based on the job's duties.
- Every question must be specific to this candidate or this job; avoid generic textbook phrasing; no two questions on the same topic.
- For each question give 3 to 5 key points a strong answer should contain.

Return JSON: {{"questions": [{{"text": str, "kind": "intro"|"technical"|"cv"|"gap"|"behavioural"|"situational", "topic": str,
"difficulty": "Easy"|"Medium"|"Hard", "key_points": [str, ...]}}]}}"""
    payload = llm.complete_json(prompt, system=INTERVIEWER_SYSTEM, temperature=0.9, tier="smart")
    items = payload.get("questions", payload) if isinstance(payload, dict) else payload
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        text = str(it.get("text", "")).strip()
        points = [str(p).strip() for p in it.get("key_points", []) if str(p).strip()]
        if len(text) < 12 or not points:
            continue
        kind = it.get("kind") if it.get("kind") in KINDS else "technical"
        diff = it.get("difficulty") if it.get("difficulty") in ("Easy", "Medium", "Hard") else "Medium"
        out.append(Question(text, kind, str(it.get("topic", ""))[:40], diff, "A strong answer covers: " + "; ".join(points) + ".", "llm", points))
    keep = [q for q, dup in zip(out, _too_similar([q.text for q in out], history)) if not dup]
    return keep[:n]


# ------------------------------------------------------------------ public entry point
def build_interview(profile: CandidateProfile, role: JobRole, match: MatchResult, bank: QuestionBank, llm: LLM,
                    n_questions: int = 6, difficulty: str = "Mixed", seed: int | None = None,
                    history: list[str] | None = None) -> tuple[list[Question], list[str]]:
    """Return (questions, notes). ``history``: questions already asked to this candidate (avoided). Notes report fallbacks."""
    rng = random.Random(seed)
    history = history or []
    notes: list[str] = []
    plan: list[Question] = []
    if llm.available:
        try:
            plan = _llm_plan(llm, profile, role, match, bank, n_questions, difficulty, history, rng)
            if len(plan) < n_questions:
                notes.append(f"The LLM returned {len(plan)} usable questions; the rest come from the offline planner.")
        except LLMError as exc:
            notes.append(f"LLM planning failed ({str(exc)[:140]}); used the offline planner instead.")
    if len(plan) < n_questions:
        offline = _offline_plan(profile, role, match, bank, n_questions, difficulty, history + [q.text for q in plan], rng)
        if not plan:
            plan = offline
        else:
            have = {q.text for q in plan}
            extra = [q for q in offline if q.kind not in ("intro",) and q.text not in have]
            plan = plan[:-1] + extra[: n_questions - len(plan)] + plan[-1:]
    return plan[:n_questions], notes
