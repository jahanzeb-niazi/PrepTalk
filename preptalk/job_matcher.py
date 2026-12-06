"""Job search and CV-to-job matching (SBERT semantic similarity + skill overlap)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data, embeddings, skills
from .cv_parser import CandidateProfile


@dataclass
class JobRole:
    title: str
    description: str
    company: str = ""
    location: str = ""
    experience_level: str = ""
    skills: list[str] = field(default_factory=list)

    def brief(self, max_chars: int = 1500) -> str:
        head = self.title + (f" at {self.company}" if self.company else "")
        level = f" ({self.experience_level})" if self.experience_level else ""
        return f"{head}{level}\nRequired skills: {', '.join(self.skills[:20]) or 'not listed'}\n{' '.join(self.description.split())}"[:max_chars]


@dataclass
class MatchResult:
    overall: float  # 0-100
    semantic: float  # 0-100
    skill_coverage: float  # 0-100
    matched: list[str]
    missing: list[str]
    extra: list[str]


def make_role(title: str, description: str, **kw) -> JobRole:
    return JobRole(title=title.strip(), description=description.strip(), skills=skills.extract_skills(f"{title}\n{description}"), **kw)


class JobIndex:
    def __init__(self, jobs: pd.DataFrame):
        self.jobs = jobs
        self._emb = data.cached_embeddings("jobs", [data.job_text(r) for _, r in jobs.iterrows()])

    def search(self, query: str, k: int = 10) -> pd.DataFrame:
        """Semantic search with a boost for literal title hits."""
        q = query.strip()
        if not q:
            return self.jobs.head(k).assign(score=0.0)
        sims = self._emb @ embeddings.embed(q)[0]
        title_hit = self.jobs["title"].str.lower().str.contains(q.lower(), regex=False).to_numpy()
        scores = sims + 0.25 * title_hit
        top = np.argsort(-scores)[:k]
        return self.jobs.iloc[top].assign(score=scores[top])

    def recommend(self, profile: CandidateProfile, k: int = 10) -> pd.DataFrame:
        sims = self._emb @ embeddings.embed(profile.brief())[0]
        top = np.argsort(-sims)[:k]
        return self.jobs.iloc[top].assign(score=sims[top])

    def role(self, idx) -> JobRole:
        r = self.jobs.loc[idx]
        return make_role(r["title"], r["description"], company=r["company"], location=r["location"], experience_level=r["experience_level"])


def match(profile: CandidateProfile, role: JobRole) -> MatchResult:
    sim = float(embeddings.embed(profile.brief())[0] @ embeddings.embed(role.brief())[0])
    # MiniLM cosine for related CV/JD pairs sits roughly in 0.2-0.75; stretch to a readable scale.
    semantic = float(np.clip((sim - 0.15) / 0.60, 0, 1))
    have = {s.lower() for s in profile.skills}
    matched = [s for s in role.skills if s.lower() in have]
    missing = [s for s in role.skills if s.lower() not in have]
    need = {s.lower() for s in role.skills}
    extra = [s for s in profile.skills if s.lower() not in need]
    if role.skills:
        coverage = len(matched) / len(role.skills)
        overall = 0.55 * semantic + 0.45 * coverage
    else:
        coverage, overall = 0.0, semantic
    return MatchResult(round(overall * 100, 1), round(semantic * 100, 1), round(coverage * 100, 1), matched, missing, extra)
