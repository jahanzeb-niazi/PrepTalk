"""Retrieval over the Software Engineering Interview Questions dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, embeddings

DIFFICULTY_ORDER = ["Easy", "Medium", "Hard"]


class QuestionBank:
    def __init__(self, questions: pd.DataFrame):
        self.df = questions
        self._emb = data.cached_embeddings("questions", (questions["category"] + ": " + questions["question"]).tolist())

    def categories(self) -> list[str]:
        return sorted(c for c in self.df["category"].unique() if c)

    def retrieve(self, query: str, k: int, difficulty: str = "Mixed", exclude: set[str] | None = None, per_category: int = 2) -> pd.DataFrame:
        """Top-k questions for ``query``, limited per category so one topic cannot dominate."""
        sims = self._emb @ embeddings.embed(query)[0]
        mask = np.ones(len(self.df), dtype=bool)
        if difficulty in DIFFICULTY_ORDER:
            same = (self.df["difficulty"] == difficulty).to_numpy()
            if same.sum() >= k:
                mask &= same
        if exclude:
            mask &= ~self.df["question"].isin(exclude).to_numpy()
        picked, counts = [], {}
        for i in np.argsort(-sims):
            if not mask[i]:
                continue
            cat = self.df.at[i, "category"]
            if counts.get(cat, 0) >= per_category:
                continue
            counts[cat] = counts.get(cat, 0) + 1
            picked.append(i)
            if len(picked) == k:
                break
        if len(picked) < k:  # relax the category cap rather than return too few
            for i in np.argsort(-sims):
                if mask[i] and i not in picked:
                    picked.append(i)
                if len(picked) == k:
                    break
        return self.df.iloc[picked].assign(relevance=sims[picked])
