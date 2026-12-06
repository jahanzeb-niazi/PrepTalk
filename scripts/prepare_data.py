"""Turn the raw Kaggle downloads in data/raw/ into the compact files the app loads from data/processed/.

    python scripts/prepare_data.py [--max-jobs 8000] [--all-jobs]

Outputs
    jobs.csv               cleaned LinkedIn postings (sampled, tech roles kept preferentially)
    questions.csv          SE interview questions with reference answers
    sample_resumes.csv     a few resumes per category for the "Try a sample CV" tab
    *_<hash>.npy           pre-computed SBERT embeddings so the app starts fast
Each dataset is optional: whatever is missing is skipped and the app keeps using its bundled samples.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preptalk import config, data, embeddings  # noqa: E402

TECH_RE = re.compile(
    r"software|developer|engineer|data|machine learning|\bai\b|\bml\b|devops|cloud|qa\b|test|analyst|programmer|web|mobile|android|ios|"
    r"security|network|database|full.?stack|front.?end|back.?end|python|java|intern|graduate|junior|entry",
    re.I,
)


def find(folder: Path, pattern: str) -> Path | None:
    hits = sorted(folder.rglob(pattern), key=lambda p: p.stat().st_size, reverse=True) if folder.exists() else []
    return hits[0] if hits else None


def read_csv(path: Path, **kw) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def col(df: pd.DataFrame, *candidates: str) -> str | None:
    lookup = {re.sub(r"[^a-z]", "", c.lower()): c for c in df.columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    return None


def clean(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip() if pd.notna(text) else ""


def save_embeddings(name: str, texts: list[str]) -> None:
    vectors = data.cached_embeddings(name, texts)  # writes into data/cache; move next to the csv
    for f in config.CACHE.glob(f"{name}_*.npy"):
        f.replace(config.PROCESSED / f.name)
    print(f"   embeddings: {vectors.shape}")


def prepare_jobs(max_jobs: int, all_jobs: bool) -> None:
    path = find(config.RAW / "jobs", "postings.csv") or find(config.RAW / "jobs", "job_postings.csv")
    if not path:
        return print("jobs: postings.csv not found, skipped")
    df = read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "job_id": df[col(df, "jobid")].astype(str),
        "title": df[col(df, "title")].map(clean),
        "company": df[col(df, "companyname")].map(clean) if col(df, "companyname") else "",
        "location": df[col(df, "location")].map(clean) if col(df, "location") else "",
        "experience_level": df[col(df, "formattedexperiencelevel")].map(clean) if col(df, "formattedexperiencelevel") else "",
        "description": df[col(df, "description")].map(clean),
    })
    out = out[(out["title"].str.len() > 2) & (out["description"].str.len() > 200)]
    out = out.drop_duplicates(subset=["title", "company"]).drop_duplicates(subset=["description"])
    if not all_jobs:
        tech = out[out["title"].str.contains(TECH_RE)]
        other = out.drop(tech.index)
        n_tech = min(len(tech), int(max_jobs * 0.7))
        out = pd.concat([tech.sample(n_tech, random_state=42), other.sample(min(len(other), max_jobs - n_tech), random_state=42)])
    out["description"] = out["description"].str[:4000]
    out = out.reset_index(drop=True)
    out.to_csv(config.PROCESSED / "jobs.csv", index=False)
    print(f"jobs: {len(out)} postings from {path.name}")

    save_embeddings("jobs", [data.job_text(r) for _, r in data.load_jobs().iterrows()])


def prepare_questions() -> None:
    """Build the question bank from all question datasets that are present.

    Kaggle Software Engineering Interview Questions (with difficulty) + Shlok307 Interview Q&A (HF, CC-BY-4.0, AI / web /
    programming) + juasdexter Interview Questions (HF, Apache-2.0, Java / PHP, with difficulty). Exact and near-duplicate
    questions (Sentence-BERT cosine >= 0.93) are removed. Questions without a difficulty label get one from the trained
    difficulty classifier (scripts/train_difficulty.py). Behavioural questions from AskedBefore (HF, CC-BY-4.0) are saved
    separately to widen the behavioural pool.
    """
    import numpy as np

    frames = []
    path = find(config.RAW / "questions", "*.csv")
    if path:
        df = read_csv(path)
        frames.append(pd.DataFrame({"question": df[col(df, "question")].map(clean), "answer": df[col(df, "answer")].map(clean),
                                    "category": df[col(df, "category")].map(clean), "difficulty": df[col(df, "difficulty")].map(clean).str.title(),
                                    "source": "Kaggle SE"}))
    extra = config.RAW / "extra_questions"
    shlok = extra / "shlok307_interview_questions.parquet"
    if shlok.exists():
        d = pd.read_parquet(shlok)
        names = {"Ai": "AI & Machine Learning", "Web_Development": "Web Development", "General_Programming": "General Programming"}
        frames.append(pd.DataFrame({"question": d["question"].map(clean).str.replace(r"^\d+\.\s*", "", regex=True), "answer": d["answer"].map(clean),
                                    "category": d["domain"].map(lambda x: names.get(x, x)), "difficulty": "", "source": "Shlok307"}))
    juas = extra / "juasdexter_interview_questions.csv"
    if juas.exists():
        d = read_csv(juas)
        frames.append(pd.DataFrame({"question": d["question"].map(clean), "answer": d["answer"].map(clean), "category": d["language"].map(clean),
                                    "difficulty": d["level"].map(clean).str.title(), "source": "juasdexter"}))
    if not frames:
        return print("questions: no question dataset found, skipped")
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["question"].str.len() > 8) & (out["answer"].str.len() > 15)]
    out = out.drop_duplicates(subset=out["question"].str.lower().name if False else "question").reset_index(drop=True)
    out = out[~out["question"].str.lower().duplicated()].reset_index(drop=True)
    emb = embeddings.embed(out["question"].tolist())
    keep = np.ones(len(out), dtype=bool)
    for i in range(len(out)):  # drop near-duplicates, keeping the first (Kaggle first, so its curated answers win)
        if keep[i]:
            dup = np.flatnonzero((emb[i + 1:] @ emb[i]) >= 0.93) + i + 1
            keep[dup] = False
    out = out[keep].reset_index(drop=True)
    from preptalk.ml import difficulty

    missing = ~out["difficulty"].isin(["Easy", "Medium", "Hard"])
    out["difficulty_source"] = np.where(missing, "predicted" if difficulty.available() else "default", "dataset")
    out.loc[missing, "difficulty"] = difficulty.predict(out.loc[missing, "question"].tolist())
    out.to_csv(config.PROCESSED / "questions.csv", index=False)
    print(f"questions: {len(out)} unique ({out['source'].value_counts().to_dict()}), difficulty {out['difficulty'].value_counts().to_dict()}, "
          f"{int(missing.sum())} difficulties predicted")
    loaded = data.load_questions()
    save_embeddings("questions", (loaded["category"] + ": " + loaded["question"]).tolist())

    asked = extra / "askedbefore_cs_interview_questions.csv"
    if asked.exists():
        a = read_csv(asked)
        beh = a[a["subject"] == "Behavioral / HR"]["question"].map(clean)
        beh = beh[beh.str.len() > 15].drop_duplicates()
        pd.DataFrame({"question": beh}).to_csv(config.PROCESSED / "behavioural_questions.csv", index=False)
        print(f"behavioural questions: {len(beh)} from AskedBefore")


def prepare_resumes() -> None:
    path = find(config.RAW / "resumes", "Resume.csv")
    if not path:
        return print("resumes: Resume.csv not found, skipped")
    df = read_csv(path)
    text_col, cat_col, id_col = col(df, "resumestr"), col(df, "category"), col(df, "id")
    df = df[[id_col, cat_col, text_col]].dropna()
    df.columns = ["id", "category", "text"]
    df["text"] = df["text"].map(lambda t: re.sub(r"[ \t]{2,}", "\n", str(t)).strip())
    samples = df.groupby("category", group_keys=False).head(3)
    samples.to_csv(config.PROCESSED / "sample_resumes.csv", index=False)

    print(f"resumes: {len(samples)} sample CVs for the UI (the classifier is trained by scripts/train_cv_classifier.py)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-jobs", type=int, default=8000)
    ap.add_argument("--all-jobs", action="store_true", help="keep every posting (120k+; slow to embed on CPU)")
    args = ap.parse_args()
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    prepare_questions()
    prepare_resumes()
    prepare_jobs(args.max_jobs, args.all_jobs)
    print("Done. Next: scripts/train_cv_classifier.py and scripts/train_answer_scorer.py")


if __name__ == "__main__":
    main()
