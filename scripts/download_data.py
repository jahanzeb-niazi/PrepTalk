"""Download the project datasets into data/raw/.

Default: Resume Dataset, LinkedIn Job Postings, SE Interview Questions (Kaggle, public) and, from Hugging Face (open
licences): Mohler ASAG, SciEntsBank and Beetle (graded answers), speechocean762 (expert-rated speech) and three interview
question sets (Shlok307, juasdexter, AskedBefore). ASAP-SAS is optional (`asap`) and was replaced by Mohler.

The three public datasets download without an account. ASAP-SAS is a competition and needs Kaggle credentials
(kaggle.json in ~/.kaggle/, or KAGGLE_USERNAME and KAGGLE_KEY) and the rules accepted once at
https://www.kaggle.com/c/asap-sas . Manual alternative: download train.tsv from the competition's Data tab and
save it as data/raw/asap/train.tsv

    python scripts/download_data.py            # the four default datasets
    python scripts/download_data.py resumes    # any of: resumes jobs questions mohler scientsbank beetle speechocean762 extra_questions asap
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preptalk import config  # noqa: E402

DATASETS = {
    # Kaggle (public datasets download without an account)
    "resumes": ("dataset", "snehaanbhawal/resume-dataset"),
    "jobs": ("dataset", "arshkon/linkedin-job-postings"),
    "questions": ("dataset", "syedmharis/software-engineering-interview-questions-dataset"),
    # Hugging Face (open licences, no account)
    "mohler": ("huggingface", ["https://huggingface.co/datasets/nkazi/MohlerASAG/resolve/main/data/cleaned-oe-00001.parquet"]),
    "scientsbank": ("huggingface", ["https://huggingface.co/datasets/nkazi/SciEntsBank/resolve/main/data/" + f + ".parquet"
                                    for f in ("train-00001", "test-ua-00001", "test-uq-00001", "test-ud-00001")]),
    "beetle": ("huggingface", ["https://huggingface.co/datasets/nkazi/Beetle/resolve/main/data/" + f + ".parquet" for f in ("train-00001", "test-ua-00001", "test-uq-00001")]),
    "speechocean762": ("huggingface", ["https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/data/train-00000-of-00001.parquet",
                                       "https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/data/test-00000-of-00001.parquet"]),
    "extra_questions": ("huggingface", ["https://huggingface.co/datasets/Shlok307/Interview_questions/resolve/main/data/train-00000-of-00001.parquet",
                                        "https://huggingface.co/datasets/juasdexter/interview_questions/resolve/main/interview_questions.csv",
                                        "https://huggingface.co/datasets/adithegod/asked_before_cs_interview_questions/resolve/main/askedbefore_cs_interview_questions.csv"]),
    # Optional: the originally planned ASAP-SAS competition data (needs accepted Kaggle rules; replaced by Mohler).
    "asap": ("competition", "asap-sas"),
}
DEFAULT = ["resumes", "jobs", "questions", "mohler", "scientsbank", "beetle", "speechocean762", "extra_questions"]
# Local file names for the Hugging Face downloads (the loaders expect these)
RENAME = {"speechocean762": {"train-00000-of-00001.parquet": "train.parquet", "test-00000-of-00001.parquet": "test.parquet"},
          "extra_questions": {"train-00000-of-00001.parquet": "shlok307_interview_questions.parquet",
                              "interview_questions.csv": "juasdexter_interview_questions.csv"}}


def main(names: list[str]) -> int:
    import kagglehub

    failed = []
    for name in names or DEFAULT:
        kind, handle = DATASETS[name]
        target = config.RAW / name
        print(f"-> {name}: {handle}")
        try:
            if kind == "huggingface":
                import requests

                target.mkdir(parents=True, exist_ok=True)
                for url in handle:
                    fname = url.rsplit("/", 1)[1]
                    r = requests.get(url, timeout=900)
                    r.raise_for_status()
                    (target / RENAME.get(name, {}).get(fname, fname)).write_bytes(r.content)
                print(f"   saved to {target}")
                continue
            src = kagglehub.competition_download(handle) if kind == "competition" else kagglehub.dataset_download(handle)
            shutil.copytree(src, target, dirs_exist_ok=True)
            print(f"   saved to {target}")
        except Exception as exc:
            failed.append(name)
            print(f"   FAILED: {exc}")
    if failed:
        print(f"\nCould not download: {', '.join(failed)}. You can also download manually from Kaggle and unzip into data/raw/<name>/.")
    return 1 if failed else 0


if __name__ == "__main__":
    bad = [a for a in sys.argv[1:] if a not in DATASETS]
    if bad:
        sys.exit(f"Unknown dataset(s) {bad}; choose from {list(DATASETS)}")
    sys.exit(main(sys.argv[1:]))
