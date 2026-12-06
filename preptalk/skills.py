"""Skill gazetteer and extraction.

BERT-NER (CoNLL-03 labels) finds people, organisations and places but has no
SKILL label, so skills are matched against a curated taxonomy. Call
``register_vocabulary`` to extend it with your own skill names.
"""
from __future__ import annotations

import re
from functools import lru_cache

TAXONOMY: dict[str, list[str]] = {
    "Languages": [
        "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C", "Go", "Rust", "Kotlin",
        "Swift", "PHP", "Ruby", "Scala", "R", "MATLAB", "Dart", "SQL", "Bash", "HTML", "CSS",
    ],
    "Web & Mobile": [
        "React", "Angular", "Vue", "Next.js", "Node.js", "Express", "Django", "Flask", "FastAPI",
        "Spring Boot", "ASP.NET", ".NET", "Laravel", "Flutter", "React Native", "Android", "iOS",
        "REST API", "GraphQL", "Tailwind", "Bootstrap", "jQuery", "WordPress",
    ],
    "Data & AI": [
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision", "Data Analysis",
        "Data Science", "Statistics", "TensorFlow", "PyTorch", "Keras", "scikit-learn", "Pandas",
        "NumPy", "OpenCV", "Hugging Face", "Transformers", "LLM", "RAG", "LangChain", "Spark",
        "Hadoop", "Airflow", "ETL", "Power BI", "Tableau", "Excel", "Data Visualization",
        "Time Series", "Reinforcement Learning", "Generative AI", "Prompt Engineering",
    ],
    "Databases": [
        "MySQL", "PostgreSQL", "MongoDB", "SQLite", "Oracle", "SQL Server", "Redis", "Firebase",
        "Elasticsearch", "Cassandra", "DynamoDB", "Snowflake", "BigQuery",
    ],
    "Cloud & DevOps": [
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "Jenkins", "CI/CD",
        "GitHub Actions", "Linux", "Git", "Ansible", "Microservices", "Nginx", "Serverless",
    ],
    "CS Fundamentals": [
        "Data Structures", "Algorithms", "OOP", "Operating Systems", "Computer Networks",
        "DBMS", "System Design", "Design Patterns", "Multithreading", "Distributed Systems",
        "Unit Testing", "Agile", "Scrum", "Software Testing", "Cybersecurity", "Cryptography",
        "Embedded Systems", "API Design", "Debugging",
    ],
    "Business & Soft Skills": [
        "Communication", "Leadership", "Teamwork", "Problem Solving", "Project Management",
        "Time Management", "Presentation", "Customer Service", "Sales", "Marketing", "SEO",
        "Accounting", "Financial Analysis", "Budgeting", "Recruitment", "Negotiation",
        "Content Writing", "Research", "Teaching", "Public Speaking", "Critical Thinking",
    ],
    "Design": ["Figma", "Adobe Photoshop", "Illustrator", "UI/UX", "Wireframing", "Canva", "AutoCAD"],
}

# alias (lower case) -> canonical skill
ALIASES: dict[str, str] = {
    "js": "JavaScript", "ts": "TypeScript", "golang": "Go", "nodejs": "Node.js", "node": "Node.js",
    "reactjs": "React", "react.js": "React", "vuejs": "Vue", "vue.js": "Vue", "nextjs": "Next.js",
    "ml": "Machine Learning", "dl": "Deep Learning", "natural language processing": "NLP",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "postgres": "PostgreSQL",
    "mongo": "MongoDB", "k8s": "Kubernetes", "amazon web services": "AWS",
    "google cloud": "GCP", "google cloud platform": "GCP", "microsoft azure": "Azure",
    "object oriented programming": "OOP", "object-oriented programming": "OOP",
    "object oriented": "OOP", "dsa": "Data Structures", "restful": "REST API", "rest": "REST API",
    "rest apis": "REST API", "restful apis": "REST API", "ci cd": "CI/CD", "cicd": "CI/CD",
    "powerbi": "Power BI", "ms excel": "Excel", "microsoft excel": "Excel", "photoshop": "Adobe Photoshop",
    "ux": "UI/UX", "ui": "UI/UX", "large language models": "LLM", "llms": "LLM",
    "retrieval augmented generation": "RAG", "huggingface": "Hugging Face", "tensorflow 2": "TensorFlow",
    "spring": "Spring Boot", "dotnet": ".NET", "asp.net core": "ASP.NET", "unit tests": "Unit Testing",
    "testing": "Software Testing", "networking": "Computer Networks", "os": "Operating Systems",
    "database management": "DBMS", "databases": "DBMS", "team work": "Teamwork",
    "problem-solving": "Problem Solving", "data analytics": "Data Analysis", "version control": "Git",
    "github": "Git", "gitlab": "Git", "opencv": "OpenCV", "computer networking": "Computer Networks",
}

# Single letters and common English words need a stricter, case-sensitive match.
_STRICT = {"C", "R", "Go", "Dart", "Swift", "Excel", "Research", "Sales", "Express", "Spark", "Oracle", "Rust", "Scala"}

_extra_vocab: set[str] = set()


def register_vocabulary(skills: list[str]) -> None:
    """Add extra skill names to the gazetteer."""
    for s in skills:
        s = str(s).strip()
        if 2 < len(s) <= 40:
            _extra_vocab.add(s)
    _patterns.cache_clear()


def category_of(skill: str) -> str:
    for cat, items in TAXONOMY.items():
        if skill in items:
            return cat
    return "Other"


def _boundary(term: str, strict: bool = False) -> str:
    # \b fails next to symbols such as "+" or "#", so use explicit lookarounds.
    # Strict terms are also ordinary words, so reject hyphenated uses such as "go-to".
    return r"(?<![A-Za-z0-9+#])" + re.escape(term) + (r"(?![A-Za-z0-9+#-])" if strict else r"(?![A-Za-z0-9+#])")


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[re.Pattern, str]]:
    out: list[tuple[re.Pattern, str]] = []
    canon = [s for items in TAXONOMY.values() for s in items] + sorted(_extra_vocab)
    seen: set[str] = set()
    for skill in canon:
        if skill.lower() in seen:
            continue
        seen.add(skill.lower())
        strict = skill in _STRICT
        out.append((re.compile(_boundary(skill, strict), 0 if strict else re.IGNORECASE), skill))
    for alias, skill in ALIASES.items():
        flags = 0 if len(alias) <= 2 else re.IGNORECASE
        term = alias.upper() if len(alias) <= 2 else alias
        out.append((re.compile(_boundary(term), flags), skill))
    return out


def extract_skills(text: str) -> list[str]:
    """Return canonical skills mentioned in ``text``, most frequent first."""
    if not text:
        return []
    counts: dict[str, int] = {}
    for pattern, skill in _patterns():
        n = len(pattern.findall(text))
        if n:
            counts[skill] = counts.get(skill, 0) + n
    # "C" matches inside "C++"/"C#" only via lookarounds, but guard obvious noise.
    if "C" in counts and not re.search(r"(?<![A-Za-z0-9+#])C(?:\s+(?:programming|language)|\s*[,/|]|\s*$)", text, re.M):
        counts.pop("C")
    return sorted(counts, key=lambda s: (-counts[s], s))


def group_by_category(skills: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for s in skills:
        grouped.setdefault(category_of(s), []).append(s)
    return grouped
