"""CV ingestion: file -> text -> structured candidate profile."""
from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass, field

from . import ner, skills

SECTION_HEADINGS = {
    "summary": ["summary", "profile", "objective", "about me", "career objective", "professional summary"],
    "education": ["education", "academic background", "qualifications", "academics", "education and training"],
    "experience": ["experience", "work experience", "professional experience", "employment", "work history", "internships", "internship"],
    "projects": ["projects", "academic projects", "personal projects", "final year project", "key projects"],
    "skills": ["skills", "technical skills", "core competencies", "technologies", "skill highlights", "highlights"],
    "certifications": ["certifications", "certificates", "courses", "awards", "achievements", "accomplishments"],
}
DEGREE_RE = re.compile(
    r"\b(Ph\.?D|M\.?Sc|B\.?Sc|M\.?S|B\.?S|B\.?E|B\.?Tech|M\.?Tech|MBA|BBA|BCS|MCS|BSCS|BSSE|BSAI|BSIT|"
    r"Bachelor(?:'s)?|Master(?:'s)?|Associate|Diploma|Intermediate|Matric|A-?Levels?|O-?Levels?|High School)\b[^\n]{0,90}",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{8,16}\d)")
LINK_RE = re.compile(r"(?:https?://|www\.)\S+|(?:linkedin\.com|github\.com)/\S+", re.IGNORECASE)
YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+){0,3}?\s*experience", re.IGNORECASE)
RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*(?:-|–|—|to)\s*((?:19|20)\d{2}|present|current|now)\b", re.IGNORECASE)


@dataclass
class CandidateProfile:
    raw_text: str = ""
    name: str = ""
    email: str = ""
    phone: str = ""
    links: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    organizations: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    experience_years: float = 0.0
    sections: dict[str, str] = field(default_factory=dict)
    category: str = ""
    category_confidence: float = 0.0
    ner_used: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("raw_text")
        d.pop("sections")
        return d

    def brief(self, max_chars: int = 1800) -> str:
        """Compact description used in LLM prompts and for semantic matching."""
        parts = []
        if self.category:
            parts.append(f"Field: {self.category}")
        if self.experience_years:
            parts.append(f"Experience: ~{self.experience_years:g} years")
        if self.education:
            parts.append("Education: " + "; ".join(self.education[:3]))
        if self.skills:
            parts.append("Skills: " + ", ".join(self.skills[:25]))
        if self.organizations:
            parts.append("Organisations: " + ", ".join(self.organizations[:6]))
        for key in ("summary", "projects", "experience"):
            if self.sections.get(key):
                parts.append(f"{key.title()}: " + " ".join(self.sections[key].split())[:500])
        return "\n".join(parts)[:max_chars]


def extract_text(data: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages)
        if not text.strip():
            raise ValueError("No selectable text found in this PDF (it may be a scanned image). Upload a text PDF, DOCX or TXT.")
        return text
    if name.endswith(".docx"):
        import docx

        doc = docx.Document(io.BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(c.text for c in row.cells))
        return "\n".join(lines)
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Use PDF, DOCX or TXT.")


def split_sections(text: str) -> dict[str, str]:
    lookup = {h: key for key, heads in SECTION_HEADINGS.items() for h in heads}
    sections: dict[str, list[str]] = {}
    current = "header"
    for line in text.splitlines():
        stripped = line.strip()
        probe = re.sub(r"[^a-z ]", "", stripped.lower()).strip()
        if probe in lookup and len(stripped) < 40:
            current = lookup[probe]
            continue
        sections.setdefault(current, []).append(stripped)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "".join(v).strip()}


def _guess_name(text: str, persons: list[str]) -> str:
    head = text[:400].lower()
    for p in persons:
        if p.lower() in head and 1 < len(p.split()) <= 4:
            return p
    for line in text.splitlines()[:6]:
        line = line.strip()
        words = line.split()
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z][A-Za-z.'-]*", w) for w in words):
            if not any(w.lower() in {"resume", "curriculum", "vitae", "cv", "engineer", "developer", "manager", "analyst", "student", "profile", "summary",
                                                       "administrator", "associate", "assistant", "specialist", "consultant", "director", "officer", "coordinator",
                                                       "executive", "intern", "teacher", "accountant", "designer", "chef", "hr", "supervisor", "representative", "advocate"} for w in words):
                return line.title() if line.isupper() else line
    return ""


def _experience_years(text: str, experience_section: str) -> float:
    stated = [int(m) for m in YEARS_RE.findall(text) if int(m) < 45]
    if stated:
        return float(max(stated))
    from datetime import date

    total = 0
    for start, end in RANGE_RE.findall(experience_section):
        end_year = date.today().year if not end.isdigit() else int(end)
        if 0 <= end_year - int(start) < 45:
            total += max(end_year - int(start), 0)
    return float(min(total, 40))


def _real_orgs(orgs: list[str]) -> list[str]:
    """BERT-NER tags many technologies and CV headings as ORG; drop those."""
    noise = {"cgpa", "gpa", "course", "courses", "cv", "resume", "skills", "university", "college", "company"}
    return [o for o in orgs if not skills.extract_skills(o) and o.lower() not in noise]


def parse_cv(text: str, use_ner: bool = True) -> CandidateProfile:
    text = re.sub(r"[ \t]+", " ", text.replace("\r", "\n")).strip()
    sections = split_sections(text)
    entities = ner.extract_entities(text) if use_ner else {"PER": [], "ORG": [], "LOC": [], "MISC": []}

    education = []
    for m in DEGREE_RE.finditer(sections.get("education", "") or text):
        item = " ".join(m.group(0).split()).strip(" ,;|")
        if len(item) > 6 and item.lower() not in {e.lower() for e in education}:
            education.append(item)

    email = EMAIL_RE.search(text)
    phone = PHONE_RE.search(text[:1500])
    return CandidateProfile(
        raw_text=text,
        name=_guess_name(text, entities["PER"]),
        email=email.group(0) if email else "",
        phone=phone.group(0).strip() if phone else "",
        links=list(dict.fromkeys(LINK_RE.findall(text)))[:5],
        skills=skills.extract_skills(text),
        education=education[:5],
        organizations=_real_orgs(entities["ORG"])[:12],
        locations=entities["LOC"][:6],
        experience_years=_experience_years(text, sections.get("experience", "")),
        sections=sections,
        ner_used=use_ner and ner.available(),
    )
