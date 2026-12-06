"""Currently open job postings from live job APIs.

The LinkedIn Kaggle dataset is a 2023-24 snapshot, so every posting in it has closed. Recommendations therefore
come from live sources, and a posting is shown only if it is OPEN:
    - published within the last ``max_age_days`` (default 30), and
    - its expiry date, when the source provides one, is in the future, and
    - for remote jobs, candidates in Pakistan are allowed to apply (worldwide / Asia / APAC / Pakistan).

Sources (each optional; results are merged, de-duplicated and ranked by Sentence-BERT similarity to the CV):
    JSearch   (RapidAPI, env RAPIDAPI_KEY)   - Google Jobs / LinkedIn / Indeed postings in Pakistan cities
    Jooble    (env JOOBLE_API_KEY)           - job board aggregator with Pakistani listings
    Himalayas (no key; env HIMALAYAS_API_KEY raises the rate limit) - remote jobs with expiry dates
    Jobicy    (no key)                       - remote jobs
    Remotive  (no key)                       - remote jobs (small free feed, 24 h delayed)
Each source's terms require crediting it and linking to the original posting, which the UI does. Responses are
cached on disk for a few hours so the free APIs are not called more than their terms allow.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import requests

from . import config

log = logging.getLogger(__name__)
CACHE_DIR = config.CACHE / "live_jobs"
CACHE_TTL_S = 6 * 3600
TIMEOUT = 20
UA = {"User-Agent": "PrepTalk-student-project/1.0"}
PK_CITIES = ["Pakistan", "Islamabad", "Lahore", "Karachi", "Rawalpindi", "Peshawar", "Faisalabad", "Multan", "Quetta"]
# Remote-job location labels that include candidates in Pakistan.
OPEN_TO_PK = re.compile(r"\b(worldwide|anywhere|global|asia|apac|pakistan|south asia|emea|remote)\b", re.I)


@dataclass
class LiveJob:
    title: str
    company: str
    location: str
    description: str
    url: str
    source: str
    posted: str  # ISO date (UTC)
    expires: str = ""  # ISO date or ""
    remote: bool = False
    score: float = 0.0
    level: str = ""  # predicted seniority (entry / associate / senior) from the trained LinkedIn model
    level_confidence: float = 0.0
    suitability: float = -1.0  # P(entry) + 0.5 P(associate); -1 when the model is unavailable

    def age_days(self) -> int:
        try:
            return max(0, (datetime.now(timezone.utc) - datetime.fromisoformat(self.posted)).days)
        except ValueError:
            return -1

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ helpers
def _strip_html(text: str, limit: int = 4000) -> str:
    text = re.sub(r"<(br|/p|/li|/h\d)[^>]*>", "\n", str(text or ""), flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()[:limit]


def _parse_time(value) -> datetime | None:
    """Accept epoch seconds/milliseconds, ISO strings with or without timezone. Returns aware UTC datetime."""
    if value in (None, "", 0):
        return None
    try:
        if isinstance(value, (int, float)) or (isinstance(value, str) and value.isdigit()):
            v = float(value)
            return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc)
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


_failed_at: dict[str, float] = {}
FAIL_BACKOFF_S = 600


def _cached_get(key: str, fetch) -> list[dict]:
    """Disk cache around a fetch() returning JSON-serialisable rows. After a failure the source is not retried for 10 minutes."""
    source = key.split("|", 1)[0]
    if time.time() - _failed_at.get(source, 0) < FAIL_BACKOFF_S:
        raise RuntimeError("request limit reached recently (rate limit); waiting before retrying")
    path = CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".json")
    if path.exists() and time.time() - path.stat().st_mtime < CACHE_TTL_S:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    try:
        rows = fetch()
    except Exception:
        _failed_at[source] = time.time()
        raise
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
    except OSError:
        pass
    return rows


def _is_open(posted: datetime | None, expires: datetime | None, max_age_days: int) -> bool:
    now = datetime.now(timezone.utc)
    if posted is None or posted < now - timedelta(days=max_age_days) or posted > now + timedelta(days=1):
        return False
    return expires is None or expires > now


def _job(title, company, location, desc, url, source, posted, expires=None, remote=False) -> LiveJob:
    title = re.sub(r"[^\w\s.,;:!?'()/&+#%-]", "", str(title or "")).strip(" -|")  # job boards put emoji in titles
    return LiveJob(title=str(title or "").strip(), company=str(company or "").strip(), location=str(location or "").strip(),
                   description=_strip_html(desc), url=str(url or ""), source=source, posted=posted.isoformat(),
                   expires=expires.isoformat() if expires else "", remote=remote)


# ------------------------------------------------------------------ providers
def jsearch(query: str, city: str, max_age_days: int) -> list[LiveJob]:
    key = os.getenv("RAPIDAPI_KEY") or os.getenv("JSEARCH_API_KEY")
    if not key:
        return []
    where = "Pakistan" if city == "Pakistan" else f"{city}, Pakistan"

    def fetch():
        r = requests.get("https://jsearch.p.rapidapi.com/search", timeout=TIMEOUT,
                         headers={"X-RapidAPI-Key": key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"},
                         params={"query": f"{query} jobs in {where}", "page": 1, "num_pages": 1, "country": "pk",
                                 "date_posted": "month" if max_age_days >= 7 else "week"})
        r.raise_for_status()
        return r.json().get("data", [])

    out = []
    for j in _cached_get(f"jsearch|{query}|{where}|{max_age_days}", fetch):
        posted = _parse_time(j.get("job_posted_at_timestamp") or j.get("job_posted_at_datetime_utc"))
        expires = _parse_time(j.get("job_offer_expiration_timestamp") or j.get("job_offer_expiration_datetime_utc"))
        if _is_open(posted, expires, max_age_days):
            loc = ", ".join(x for x in [j.get("job_city"), j.get("job_country")] if x)
            out.append(_job(j.get("job_title"), j.get("employer_name"), loc, j.get("job_description"),
                            j.get("job_apply_link") or j.get("job_google_link"), "JSearch", posted, expires, bool(j.get("job_is_remote"))))
    return out


def jooble(query: str, city: str, max_age_days: int) -> list[LiveJob]:
    key = os.getenv("JOOBLE_API_KEY")
    if not key:
        return []

    def fetch():
        r = requests.post(f"https://jooble.org/api/{key}", json={"keywords": query, "location": city}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json().get("jobs", [])

    out = []
    for j in _cached_get(f"jooble|{query}|{city}|{max_age_days}", fetch):
        posted = _parse_time(j.get("updated"))
        if _is_open(posted, None, max_age_days):
            out.append(_job(j.get("title"), j.get("company"), j.get("location"), j.get("snippet"), j.get("link"), "Jooble", posted))
    return out


def himalayas(query: str, max_age_days: int) -> list[LiveJob]:
    headers = dict(UA)
    if os.getenv("HIMALAYAS_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['HIMALAYAS_API_KEY']}"

    def fetch():
        r = requests.get("https://himalayas.app/jobs/api/search", timeout=TIMEOUT, headers=headers,
                         params={"q": query, "country": "PK", "worldwide": "true", "limit": 20})
        r.raise_for_status()
        data = r.json()
        if data.get("errors"):
            raise RuntimeError(str(data["errors"])[:200])
        return data.get("jobs", [])

    out = []
    for j in _cached_get(f"himalayas|{query}", fetch):
        locs = j.get("locationRestrictions") or []
        if locs and not any("pakistan" in str(x).lower() for x in locs):
            continue
        posted, expires = _parse_time(j.get("pubDate")), _parse_time(j.get("expiryDate"))
        if _is_open(posted, expires, max_age_days):
            out.append(_job(j.get("title"), j.get("companyName"), ", ".join(locs) or "Remote (worldwide)", j.get("description") or j.get("excerpt"),
                            j.get("applicationLink") or j.get("guid"), "Himalayas", posted, expires, True))
    return out


def jobicy(query: str, max_age_days: int) -> list[LiveJob]:
    tag = re.sub(r"[^a-z0-9+#. -]", "", query.lower()).strip()

    def fetch():
        r = requests.get("https://jobicy.com/api/v2/remote-jobs", timeout=TIMEOUT, headers=UA, params={"count": 50, "tag": tag})
        r.raise_for_status()
        return r.json().get("jobs", [])

    out = []
    for j in _cached_get(f"jobicy|{tag}", fetch):
        geo = str(j.get("jobGeo", ""))
        if not OPEN_TO_PK.search(geo):
            continue
        posted = _parse_time(j.get("pubDate"))
        if _is_open(posted, None, max_age_days):
            out.append(_job(j.get("jobTitle"), j.get("companyName"), f"Remote ({geo})", j.get("jobDescription") or j.get("jobExcerpt"),
                            j.get("url"), "Jobicy", posted, None, True))
    return out


def remotive(query: str, max_age_days: int) -> list[LiveJob]:
    def fetch():
        r = requests.get("https://remotive.com/api/remote-jobs", timeout=TIMEOUT, headers=UA, params={"search": query})
        r.raise_for_status()
        return r.json().get("jobs", [])

    out = []
    for j in _cached_get(f"remotive|{query}", fetch):
        loc = str(j.get("candidate_required_location", ""))
        if not OPEN_TO_PK.search(loc):
            continue
        posted = _parse_time(j.get("publication_date"))
        if _is_open(posted, None, max_age_days):
            out.append(_job(j.get("title"), j.get("company_name"), f"Remote ({loc})", j.get("description"), j.get("url"), "Remotive", posted, None, True))
    return out


def available_sources() -> dict[str, bool]:
    return {"JSearch (Pakistan)": bool(os.getenv("RAPIDAPI_KEY") or os.getenv("JSEARCH_API_KEY")),
            "Jooble (Pakistan)": bool(os.getenv("JOOBLE_API_KEY")),
            "Himalayas (remote)": True, "Jobicy (remote)": True, "Remotive (remote)": True}


def search(query: str, city: str = "Pakistan", include_remote: bool = True, max_age_days: int = 30) -> tuple[list[LiveJob], list[str]]:
    """Open jobs for ``query``. Returns (jobs, notes); notes explain sources that failed or are not configured."""
    query = query.strip()
    if not query:
        return [], ["Enter a job title or skill."]
    calls = [("JSearch", lambda: jsearch(query, city, max_age_days)), ("Jooble", lambda: jooble(query, city, max_age_days))]
    if include_remote:
        calls += [("Himalayas", lambda: himalayas(query, max_age_days)), ("Jobicy", lambda: jobicy(query, max_age_days)),
                  ("Remotive", lambda: remotive(query, max_age_days))]
    jobs, notes = [], []
    for name, call in calls:
        try:
            jobs += call()
        except Exception as exc:  # network error, rate limit, changed API
            log.warning("%s failed: %s", name, exc)
            msg = str(exc)
            if "429" in msg or "rate limit" in msg.lower():
                hint = " (add a free HIMALAYAS_API_KEY to .env for more)" if name == "Himalayas" else ""
                notes.append(f"{name}: request limit reached, try again later{hint}.")
            else:
                notes.append(f"{name} is unavailable right now.")
    if not (os.getenv("RAPIDAPI_KEY") or os.getenv("JSEARCH_API_KEY") or os.getenv("JOOBLE_API_KEY")):
        notes.append("Only remote jobs are shown. Add a free RAPIDAPI_KEY (JSearch) or JOOBLE_API_KEY to .env for jobs in Pakistani cities.")
    # Keep only postings that actually mention the search term (some free feeds ignore the query).
    terms = [t for t in re.split(r"\s+", query.lower()) if len(t) > 1]
    jobs = [j for j in jobs if all(t in (j.title + " " + j.description[:4000]).lower() for t in terms)]
    seen, unique = set(), []
    for j in sorted(jobs, key=lambda j: j.posted, reverse=True):
        k = (re.sub(r"\W+", "", j.title.lower()), re.sub(r"\W+", "", j.company.lower()))
        if j.title and j.url and k not in seen:
            seen.add(k)
            unique.append(j)
    return unique, notes


def rank(jobs: list[LiveJob], text: str, min_similarity: float = 0.2, hide_senior: bool = False) -> list[LiveJob]:
    """Order jobs by Sentence-BERT similarity between ``text`` (CV summary or query) and each job.

    Duplicates (same title and company from different searches) are merged, and jobs whose similarity is below
    ``min_similarity`` are dropped as not relevant to the candidate.
    """
    uniq = {}
    for j in jobs:
        uniq.setdefault((re.sub(r"\W+", "", j.title.lower()), re.sub(r"\W+", "", j.company.lower())), j)
    jobs = list(uniq.values())
    if not jobs:
        return jobs
    from . import embeddings

    from .ml import job_seniority

    vecs = embeddings.embed([text] + [f"{j.title}. {j.description[:1500]}" for j in jobs])
    sims = vecs[1:] @ vecs[0]
    levels = job_seniority.predict([j.title for j in jobs], [j.description for j in jobs])
    for j, s, lv in zip(jobs, sims, levels):
        if lv:  # trained LinkedIn seniority model: students and fresh graduates see entry-level roles first
            j.level = max(job_seniority.CLASSES, key=lambda c: lv[c])
            j.level_confidence, j.suitability = lv[j.level], lv["suitability"]
            j.score = float(s) + 0.25 * (lv["suitability"] - 0.5)
        else:  # model not trained: fall back to title keywords
            j.score = float(s) - 0.12 * bool(SENIOR.search(j.title)) + 0.06 * bool(JUNIOR.search(j.title))
    keep = [j for j, s in zip(jobs, sims) if s >= min_similarity and not (hide_senior and j.level == "senior" and j.level_confidence >= 0.7)]
    return sorted(keep, key=lambda j: -j.score)


SENIOR = re.compile(r"\b(senior|sr\.?|lead|principal|head|director|manager|staff|architect|vp)\b", re.I)
JUNIOR = re.compile(r"\b(junior|jr\.?|graduate|intern|internship|entry|trainee|associate)\b", re.I)
# Skills that describe a role well enough to search for; tools and fundamentals (Git, Linux, OOP...) do not.
_ROLE_CATEGORIES = ["Data & AI", "Languages", "Web & Mobile", "Cloud & DevOps", "Databases", "Design"]
_NOT_ROLES = {"Git", "Linux", "Bash", "Excel", "HTML", "CSS", "SQL", "REST API", "CI/CD", "GitHub Actions", "Pandas", "NumPy",
              "Jupyter", "Agile", "Scrum", "Data Structures", "Algorithms", "OOP", "Unit Testing", "Debugging", "C"}


def queries_for_profile(skills: list[str], field: str, max_queries: int = 2) -> list[str]:
    """Search terms for recommendations: the CV's most role-defining skills, else its predicted field."""
    from .skills import category_of

    order = {c: i for i, c in enumerate(_ROLE_CATEGORIES)}
    tech = [s for s in skills if category_of(s) in order and s not in _NOT_ROLES]
    tech = sorted(tech, key=lambda s: (order[category_of(s)], skills.index(s)))  # stable within a category: CV frequency
    q = tech[:max_queries]
    if not q and field:
        q = [field]
    if not q:
        q = [s for s in skills[:max_queries]] or ["graduate"]
    return q
