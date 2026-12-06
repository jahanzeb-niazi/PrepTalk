"""PrepTalk - Streamlit demo UI.  Run with:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import json
import time

import plotly.graph_objects as go
import streamlit as st

import os

from preptalk import config, cv_parser, data, embeddings, feedback, job_matcher, live_jobs, llm as llm_mod, scorer, skills, stt, tts, voice
from preptalk.components import voice_turn
from preptalk.live_session import LiveSession
from preptalk.ml import answer_model, cv_classifier
from preptalk.question_bank import QuestionBank
from preptalk.question_gen import build_interview, candidate_key, load_history, save_history

config.load_dotenv()
st.set_page_config(page_title="PrepTalk - AI Interview Coach", page_icon="🎙️", layout="wide")

STEPS = ["1. Your CV", "2. Target role", "3. Voice interview", "4. Score & feedback"]
BLUE = "#2a78d6"
KIND_LABEL = {"intro": "Introduction", "technical": "Technical", "cv": "From your CV", "gap": "Skill gap", "behavioural": "Behavioural", "followup": "Follow-up"}
MODES = ["Hands-free (real interview)", "Step by step (feedback after each answer)"]

st.markdown(
    """<style>
    .chip {display:inline-block;padding:2px 10px;margin:2px 4px 2px 0;border-radius:12px;font-size:0.85rem;
           border:1px solid rgba(128,128,128,.35);}
    .chip.ok {background:rgba(12,163,12,.12);border-color:rgba(12,163,12,.5);}
    .chip.miss {background:rgba(208,59,59,.10);border-color:rgba(208,59,59,.5);}
    .qcard {padding:1.1rem 1.3rem;border-radius:12px;border:1px solid rgba(128,128,128,.3);
            background:rgba(42,120,214,.07);font-size:1.25rem;line-height:1.5;margin-bottom:.6rem;}
    .steps span {margin-right:1.2rem;color:gray;} .steps span.on {color:inherit;font-weight:700;border-bottom:3px solid #2a78d6;}
    </style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading job postings and building the semantic index...")
def get_job_index() -> job_matcher.JobIndex:
    return job_matcher.JobIndex(data.load_jobs())


@st.cache_resource(show_spinner="Loading the interview question bank...")
def get_bank() -> QuestionBank:
    return QuestionBank(data.load_questions())


def speak(text: str, voice: str, engine: str) -> tuple[bytes, str, str]:
    """TTS with a disk cache inside tts.synthesize; failures are remembered per session so reruns do not stall."""
    key = ("tts_failed", text, voice, engine)
    if st.session_state.get("tts_failed") == key:
        return b"", "", "none"
    audio, mime, used = tts.synthesize(text, voice, engine)
    st.session_state["tts_failed"] = None if audio else key
    return audio, mime, used


@st.cache_data(show_spinner=False)
def transcribe(audio: bytes, size: str, question: str = "", terms: tuple = ()) -> stt.Transcript:
    return stt.transcribe(audio, size, question=question, terms=list(terms))


@st.cache_data(show_spinner=False, ttl=3600)
def open_jobs(query: str, city: str, include_remote: bool, max_age: int, keys: str) -> tuple[list[dict], list[str]]:
    """Live open jobs (cached for an hour; the job module also caches on disk). ``keys`` only busts the cache when API keys change."""
    jobs, notes = live_jobs.search(query, city=city, include_remote=include_remote, max_age_days=max_age)
    return [j.to_dict() for j in jobs], notes


@st.cache_resource(show_spinner="Connecting to the language model...")
def get_llm(provider: str, key: str, fast: str, smart: str) -> llm_mod.LLM:
    """Created once per provider/key/model choice (Gemini model discovery is not repeated on every rerun)."""
    return llm_mod.make_llm(provider, key, model=fast, smart_model=smart)


def chips(items: list[str], cls: str = "") -> str:
    return "".join(f'<span class="chip {cls}">{s}</span>' for s in items) or "<i>none detected</i>"


def ss(key: str, default=None):
    return st.session_state.setdefault(key, default)


def goto(step: int) -> None:
    st.session_state.step = step
    st.rerun()


def reset(keep_cv: bool = False) -> None:
    keep = {"profile"} if keep_cv else set()
    for k in list(st.session_state.keys()):
        if k not in keep and not k.startswith("cfg_"):
            del st.session_state[k]
    st.session_state.step = 2 if keep_cv else 1


# ---------------------------------------------------------------- sidebar
def sidebar() -> llm_mod.LLM:
    with st.sidebar:
        st.title("🎙️ PrepTalk")
        st.caption("CV and job-role aware AI voice interview coach")
        st.radio("Page", ["Interview coach", "Model evaluation"], key="cfg_page", horizontal=True)

        st.subheader("Language model")
        provider = st.selectbox("Provider", llm_mod.PROVIDERS, key="cfg_provider", help="Used for personalised questions and the rubric half of the hybrid scorer.")
        key = ""
        if provider.startswith(("Gemini", "Groq")):
            env_name = "GEMINI_API_KEY" if provider.startswith("Gemini") else "GROQ_API_KEY"
            key = st.text_input("API key", type="password", key=f"cfg_key_{provider[:4]}", help=f"Or set {env_name} in a .env file. Kept in this browser session only.")
        fast = st.session_state.get("cfg_fast_model", "Auto")
        smart = st.session_state.get("cfg_smart_model", "Auto")
        llm = get_llm(provider, key or os.getenv("GEMINI_API_KEY", "") if provider.startswith("Gemini") else key,
                      "" if fast == "Auto" else fast, "" if smart == "Auto" else smart)
        if llm.available and isinstance(llm, llm_mod.GeminiLLM):
            st.success(f"Gemini connected", icon="✅")
            st.caption(f"Fast model (follow-ups, scoring): **{llm.chains['fast'][0]}**  \nSmart model (interview plan, summary): "
                       f"**{llm.chains['smart'][0]}**  \nIf a model's free quota runs out, the next one is used automatically.")
            with st.expander("Choose Gemini models"):
                options = ["Auto"] + (llm.available_models or llm.chains["fast"])
                st.selectbox("Fast model", options, key="cfg_fast_model")
                st.selectbox("Smart model", options, key="cfg_smart_model")
            for e in llm.events[-3:]:
                st.caption(f"ℹ️ {e}")
        elif llm.available:
            st.success(f"Using {llm.name}", icon="✅")
        elif provider.startswith("None"):
            st.info("Offline mode: bank and template questions, ML-only scoring.", icon="ℹ️")
        else:
            st.warning("No API key yet - running in offline mode (ML-only scoring).", icon="⚠️")

        st.subheader("Interview")
        st.radio("Mode", MODES, key="cfg_mode", help="Hands-free: questions are spoken and your answers recorded automatically, "
                 "with follow-up questions, like a real interview; feedback comes at the end.")
        hands_free = st.session_state.cfg_mode == MODES[0]
        st.slider("Main questions", 3, 10, 5 if hands_free else 6, key="cfg_n")
        st.select_slider("Difficulty", ["Easy", "Medium", "Hard", "Mixed"], value="Mixed", key="cfg_difficulty")
        if hands_free:
            st.slider("Maximum follow-ups per question", 0, 4, 3, key="cfg_followups",
                      help="Follow-ups are asked only when the answer calls for one: none after a complete answer, several when there "
                           "is more to probe.")
            st.slider("Pause that ends an answer (seconds)", 1.5, 5.0, 2.5, 0.5, key="cfg_silence",
                      help="How long you must stay silent before PrepTalk treats the answer as finished.")
            st.toggle("Instant browser transcription (Chrome/Edge)", value=False, key="cfg_browser_stt",
                      help="Uses the browser's speech recognition (Pakistani English) only to decide the next question faster. Scoring "
                           "and the report always use the accurate Whisper transcript.")
        else:
            st.toggle("Show feedback after each answer", value=True, key="cfg_instant")

        st.subheader("Voice")
        st.toggle("Interviewer speaks the questions", value=True, key="cfg_speak")
        st.selectbox("Interviewer voice", list(tts.VOICES), key="cfg_voice", help="Asad and Uzma are Pakistani voices.")
        st.selectbox("TTS engine", ["auto", "edge", "pyttsx3"], key="cfg_tts_engine", help="auto = Edge-TTS, falling back to offline pyttsx3.")
        st.selectbox("Speech recognition model", ["small.en", "large-v3-turbo", "base.en"], index=0, key="cfg_whisper",
                     help="Used for the final transcript (scoring and report). On technical answers in Pakistani-accented English: "
                          "base.en 19.7% word errors, small.en 10.8%, large-v3-turbo 9.7% (slower; downloads 1.6 GB). The hands-free "
                          "interview also runs a quick base.en pass so the next question is not delayed.")

        st.subheader("Job search")
        st.selectbox("Location", live_jobs.PK_CITIES, key="cfg_city")
        st.toggle("Include remote jobs open to Pakistan", value=True, key="cfg_remote")
        st.toggle("Hide senior roles (ML)", value=True, key="cfg_hide_senior",
                  help="A model trained on 80,000 LinkedIn postings predicts each job's seniority; senior roles are hidden for students.")
        st.select_slider("Posted within", [7, 14, 30], value=30, key="cfg_job_age", format_func=lambda d: f"{d} days")
        with st.expander("Job API keys (for jobs in Pakistani cities)"):
            for env, label in [("RAPIDAPI_KEY", "RapidAPI key (JSearch)"), ("JOOBLE_API_KEY", "Jooble API key")]:
                val = st.text_input(label, type="password", key=f"cfg_{env}", help=f"Or set {env} in .env")
                if val:
                    os.environ[env] = val
            st.caption("Without a key, only remote jobs open to Pakistan are shown (Himalayas, Jobicy, Remotive).")
        st.toggle("Show historical LinkedIn postings (closed)", value=False, key="cfg_historical",
                  help="The Kaggle LinkedIn dataset is from 2023-24; those jobs are closed. Only for practising.")

        with st.expander("System status"):
            real = data.using_real_data()
            st.write("Embeddings:", "Sentence-BERT (all-MiniLM-L6-v2)" if embeddings.backend() == "sbert" else "⚠️ hashing fallback (SBERT not loaded)")
            st.write("Open-job sources:", ", ".join(k for k, v in live_jobs.available_sources().items() if v))
            st.write("Question bank:", "Kaggle SE dataset" if real["questions"] else "bundled samples")
            st.write("CV field classifier:", cv_classifier.load()["name"] if cv_classifier.available() else "⚠️ not trained")
            st.write("Answer scorer:", answer_model.load()["name"] if answer_model.available() else "⚠️ not trained (hand-set fallback)")
            if not real["questions"]:
                st.caption("Run `./run.sh data` to use the full Kaggle datasets.")
            if not (real["cv_classifier"] and real["answer_scorer"]):
                st.caption("Run `./run.sh train` to train the ML models.")

        if st.button("Start over", use_container_width=True):
            reset()
            st.rerun()
    return llm


# ---------------------------------------------------------------- step 1
def show_profile(p: cv_parser.CandidateProfile) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate", p.name or "Not detected")
    c2.metric("Skills found", len(p.skills))
    c3.metric("Experience", f"{p.experience_years:g} yrs" if p.experience_years else "Fresh graduate")
    c4.metric("Predicted field (ML)", p.category or "n/a", f"{p.category_confidence:.0%} confidence" if p.category else None, delta_color="off",
              help="Trained CV field classifier (see the Model evaluation page). The field is added to your profile summary, "
                   "so it steers job recommendations and the LLM's personalised questions.")
    top3 = st.session_state.get("field_top3") or []
    if top3:
        st.caption("CV field classifier - top 3: " + " · ".join(f"{name} {prob:.0%}" for name, prob in top3))
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Skills** (taxonomy match)")
        for cat, items in skills.group_by_category(p.skills).items():
            st.markdown(f"<small>{cat}</small><br>{chips(items)}", unsafe_allow_html=True)
        if not p.skills:
            st.warning("No known skills were detected. The interview will rely on the job description.")
    with right:
        st.markdown("**Education**")
        st.markdown("\n".join(f"- {e}" for e in p.education) or "_not detected_")
        st.markdown(f"**Organisations** ({'BERT-NER' if p.ner_used else 'NER model unavailable'})")
        st.markdown(chips(p.organizations), unsafe_allow_html=True)
        contact = " · ".join(x for x in [p.email, p.phone] if x)
        if contact:
            st.caption(contact)


def step_cv() -> None:
    st.header("Upload your CV")
    st.write("PrepTalk reads your CV, extracts your skills, education and experience, and uses them to personalise the interview.")
    tab_up, tab_paste, tab_sample = st.tabs(["Upload file", "Paste text", "Try a sample CV"])
    text = None
    with tab_up:
        f = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
        if f and st.button("Analyse CV", type="primary", key="an_up"):
            try:
                text = cv_parser.extract_text(f.getvalue(), f.name)
            except Exception as exc:
                st.error(str(exc))
    with tab_paste:
        pasted = st.text_area("CV text", height=220, placeholder="Paste the full text of your CV here...")
        if st.button("Analyse CV", type="primary", key="an_paste"):
            if len(pasted.split()) < 30:
                st.error("That looks too short to be a CV. Paste at least a few lines.")
            else:
                text = pasted
    with tab_sample:
        samples = data.load_sample_resumes()
        label = st.selectbox("Sample", samples.index, format_func=lambda i: f"{samples.at[i, 'category'].title()} - {samples.at[i, 'id']}")
        st.text_area("Preview", samples.at[label, "text"][:1500], height=180, disabled=True)
        if st.button("Use this CV", type="primary"):
            text = samples.at[label, "text"]

    if text:
        with st.spinner("Parsing CV with BERT-NER and the skill taxonomy..."):
            profile = cv_parser.parse_cv(text)
            profile.category, profile.category_confidence = data.predict_resume_category(text)
            st.session_state.field_top3 = cv_classifier.predict(text, top_k=3)
        st.session_state.profile = profile
        for k in ("role", "match", "questions"):
            st.session_state.pop(k, None)

    if "profile" in st.session_state:
        st.divider()
        show_profile(st.session_state.profile)
        if st.button("Continue to target role →", type="primary"):
            goto(2)


# ---------------------------------------------------------------- step 2
def _job_age(days: int) -> str:
    return "today" if days == 0 else "1 day ago" if days == 1 else f"{days} days ago"


def pick_live(jobs: list[dict], key: str) -> None:
    """List open jobs with source credit and a link to the original posting, and let the user choose one."""
    if not jobs:
        st.info("No open postings found for this search. Try another keyword or location, or paste a job description.")
        return
    lvl = lambda j: f" · {j['level'].capitalize()} level (ML {j['level_confidence']:.0%})" if j.get("level") else ""  # noqa: E731
    labels = [f"{j['title']} - {j['company'] or 'Company n/a'} · {j['location'] or 'n/a'} · posted {_job_age(live_jobs.LiveJob(**j).age_days())}{lvl(j)}"
              for j in jobs]
    idx = st.radio("Open postings", range(len(jobs)), key=key, label_visibility="collapsed", format_func=lambda i: labels[i])
    j = jobs[idx]
    exp = f" · closes {j['expires'][:10]}" if j.get("expires") else ""
    st.caption(f"Source: **{j['source']}**{exp} · [View the original posting and apply]({j['url']})")
    with st.expander("Job description"):
        st.write(j["description"][:3000] or "(no description provided)")
    if st.button("Select this role", key=f"{key}_btn", type="primary"):
        st.session_state.role = job_matcher.make_role(j["title"], j["description"] or j["title"], company=j["company"], location=j["location"])
        st.session_state.role_link = (j["source"], j["url"])


def step_role(llm: llm_mod.LLM) -> None:
    profile = st.session_state.profile
    st.header("Choose the role you are preparing for")
    names = ["Open jobs for your CV", "Search open jobs", "Paste a job description"]
    if st.session_state.get("cfg_historical"):
        names.append("Historical postings (closed)")
    tabs = st.tabs(names)
    city, remote, age = st.session_state.cfg_city, st.session_state.cfg_remote, st.session_state.cfg_job_age
    keys = "|".join(bool(os.getenv(k)) * k for k in ("RAPIDAPI_KEY", "JSEARCH_API_KEY", "JOOBLE_API_KEY"))

    with tabs[0]:
        queries = live_jobs.queries_for_profile(profile.skills, profile.category)
        st.caption(f"Currently open jobs (posted in the last {age} days, not expired) matching **{', '.join(queries)}**, "
                   f"in {city}{' and remote' if remote else ''}, ranked by Sentence-BERT similarity to your CV.")
        with st.spinner("Fetching currently open jobs..."):
            found, notes = [], []
            for q in queries:
                jobs, n = open_jobs(q, city, remote, age, keys)
                found += jobs
                notes += n
        ranked = live_jobs.rank([live_jobs.LiveJob(**j) for j in found], profile.brief(), hide_senior=st.session_state.cfg_hide_senior)
        for n in dict.fromkeys(notes):
            st.caption(f"ℹ️ {n}")
        pick_live([j.to_dict() for j in ranked[:10]], "rec")
    with tabs[1]:
        q = st.text_input("Job title or keywords", placeholder="e.g. python developer, data analyst")
        if q:
            with st.spinner("Searching open jobs..."):
                jobs, notes = open_jobs(q, city, remote, age, keys)
            for n in dict.fromkeys(notes):
                st.caption(f"ℹ️ {n}")
            pick_live([j.to_dict() for j in live_jobs.rank([live_jobs.LiveJob(**j) for j in jobs], q, min_similarity=0.1,
                                                           hide_senior=st.session_state.cfg_hide_senior)[:10]], "search")
    with tabs[2]:
        st.caption("Found an open job elsewhere (Rozee.pk, LinkedIn, a company site)? Paste it here.")
        title = st.text_input("Job title", placeholder="e.g. Junior Data Analyst")
        desc = st.text_area("Job description", height=200)
        if st.button("Use this job description", type="primary"):
            if not title.strip() or len(desc.split()) < 15:
                st.error("Enter a job title and a description of at least a few sentences.")
            else:
                st.session_state.role = job_matcher.make_role(title, desc)
                st.session_state.role_link = None
    if len(tabs) > 3:
        with tabs[3]:
            st.warning("These LinkedIn postings are from 2023-24 and are closed. Use them only to practise for a type of role.")
            index = get_job_index()
            df = index.recommend(profile, k=8)
            i = st.radio("Postings", df.index, key="hist", label_visibility="collapsed",
                         format_func=lambda i: f"{df.at[i, 'title']} - {df.at[i, 'company'] or 'n/a'} (closed)")
            if st.button("Practise for this role", key="hist_btn"):
                st.session_state.role = index.role(i)
                st.session_state.role_link = None

    if "role" not in st.session_state:
        return
    role = st.session_state.role
    match = job_matcher.match(profile, role)
    st.session_state.match = match

    st.divider()
    st.subheader(f"CV vs. {role.title}" + (f" at {role.company}" if role.company else ""))
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall match", f"{match.overall:.0f}%", help="0.55 x semantic similarity + 0.45 x skill coverage")
    c2.metric("Semantic similarity", f"{match.semantic:.0f}%", help="Sentence-BERT cosine between CV summary and job posting, rescaled")
    c3.metric("Required skills covered", f"{len(match.matched)} of {len(role.skills)}" if role.skills else "n/a")
    st.markdown(f"**Skills you have** {chips(match.matched, 'ok')}", unsafe_allow_html=True)
    st.markdown(f"**Skills to work on** {chips(match.missing, 'miss')}", unsafe_allow_html=True)

    st.write("")
    hands_free = st.session_state.cfg_mode == MODES[0]
    label = "Start the hands-free interview →" if hands_free else f"Generate my {st.session_state.cfg_n}-question interview →"
    if st.button(label, type="primary"):
        with st.spinner("Planning an interview for your CV and this job..."):
            history = load_history(candidate_key(profile))
            questions, notes = build_interview(
                profile, role, match, get_bank(), llm, n_questions=st.session_state.cfg_n,
                difficulty=st.session_state.cfg_difficulty, seed=int(time.time() * 1000) % 10**9, history=history,
            )
            save_history(candidate_key(profile), [q.text for q in questions])
        st.session_state.update(questions=questions, gen_notes=notes, answers=[], results=[], voices=[], q_idx=0, durations=[])
        st.session_state.pop("coach", None)
        st.session_state.pop("live", None)
        if hands_free:
            st.session_state.live = LiveSession(
                questions, profile, role, get_bank(), llm, max_followups=st.session_state.cfg_followups,
                whisper_size=st.session_state.cfg_whisper, voice_name=tts.VOICES[st.session_state.cfg_voice],
                tts_engine=st.session_state.cfg_tts_engine if st.session_state.cfg_speak else "none", seed=int(time.time()))
        goto(3)


# ---------------------------------------------------------------- step 3
def show_feedback(result: scorer.ScoreResult, llm_used: bool) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{result.final:.1f} / 10")
    ml_label = "ML score" if result.ml_model not in ("hand-set formula", "open-ended estimate") else ("Semantic (untrained)" if result.ml_model == "hand-set formula" else "Relevance estimate")
    c2.metric(ml_label, f"{result.semantic:.1f}",
              help=f"Scored by: {result.ml_model}. SBERT cosine to the reference {result.similarity:.2f}, key-point coverage {result.coverage:.2f}")
    c3.metric("Rubric (LLM)", f"{result.rubric:.1f}" if result.rubric is not None else "n/a")
    d = result.delivery
    c4.metric("Delivery", f"{d.wpm:.0f} wpm" if d.wpm else f"{d.words} words", help=f"{d.words} words, {d.filler_count} filler words")
    if result.answer_type:
        label = {"correct": "✅ correct", "incomplete": "🟡 incomplete", "contradictory": "🔴 contradicts the expected answer",
                 "off_topic": "⚪ off-topic"}.get(result.answer_type, result.answer_type)
        st.caption(f"Answer type (trained classifier): **{label}**"
                   + (" · score capped by the contradiction gate" if result.contradiction_gate else ""))
    if result.fact_check:
        verdict = {"no_errors": "✅ no false statements", "minor_errors": "🟡 a minor factual error",
                   "major_errors": "🔴 a serious factual error"}.get(result.fact_check.get("verdict"), "")
        st.caption(f"Fact-check (LLM, run because the ML models were unsure or saw a contradiction): **{verdict}**")
    if result.feedback:
        st.write(result.feedback)
    left, right = st.columns(2)
    with left:
        if result.strengths:
            st.markdown("**What went well**\n" + "\n".join(f"- {s}" for s in result.strengths))
    with right:
        if result.improvements:
            st.markdown("**To improve**\n" + "\n".join(f"- {s}" for s in result.improvements))
    with st.expander("Model answer" if llm_used else "Reference answer"):
        st.write(result.model_answer)
    for note in result.notes:
        st.caption(f"⚠️ {note}")


def step_live_interview(llm: llm_mod.LLM) -> None:
    """Continuous voice interview: no clicks between questions, follow-ups based on answers, feedback at the end."""
    live: LiveSession = st.session_state.live
    for note in st.session_state.get("gen_notes", []):
        st.warning(note)
    value = st.session_state.get("preptalk_voice_turn")
    if isinstance(value, dict) and value.get("event") == "finished" and value.get("turn_id") == live.turn_id:
        finish_live(live)
        return
    live.handle(value)  # no-op unless a new answer for the current turn arrived

    st.caption("Speak naturally. When you finish an answer, pause for a moment and the interviewer will continue. "
               "Use headphones if the interviewer's voice is picked up by your microphone.")
    text = live.spoken_text()
    audio_b64, mime = live.audio(text) if st.session_state.cfg_speak else ("", "")
    ack_b64, ack_mime = live.ack() if st.session_state.cfg_speak else ("", "")
    live.mark_idle()  # next question ready: background accurate transcription can use the CPU now
    voice_turn(
        turn_id=live.turn_id, phase="closing" if live.finished else "ask", label=live.label(),
        question_text="Thank you, the interview is complete." if live.finished else live.current.question.text,
        intro_text=f"Interview for {live.role.title}: {len(live.plan)} main questions plus follow-ups. Press Start when you are ready.",
        audio_b64=audio_b64, mime=mime, ack_b64=ack_b64, ack_mime=ack_mime,
        silence_ms=int(st.session_state.cfg_silence * 1000), no_speech_ms=15000, max_ms=180000, min_level=0.012,
        browser_stt=bool(st.session_state.get("cfg_browser_stt")), speech_lang="en-PK",
    )
    answered = live.answered_turns()
    c1, c2 = st.columns([1, 3])
    if c1.button("End interview now", disabled=not answered):
        live.end_now()
        st.rerun()
    with c2.expander(f"Conversation so far ({len(answered)} answered)"):
        for t in answered:
            tag = "Follow-up" if t.parent is not None else f"Q{t.main_no}"
            st.markdown(f"**{tag}:** {t.question.text}  \n*You (quick transcript):* {t.answer or '(no answer)'}")
            if t.decision:
                st.caption(f"Interviewer's decision: {t.decision}")


def finish_live(live: LiveSession) -> None:
    live.mark_idle()
    with st.spinner("Finalising transcripts, scoring your answers and analysing your voice..."):
        questions, answers, results, voices, _ = live.results()
    save_history(candidate_key(live.profile), [q.text for q in questions])
    if not questions:
        st.warning("No answers were recorded.")
        return
    st.session_state.update(questions=questions, answers=answers, results=results, voices=voices)
    goto(4)


def step_interview(llm: llm_mod.LLM) -> None:
    questions = st.session_state.questions
    role = st.session_state.role
    i = st.session_state.q_idx
    for note in st.session_state.get("gen_notes", []):
        st.warning(note)

    answered = len(st.session_state.results)
    st.progress(answered / len(questions), text=f"Question {min(i + 1, len(questions))} of {len(questions)}")

    # Feedback screen for the answer just given
    if answered > i:
        q, result = questions[i], st.session_state.results[i]
        st.markdown(f'<div class="qcard">{q.text}</div>', unsafe_allow_html=True)
        st.markdown(f"**Your answer:** {st.session_state.answers[i] or '_(skipped)_'}")
        show_feedback(result, llm.available)
        last = i + 1 >= len(questions)
        if st.button("See my report →" if last else "Next question →", type="primary"):
            if last:
                goto(4)
            st.session_state.q_idx = i + 1
            st.rerun()
        return

    q = questions[i]
    st.caption(" · ".join(dict.fromkeys([KIND_LABEL.get(q.kind, q.kind), q.category or "General", q.difficulty])))
    st.markdown(f'<div class="qcard">{q.text}</div>', unsafe_allow_html=True)

    if st.session_state.cfg_speak:
        audio, mime, engine = speak(q.text, tts.VOICES[st.session_state.cfg_voice], st.session_state.cfg_tts_engine)
        if audio:
            first_time = st.session_state.get("spoken_idx") != i
            st.audio(audio, format=mime, autoplay=first_time)
            st.session_state.spoken_idx = i
        else:
            st.caption("🔇 Text-to-speech is unavailable right now (Edge-TTS needs internet; pyttsx3 needs eSpeak). Read the question above.")

    ans_key, hash_key, dur_key = f"ans_{i}", f"rec_hash_{i}", f"dur_{i}"
    ss(ans_key, "")
    rec = st.audio_input("🎤 Record your answer, then stop to transcribe", key=f"rec_{i}")
    if rec is not None:
        raw = rec.getvalue()
        digest = hashlib.sha1(raw).hexdigest()
        if st.session_state.get(hash_key) != digest:
            try:
                with st.spinner("Transcribing with Faster-Whisper..."):
                    terms = tuple(dict.fromkeys(role.skills + st.session_state.profile.skills))[:40]
                    tr = transcribe(raw, st.session_state.cfg_whisper, q.text, terms)
                text, duration = tr.text, tr.duration_s
                st.session_state[ans_key] = text
                st.session_state[dur_key] = duration
                st.session_state[f"voice_{i}"] = voice.analyse(raw, tr)
                if not text:
                    st.warning("No speech was detected. Check your microphone and record again, or type your answer.")
            except RuntimeError as exc:
                st.error(f"{exc}. You can type your answer below instead.")
            st.session_state[hash_key] = digest

    answer = st.text_area("Transcript (edit to fix recognition errors, or type your answer)", key=ans_key, height=150)

    c1, c2, _ = st.columns([1, 1, 4])
    submit = c1.button("Submit answer", type="primary", disabled=not answer.strip())
    skip = c2.button("Skip")
    if submit or skip:
        final_answer = "" if skip else answer.strip()
        with st.spinner("Scoring with the hybrid SBERT + LLM rubric scorer..."):
            result = scorer.score_answer(q, final_answer, llm, role_title=role.title, duration_s=0.0 if skip else st.session_state.get(dur_key, 0.0))
        st.session_state.answers.append(final_answer)
        st.session_state.results.append(result)
        st.session_state.setdefault("voices", []).append(None if skip else st.session_state.get(f"voice_{i}"))
        if not st.session_state.cfg_instant:
            if i + 1 >= len(questions):
                goto(4)
            st.session_state.q_idx = i + 1
        st.rerun()


# ---------------------------------------------------------------- step 4
def score_chart(questions, results) -> go.Figure:
    labels = [f"Q{n}  {KIND_LABEL.get(q.kind, q.kind)}" for n, q in enumerate(questions, 1)]
    fig = go.Figure(go.Bar(
        x=[r.final for r in results], y=labels, orientation="h", marker_color=BLUE, width=0.55,
        text=[f"{r.final:.1f}" for r in results], textposition="outside", cliponaxis=False,
        customdata=[[q.text[:90] + ("..." if len(q.text) > 90 else ""), r.semantic, "n/a" if r.rubric is None else f"{r.rubric:.1f}"] for q, r in zip(questions, results)],
        hovertemplate="%{customdata[0]}<br>Final %{x:.1f} · semantic %{customdata[1]:.1f} · rubric %{customdata[2]}<extra></extra>",
    ))
    fig.update_layout(
        height=60 + 38 * len(results), margin=dict(l=0, r=30, t=10, b=30), showlegend=False,
        xaxis=dict(range=[0, 10.8], title="Score out of 10", gridcolor="rgba(128,128,128,.18)", zeroline=False, dtick=2),
        yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def step_report(llm: llm_mod.LLM) -> None:
    profile, role, match = st.session_state.profile, st.session_state.role, st.session_state.match
    questions, answers, results = st.session_state.questions, st.session_state.answers, st.session_state.results
    summary = feedback.summarise(questions, answers, results)
    if "coach" not in st.session_state:
        with st.spinner("Writing your coaching summary..."):
            st.session_state.coach = feedback.coach_summary(llm, role, match, questions, results, summary)
    coach = st.session_state.coach

    st.header("Your interview report")
    st.caption(f"{profile.name or 'Candidate'} · {role.title}" + (f" at {role.company}" if role.company else ""))
    label, note = feedback.band(summary["overall"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall score", f"{summary['overall']:.1f} / 10", label, delta_color="off")
    c2.metric("CV-job match", f"{match.overall:.0f}%")
    c3.metric("Speaking pace", f"{summary['avg_wpm']} wpm" if summary["avg_wpm"] else "n/a", "target 120-160" if summary["avg_wpm"] else None, delta_color="off")
    c4.metric("Filler words", summary["filler_count"])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Coach summary")
        st.markdown(coach)
    with right:
        st.subheader("Rubric criteria")
        if not any(r.rubric is not None for r in results):
            st.caption("Estimated from semantic features - connect an LLM for true rubric scores.")
        for k, v in summary["criteria"].items():
            st.progress(min(v / 5, 1.0), text=f"{scorer.CRITERIA[k].split(' / ')[0].split(',')[0]} - **{v:.1f} / 5**")

    voices = st.session_state.get("voices") or []
    vsum = voice.summarise([v for v in voices if v is not None])
    if vsum.get("available"):
        st.subheader("Voice, delivery and confidence")
        combined = round(0.8 * summary["overall"] + 0.2 * vsum["confidence"] / 10, 1)
        v1, v2, v3, v4, v5 = st.columns(5)
        v1.metric("Delivery score" + (" (ML)" if vsum.get("scored_by") == "trained delivery model" else ""), f"{vsum['confidence']:.0f} / 100",
                  help="Mean of the fluency and prosody predicted by a model trained on expert ratings of spoken English (speechocean762), "
                       "from pauses, speaking rate, pitch and loudness variation and rhythm. Accent is not scored.")
        v2.metric("Clarity", f"{vsum['clarity']:.0%}", help="How confidently speech recognition understood your words. Accent is not scored.")
        v3.metric("Pace", f"{vsum['wpm']:.0f} wpm", "target 120-160", delta_color="off")
        v4.metric("Avg. time to start", f"{vsum['response_delay_s']:.1f} s")
        v5.metric("Content 80% + delivery 20%", f"{combined:.1f} / 10")
        left, right = st.columns([2, 3])
        with left:
            for k, v in vsum["components"].items():
                st.progress(v / 100, text=f"{k.capitalize()} - **{v}/100**")
        with right:
            tips = [t for v in voices if v is not None for t in v.tips]
            if tips:
                st.markdown("**Delivery tips**\n" + "\n".join(f"- {t}" for t in dict.fromkeys(tips)))
            st.caption("Accent is not judged: it is not a measure of interview ability. Clarity measures whether your words were "
                       "understood, whatever your accent.")

    st.subheader("Score by question")
    st.plotly_chart(score_chart(questions, results), use_container_width=True, config={"displayModeBar": False})
    if summary["low_confidence"]:
        st.caption(f"⚠️ On {summary['low_confidence']} answer(s) the SBERT and LLM scorers disagreed by {config.DISAGREEMENT_GAP:g}+ points; treat those scores as lower confidence.")

    st.subheader("Question-by-question feedback")
    for n, (q, a, r) in enumerate(zip(questions, answers, results), 1):
        with st.expander(f"Q{n} · {r.final:.1f}/10 · {q.text}"):
            st.markdown(f"**Your answer:** {a or '_(skipped)_'}")
            show_feedback(r, llm.available)
            v = voices[n - 1] if n - 1 < len(voices) else None
            if v is not None and v.available:
                st.caption(f"Voice: confidence {v.confidence:.0f}/100 · {v.wpm:.0f} wpm · started after {v.response_delay_s:.1f} s · "
                           f"{v.long_pauses} long pauses · {v.filler_count} fillers · clarity {v.clarity:.0%}")

    st.subheader("Skill gap for this role")
    st.markdown(f"**Have** {chips(match.matched, 'ok')}", unsafe_allow_html=True)
    st.markdown(f"**Missing** {chips(match.missing, 'miss')}", unsafe_allow_html=True)

    st.divider()
    report_md = feedback.markdown_report(profile, role, match, questions, answers, results, summary, coach, voices)
    payload = {
        "profile": profile.to_dict(), "role": {"title": role.title, "company": role.company, "skills": role.skills},
        "match": match.__dict__, "summary": summary,
        "items": [{"question": q.to_dict(), "answer": a, "score": r.to_dict(), "voice": (voices[i].to_dict() if i < len(voices) and voices[i] else None)}
                  for i, (q, a, r) in enumerate(zip(questions, answers, results))],
    }
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Download report (Markdown)", report_md, "preptalk_report.md", "text/markdown", use_container_width=True)
    c2.download_button("Download data (JSON)", json.dumps(payload, indent=2), "preptalk_session.json", "application/json", use_container_width=True)
    if c3.button("New interview, same CV", use_container_width=True):
        reset(keep_cv=True)
        st.rerun()
    if c4.button("Start over", key="over2", use_container_width=True):
        reset()
        st.rerun()



# ---------------------------------------------------------------- model evaluation page
REPORTS = config.ROOT / "reports"


def _load_metrics(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text()) if path.exists() else None


def _figure(name: str, caption: str) -> None:
    path = REPORTS / "figures" / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)


def _table(rows: list[dict]) -> None:
    st.dataframe(rows, hide_index=True, use_container_width=True)


def page_models() -> None:
    st.header("Machine-learning models and their evaluation")
    st.write("Every decision in PrepTalk that can be learned from data is made by a model trained in this project; the LLM is used "
             "only to write natural sentences (questions, follow-up wording, feedback). Numbers come from the training scripts in "
             "`scripts/` and are saved in `reports/`.")
    _table([
        {"Model": "1. CV field classifier", "Decides": "candidate's field -> job ranking, questions", "Trained on": "Kaggle Resume Dataset"},
        {"Model": "2. Answer-quality scorer", "Decides": "score of each answer (70% of the final score)", "Trained on": "Mohler ASAG"},
        {"Model": "3. Answer-type classifier", "Decides": "follow-up or move on (correct / incomplete / contradictory / off-topic)",
         "Trained on": "SciEntsBank + Beetle"},
        {"Model": "4. Job seniority classifier", "Decides": "which open jobs suit a student; hides senior roles", "Trained on": "Kaggle LinkedIn Job Postings"},
        {"Model": "5. Delivery model", "Decides": "fluency and prosody of the spoken answer", "Trained on": "speechocean762"},
        {"Model": "6. Question difficulty classifier", "Decides": "difficulty of 2,700 bank questions -> easier / harder follow-ups",
         "Trained on": "AskedBefore + juasdexter + Kaggle SE questions"},
    ])
    tabs = st.tabs(["1. CV field", "2. Answer score", "3. Answer type", "4. Job seniority", "5. Delivery", "6. Difficulty"])

    with tabs[0]:
        m = _load_metrics("cv_classifier_metrics.json")
        st.markdown("**Task:** CV text -> one of 24 professional fields. **Use:** the field is added to the profile, steering job ranking and questions.")
        if m:
            t = m["test_metrics"]
            c = st.columns(4)
            c[0].metric("Test accuracy", f"{t['accuracy']:.1%}")
            c[1].metric("Macro-F1", f"{t['macro_f1']:.3f}")
            c[2].metric("Top-3 accuracy", f"{t['top3_accuracy']:.1%}")
            c[3].metric("Majority baseline", f"{next(r for r in m['candidates'] if 'baseline' in r['model'])['test_accuracy']:.1%}")
            st.caption(f"Selected: **{m['selected_model']}** (5-fold CV macro-F1). {m['n_train']} training / {m['n_test']} held-out CVs.")
            _table([{"Model": r["model"], "CV macro-F1": r["cv_macro_f1_mean"], "Test accuracy": r["test_accuracy"], "Test macro-F1": r["test_macro_f1"]}
                    for r in m["candidates"]])
            l, r = st.columns(2)
            with l:
                _figure("cv_model_comparison.png", "Model comparison (cross-validation)")
            with r:
                _figure("cv_confusion_matrix.png", "Confusion matrix, held-out CVs")
        txt = st.text_area("Try it: paste CV text", height=120, key="try_cv")
        if st.button("Predict field", disabled=not cv_classifier.available() or len(txt.split()) < 20):
            for name, prob in cv_classifier.predict(txt, top_k=5):
                st.progress(prob, text=f"{name} - {prob:.1%}")

    with tabs[1]:
        m = _load_metrics("answer_scorer_metrics.json")
        st.markdown("**Task:** answer + reference answer -> quality 0-10 (regression). **Use:** 70% of every answer's score, and the "
                    "difficulty steer for follow-ups. Features: 12 similarity features + 4 contradiction/entailment probabilities from a "
                    "pretrained NLI model.")
        if m:
            rows = {r["model"]: r for r in m["candidates"]}
            sel = rows[m["selected_model"]]
            c = st.columns(4)
            c[0].metric("QWK, unseen questions", f"{sel['unseen']['qwk']:.3f}")
            c[1].metric("Pearson r", f"{sel['unseen']['pearson']:.3f}")
            c[2].metric("Untrained v1 formula", f"{rows['Hand-set formula (v1, untrained)']['unseen']['qwk']:.3f}")
            c[3].metric("Human vs human", f"{m['human_agreement']['qwk']:.3f}")
            st.caption(f"Selected: **{m['selected_model']}**. QWK: 1 = perfect agreement with the human grades, 0 = chance. Unseen = 10-fold "
                       "cross-validation grouped by question.")
            _table([{"Model": r["model"], "QWK": r["unseen"]["qwk"], "Pearson r": r["unseen"]["pearson"], "RMSE (0-5)": r["unseen"]["rmse"],
                     "Accuracy": r["unseen"]["accuracy"], "Off-topic grade": r["unseen"].get("off_topic_mean_grade")} for r in m["candidates"]])
            st.markdown("**More data and contradiction features (ablation)**")
            _table([{"Training setup": a["setting"], "QWK": a["unseen"]["qwk"], "Pearson r": a["unseen"]["pearson"]} for a in m.get("ablation", [])])
            if m.get("decision"):
                st.caption(m["decision"])
            l, r = st.columns(2)
            with l:
                _figure("answer_model_comparison.png", "Model comparison")
                _figure("answer_ablation.png", "Ablation")
            with r:
                _figure("answer_confusion_matrix.png", "Confusion matrix, unseen questions")
                _figure("answer_feature_importance.png", "Feature importance")
            w = _load_metrics("wrong_answer_metrics.json")
            if w:
                st.markdown("**Factually wrong answers: contradiction gate and selective fact-check**")
                g = w["settings"]
                st.caption(f"Score capped at {g['cap']:.0f}/10 when the answer-type model (P(contradictory) ≥ {g['p_type']}) and the sentence-level "
                           f"contradiction check (≥ {g['nli']}) agree. Human-labelled answers on unseen questions:")
                _table([{"Test set": k.replace("_", " "), "Type": t, "Answers": v[t]["n"], "Avg score before": v[t]["mean_score_before"],
                         "Avg score after": v[t]["mean_score_after"], "Capped": f"{v[t]['capped_rate']:.1%}", "Fact-check would run": f"{v[t]['fact_check_rate']:.0%}"}
                        for k, v in w.items() if k.endswith("test_uq") or k.startswith("mohler") for t in ("correct", "contradictory") if t in v])
                _figure("wrong_answer_gate.png", "Before / after the contradiction gate")
        bank = get_bank().df
        qi = st.selectbox("Try it: question", bank.index, format_func=lambda i: bank.at[i, "question"][:110])
        st.caption("Reference answer: " + bank.at[qi, "answer"])
        ans = st.text_area("Candidate answer", height=100, key="try_ans")
        if st.button("Score answer", disabled=len(ans.split()) < 3 or not answer_model.available()):
            quality, x = answer_model.predict(ans, bank.at[qi, "answer"])
            from preptalk.ml import answer_type

            c = st.columns(2)
            c[0].metric("Predicted score", f"{10 * quality:.1f} / 10")
            if answer_type.available():
                t, probs = answer_type.predict(ans, bank.at[qi, "answer"])
                c[1].metric("Answer type", t)
                st.caption(" · ".join(f"{k} {v:.0%}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1])))

    with tabs[2]:
        m = _load_metrics("answer_type_metrics.json")
        st.markdown("**Task:** answer + reference -> correct / incomplete / contradictory / off-topic. **Use:** decides the interviewer's next "
                    "move: move on, probe the missing idea, challenge, or ask an easier question. The LLM only words the follow-up.")
        if m:
            best = next(r for r in m["candidates"] if r["model"] == m["selected_model"])
            base = next(r for r in m["candidates"] if "baseline" in r["model"])
            c = st.columns(3)
            c[0].metric("Macro-F1, unseen questions", f"{best['test']['scientsbank test_uq']['macro_f1']:.3f}")
            c[1].metric("Macro-F1, unseen domains", f"{best['test']['scientsbank test_ud']['macro_f1']:.3f}")
            c[2].metric("Majority baseline", f"{base['test']['scientsbank test_uq']['macro_f1']:.3f}")
            st.caption(f"Selected: **{m['selected_model']}** (grouped CV macro-F1). Trained on {m['n_train']} answers.")
            _table([{"Model": r["model"], "Grouped CV macro-F1": r["cv_grouped"]["macro_f1"],
                     **{k.replace("scientsbank", "SciEntsBank").replace("beetle", "Beetle"): v["macro_f1"] for k, v in r["test"].items()}}
                    for r in m["candidates"]])
            l, r = st.columns(2)
            with l:
                _figure("answer_type_tests.png", "Official test sets")
            with r:
                _figure("answer_type_confusion.png", "Confusion matrix, unseen questions")

    with tabs[3]:
        m = _load_metrics("job_seniority_metrics.json")
        st.markdown("**Task:** job title + description -> entry / associate / senior. **Use:** ranks currently open jobs for students and "
                    "hides senior roles (live job APIs rarely state seniority).")
        if m:
            best = next(r for r in m["candidates"] if r["model"] == m["selected_model"])
            rules = next(r for r in m["candidates"] if "rules" in r["model"])
            c = st.columns(4)
            c[0].metric("Test accuracy", f"{best['test_accuracy']:.1%}")
            c[1].metric("Macro-F1", f"{best['test_macro_f1']:.3f}")
            c[2].metric("Entry vs senior AUC", f"{best['entry_vs_senior_auc']:.3f}")
            c[3].metric("Keyword rules (v1)", f"{rules['test_macro_f1']:.3f}")
            st.caption(f"Selected: **{m['selected_model']}**. {m['n_train']} training / {m['n_test']} held-out LinkedIn postings.")
            _table([{"Model": r["model"], "CV macro-F1": r["cv_macro_f1"], "Test accuracy": r["test_accuracy"], "Test macro-F1": r["test_macro_f1"],
                     "Entry vs senior AUC": r["entry_vs_senior_auc"]} for r in m["candidates"]])
            l, r = st.columns(2)
            with l:
                _figure("job_seniority_comparison.png", "Model comparison")
            with r:
                _figure("job_seniority_confusion.png", "Confusion matrix")
        jt = st.text_input("Try it: job title", key="try_job_t")
        jd = st.text_area("Job description", height=100, key="try_job_d")
        if st.button("Predict seniority", disabled=not (jt and jd)):
            from preptalk.ml import job_seniority

            p = job_seniority.predict([jt], [jd])[0]
            for k in job_seniority.CLASSES:
                st.progress(p.get(k, 0), text=f"{k} - {p.get(k, 0):.0%}")

    with tabs[4]:
        m = _load_metrics("delivery_metrics.json")
        st.markdown("**Task:** acoustic features of speech -> expert fluency and prosody scores (0-10). **Use:** the delivery score of every "
                    "spoken answer. Pronunciation accuracy is deliberately not modelled, so accent is not judged.")
        if m:
            c = st.columns(3)
            for i, t in enumerate(["fluency", "prosodic"]):
                best = next(r for r in m["targets"][t]["candidates"] if r["model"] == m["targets"][t]["selected_model"])
                c[i].metric(f"{t.capitalize()}: r on unseen speakers", f"{best['test']['pearson']:.3f}")
            c[2].metric("Mean baseline r", "0.000")
            st.markdown("**Feature sets** (why length-dependent features were removed)")
            _table([{"Features": k, "Fluency test r": v["test_pearson_fluency"], "Top features": ", ".join(f[0] for f in v["top_features"])}
                    for k, v in m.get("feature_set_comparison", {}).items()])
            st.caption(m.get("note", ""))
            _figure("delivery_scatter.png", "Predicted vs expert scores, unseen speakers")

    with tabs[5]:
        m = _load_metrics("difficulty_metrics.json")
        st.markdown("**Task:** question text -> Easy / Medium / Hard. **Use:** labels the 2,700 bank questions that had no difficulty, so the "
                    "chosen difficulty and easier / harder follow-ups work on the expanded bank.")
        if m:
            best = next(r for r in m["candidates"] if r["model"] == m["selected_model"])
            base = next(r for r in m["candidates"] if "baseline" in r["model"])
            c = st.columns(3)
            c[0].metric("5-fold CV macro-F1", f"{best['cv_macro_f1']:.3f}")
            c[1].metric("New-source macro-F1", f"{best['loso_mean']:.3f}")
            c[2].metric("Majority baseline", f"{base['cv_macro_f1']:.3f}")
            st.caption("New-source = trained on two question sources, tested on the third: sources define difficulty differently, so this is lower.")
            _table([{"Model": r["model"], "CV macro-F1": r["cv_macro_f1"], "New-source macro-F1": r["loso_mean"]} for r in m["candidates"]])
            _figure("difficulty_comparison.png", "Model comparison")


# ---------------------------------------------------------------- main
def main() -> None:
    llm = sidebar()
    if st.session_state.get("cfg_page") == "Model evaluation":
        page_models()
        return
    step = ss("step", 1)
    # Guard against landing on a step whose inputs are missing (e.g. after a reset).
    if step >= 2 and "profile" not in st.session_state:
        step = st.session_state.step = 1
    if step >= 3 and "questions" not in st.session_state:
        step = st.session_state.step = 2
    st.markdown('<div class="steps">' + "".join(f'<span class="{"on" if n == step else ""}">{s}</span>' for n, s in enumerate(STEPS, 1)) + "</div>", unsafe_allow_html=True)

    if step == 1:
        step_cv()
    elif step == 2:
        if st.button("← Back to CV"):
            goto(1)
        step_role(llm)
    elif step == 3:
        if st.session_state.get("live") is not None:
            step_live_interview(llm)
        else:
            step_interview(llm)
    else:
        step_report(llm)


main()
