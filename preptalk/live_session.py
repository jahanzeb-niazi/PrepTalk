"""Hands-free interview session: the state machine behind the continuous voice interview.

Flow per turn:  question spoken -> candidate answers -> browser detects the pause -> audio arrives here ->
transcribe (or use the browser's live transcript) -> decide the next turn (follow-up or next main question) ->
next question is spoken.  Full scoring (trained ML model + optional LLM rubric) and voice analysis run in a
background thread pool so they never delay the conversation; results are collected for the report.
"""
from __future__ import annotations

import base64
import logging
import random
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from . import config, followup, scorer, stt, tts, voice
from .cv_parser import CandidateProfile
from .job_matcher import JobRole
from .llm import LLM
from .question_bank import QuestionBank
from .question_gen import Question

log = logging.getLogger(__name__)
TRANSITIONS = ["Next question.", "Let's move on.", "Moving on.", "Alright, next one."]


@dataclass
class Turn:
    question: Question
    parent: int | None = None  # index of the main-question turn this follows up, None for main questions
    main_no: int = 0  # 1-based number of the main question it belongs to
    answer: str = ""
    duration_s: float = 0.0
    how: str = ""  # why this follow-up was asked
    decision: str = ""  # what was decided after this answer (follow up / move on, and why)
    quick: float | None = None
    future: Future | None = field(default=None, repr=False)


class LiveSession:
    def __init__(self, plan: list[Question], profile: CandidateProfile, role: JobRole, bank: QuestionBank, llm: LLM, *,
                 max_followups: int = 3, whisper_size: str = "small.en", voice_name: str = "ur-PK-AsadNeural",
                 tts_engine: str = "auto", seed: int | None = None):
        self.plan, self.profile, self.role, self.bank, self.llm = plan, profile, role, bank, llm
        self.max_followups, self.whisper_size, self.voice_name, self.tts_engine = max_followups, whisper_size, voice_name, tts_engine
        self.rng = random.Random(seed)
        self.pool = ThreadPoolExecutor(max_workers=2)
        # Set while the candidate is listening / answering (CPU idle). The accurate background pass waits for it, so it never
        # competes with the quick pass, the follow-up decision and the voice of the next question.
        self._idle = threading.Event()
        self._idle.set()
        self.turns: list[Turn] = [Turn(plan[0], None, 1)]
        self.main_idx = 0
        self.turn_id = 1
        self.finished = False  # all questions asked; the closing message is the current "turn"
        self.asked_texts = {plan[0].text}
        self.asked_skills: set[str] = set()
        # vocabulary that helps speech recognition: the CV's and the job's skills
        self.terms = list(dict.fromkeys(role.skills + profile.skills))[:40]
        self.prefetch()

    # ---------------------------------------------------------------- what to say
    @property
    def current(self) -> Turn:
        return self.turns[-1]

    def greeting(self) -> str:
        name = (self.profile.name or "").split()[0] if self.profile.name else ""
        return (f"Hello{(' ' + name) if name else ''}, and welcome. This is your interview for the {self.role.title} role. "
                f"I will ask you {len(self.plan)} main questions, and I may ask follow-up questions based on your answers. "
                "Take your time, and when you have finished an answer, just pause and I will continue. Let's begin. ")

    def closing(self) -> str:
        name = (self.profile.name or "").split()[0] if self.profile.name else ""
        return f"That brings us to the end of the interview. Thank you{(', ' + name) if name else ''}. Your feedback report is ready now."

    def spoken_text(self) -> str:
        if self.finished:
            return self.closing()
        t = self.current
        text = followup.clean_for_speech(t.question.text)
        if len(self.turns) == 1:
            return self.greeting() + text
        if t.parent is None:
            return TRANSITIONS[(t.main_no - 2) % len(TRANSITIONS)] + " " + text
        return text

    def label(self) -> str:
        if self.finished:
            return "Interview complete"
        t = self.current
        return f"Question {t.main_no} of {len(self.plan)}" + (" · follow-up" if t.parent is not None else "")

    def audio(self, text: str) -> tuple[str, str]:
        clip, mime, _ = tts.synthesize(text, self.voice_name, self.tts_engine)
        return base64.b64encode(clip).decode() if clip else "", mime

    def prefetch(self) -> None:
        """Synthesise the planned questions and acknowledgements in the background so they play without delay."""
        texts = [self.greeting() + followup.clean_for_speech(self.plan[0].text)]
        texts += [TRANSITIONS[(i - 1) % len(TRANSITIONS)] + " " + followup.clean_for_speech(q.text) for i, q in enumerate(self.plan[1:], 1)]
        texts += followup.SPOKEN_ACKS + [self.closing()]
        self.pool.submit(lambda: [tts.synthesize(t, self.voice_name, self.tts_engine) for t in texts])
        self.pool.submit(self._warm_up)

    def _warm_up(self) -> None:
        """Load the speech and ML models while the first question is being asked, so the first answer is not delayed."""
        from .ml import answer_features, answer_model, answer_type

        for step in (lambda: stt._model(config.WHISPER_FAST_SIZE), lambda: stt._model(self.whisper_size), answer_features._nli_model, answer_model.load, answer_type.load, voice._delivery_model,
                     lambda: answer_features.features("warm up answer text", "warm up reference text")):
            try:
                step()
            except Exception as exc:  # warm-up is best effort
                log.debug("warm-up step failed: %s", exc)

    def ack(self) -> tuple[str, str]:
        return self.audio(self.rng.choice(followup.SPOKEN_ACKS))

    # ---------------------------------------------------------------- handling an answer
    def handle(self, value: dict | None) -> bool:
        """Process the browser's message for the current turn. Returns True if the session moved on."""
        if not value or value.get("turn_id") != self.turn_id:
            return False  # stale value from an earlier turn, or nothing yet
        if value.get("event") == "finished":
            return False
        if self.finished:
            return False
        turn = self.current
        self._idle.clear()  # interactive work starts: background passes wait until the next question is playing
        audio = base64.b64decode(value.get("audio_b64") or "") if value.get("audio_b64") else b""
        browser_text = (value.get("browser_transcript") or "").strip()
        transcript = None
        if value.get("reason") in ("skip", "no_speech") or not audio:
            text = ""
        elif len(browser_text.split()) >= 3:
            text = browser_text  # instant; Whisper still runs in the background for voice analysis
        else:
            # Pass 1 (fast): enough to decide the next question without keeping the candidate waiting.
            try:
                transcript = stt.transcribe(audio, config.WHISPER_FAST_SIZE, fast=True, question=turn.question.text, terms=self.terms)
                text = transcript.text
            except RuntimeError as exc:
                log.warning("Transcription failed: %s", exc)
                text = ""
        turn.answer = text
        turn.duration_s = (value.get("duration_ms") or 0) / 1000
        turn.future = self.pool.submit(self._score, turn.question, text, audio)

        # decide what comes next: a follow-up only when it is worth asking (none, one or several, up to the cap)
        main_turn = len(self.turns) - 1 if turn.parent is None else turn.parent
        followups_done = sum(1 for t in self.turns if t.parent == main_turn)
        conversation = [followup.Exchange(t.question.text, t.answer, t.parent is not None) for t in self.turns if t.future is not None]
        thread = [followup.Exchange(t.question.text, t.answer, t.parent is not None)
                  for i, t in enumerate(self.turns) if (i == main_turn or t.parent == main_turn) and t.future is not None]
        nxt = None
        if text and self.max_followups > 0:
            nxt, turn.quick, turn.decision = followup.next_followup(
                turn.question, text, self.profile, self.role, self.bank, self.llm, self.asked_texts, self.asked_skills, self.rng,
                conversation=conversation, thread=thread, followups_so_far=followups_done, max_followups=self.max_followups)
            if nxt:
                self.turns.append(Turn(nxt, main_turn, turn.main_no, how=turn.decision))
        if nxt is None:
            self.main_idx += 1
            if self.main_idx < len(self.plan):
                self.turns.append(Turn(self.plan[self.main_idx], None, self.main_idx + 1))
            else:
                self.finished = True
        if not self.finished:
            self.asked_texts.add(self.current.question.text)
        self.turn_id += 1
        return True

    def end_now(self) -> None:
        """Stop after the current question: unanswered current turn is dropped and the closing is spoken next."""
        if not self.finished:
            if not self.current.answer and self.current.future is None:
                self.turns.pop()
            self.finished = True
            self.turn_id += 1

    def _score(self, q: Question, quick_text: str, audio: bytes):
        """Pass 2 (accurate, in the background): re-transcribe with the larger model, beam search and context, then score
        that transcript and analyse the voice. The report shows this accurate transcript."""
        self._idle.wait(timeout=20)  # start only when the next question is playing (see mark_idle)
        rep, text = None, quick_text
        if audio and quick_text:
            try:
                transcript = stt.transcribe(audio, self.whisper_size, fast=False, question=q.text, terms=self.terms)
                text = transcript.text or quick_text
                rep = voice.analyse(audio, transcript)
            except Exception as exc:
                log.warning("Accurate transcription / voice analysis failed: %s", exc)
        duration = rep.speech_s if rep and rep.available else 0.0
        result = scorer.score_answer(q, text, self.llm, role_title=self.role.title, duration_s=duration)
        return result, rep, text

    def mark_idle(self) -> None:
        """Called by the app once the next question's audio is ready: the candidate now listens and answers."""
        self._idle.set()

    # ---------------------------------------------------------------- results
    def answered_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.future is not None]

    def results(self, timeout: float = 120):
        """Wait for background scoring and return (questions, answers, results, voice_reports, turns)."""
        done = self.answered_turns()
        questions, answers, results, voices = [], [], [], []
        for t in done:
            try:
                res, rep, final_text = t.future.result(timeout=timeout)
                t.answer = final_text  # the accurate transcript replaces the quick one
            except Exception as exc:
                log.warning("Scoring failed: %s", exc)
                res, rep = scorer.score_answer(t.question, t.answer, LLM(), role_title=self.role.title), None
            questions.append(t.question)
            answers.append(t.answer)
            results.append(res)
            voices.append(rep)
        return questions, answers, results, voices, done
