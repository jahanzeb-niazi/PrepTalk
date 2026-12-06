"""Text-to-speech: Edge-TTS (neural, needs internet) with pyttsx3 as the offline fallback."""
from __future__ import annotations

import asyncio
import os
import hashlib
import logging
import tempfile
import threading
from pathlib import Path

from . import config

log = logging.getLogger(__name__)
VOICES = {
    # Edge-TTS has no "English (Pakistan)" voice; the Pakistani Urdu voices read English clearly with a Pakistani accent
    # (tested by transcribing them back with Whisper), so they are the defaults.
    "Asad (Pakistan, male)": "ur-PK-AsadNeural",
    "Uzma (Pakistan, female)": "ur-PK-UzmaNeural",
    "Aria (US, female)": "en-US-AriaNeural",
    "Guy (US, male)": "en-US-GuyNeural",
    "Sonia (UK, female)": "en-GB-SoniaNeural",
    "Ryan (UK, male)": "en-GB-RyanNeural",
}
_pyttsx_lock = threading.Lock()


def _edge(text: str, voice: str) -> bytes:
    import edge_tts

    # Normally 1-3 s. A tight, length-scaled limit means a stalled network call falls back to the offline voice quickly
    # instead of leaving the candidate in silence (the interview must flow without pauses).
    limit = min(30.0, 6.0 + len(text) / 40)

    async def run() -> bytes:
        chunks = []
        proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")  # aiohttp ignores proxy env vars by default
        async for chunk in edge_tts.Communicate(text, voice, proxy=proxy).stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    # Streamlit script threads have no running loop, but be safe if one exists.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(asyncio.wait_for(run(), timeout=limit))
    box: dict = {}
    t = threading.Thread(target=lambda: box.update(audio=asyncio.run(asyncio.wait_for(run(), timeout=limit))))
    t.start()
    t.join()
    return box.get("audio", b"")


def _pyttsx3(text: str) -> bytes:
    import pyttsx3

    with _pyttsx_lock, tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "speech.wav"
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.save_to_file(text, str(out))
        engine.runAndWait()
        engine.stop()
        return out.read_bytes() if out.exists() else b""


def synthesize(text: str, voice: str | None = None, engine: str = "auto") -> tuple[bytes, str, str]:
    """Return (audio bytes, mime type, engine used). Empty bytes when no engine works."""
    voice = voice or config.DEFAULT_VOICE
    key = hashlib.sha1(f"{voice}|{engine}|{text}".encode()).hexdigest()[:20]
    cache = config.CACHE / "tts"
    for ext, mime in ((".mp3", "audio/mpeg"), (".wav", "audio/wav")):
        hit = cache / f"{key}{ext}"
        if hit.exists():
            return hit.read_bytes(), mime, "cache"

    attempts = []
    if engine in ("auto", "edge"):
        attempts.append(("edge-tts", ".mp3", "audio/mpeg", lambda: _edge(text, voice)))
    if engine in ("auto", "pyttsx3"):
        attempts.append(("pyttsx3", ".wav", "audio/wav", lambda: _pyttsx3(text)))
    for name, ext, mime, fn in attempts:
        try:
            audio = fn()
        except Exception as exc:
            log.warning("%s failed: %s", name, exc)
            continue
        if audio:
            try:
                cache.mkdir(parents=True, exist_ok=True)
                (cache / f"{key}{ext}").write_bytes(audio)
            except OSError:
                pass
            return audio, mime, name
    return b"", "", "none"
