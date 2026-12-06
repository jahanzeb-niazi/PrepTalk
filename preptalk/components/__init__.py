"""Custom Streamlit components."""
from __future__ import annotations

from pathlib import Path

import streamlit.components.v1 as components

_voice_turn = components.declare_component("preptalk_voice_turn", path=str(Path(__file__).parent / "voice_turn"))


def voice_turn(**kwargs):
    """Hands-free interview turn: plays the question, records the answer until the candidate pauses, returns the audio.

    Returns None until the browser sends something, then a dict such as
    {"turn_id", "event": "answer"|"finished", "reason", "audio_b64", "mime", "duration_ms", "speech_ms", "browser_transcript"}.
    """
    return _voice_turn(key="preptalk_voice_turn", default=None, **kwargs)
