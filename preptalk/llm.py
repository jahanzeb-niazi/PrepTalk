"""LLM providers behind one interface: Gemini, Groq (Llama 3.1 8B), Ollama (local Llama 3.1 8B) or none."""
from __future__ import annotations

import json
import logging
import os
import re
import time

import requests

from . import config

log = logging.getLogger(__name__)
PROVIDERS = ["Gemini", "Groq (Llama 3.1 8B)", "Ollama (local Llama 3.1 8B)", "None (offline mode)"]


class LLMError(RuntimeError):
    pass


class LLM:
    """``complete`` returns text; ``complete_json`` returns parsed JSON or raises LLMError.

    ``tier`` lets a provider use a cheaper/faster model for frequent calls ("fast": follow-ups, per-answer rubric)
    and a stronger one for rare, important calls ("smart": interview plan, coaching summary). Providers with a
    single model ignore it. ``events`` collects user-visible notes such as a quota fallback.
    """

    name = "none"
    available = False

    def __init__(self):
        self.events: list[str] = []

    def complete(self, prompt: str, system: str = "", json_mode: bool = False, temperature: float = 0.4, tier: str = "fast") -> str:
        raise LLMError("No LLM configured")

    def complete_json(self, prompt: str, system: str = "", temperature: float = 0.3, tier: str = "fast"):
        text = self.complete(prompt, system=system, json_mode=True, temperature=temperature, tier=tier)
        return parse_json(text)

    def note(self, msg: str) -> None:
        if msg not in self.events:
            self.events.append(msg)


_SKIP_WORDS = ("tts", "image", "live", "audio", "embedding", "robotics", "computer-use", "transcribe", "translate", "thinking", "omni", "veo",
               "imagen", "lyria", "genie", "aqa", "learnlm", "nano")


def rank_gemini_models(names: list[str]) -> dict[str, list[str]]:
    """Order available Gemini model IDs for each tier.

    fast  : newest Flash-Lite first (highest free quota and lowest latency), then Flash, then Gemma.
    smart : newest Flash first (best quality with a free quota), then Flash-Lite, then Gemma.
    Pro models are excluded: they have no free-tier quota. Preview/experimental variants rank after stable ones.
    """
    lite, flash, gemma = [], [], []
    for full in names:
        n = full.split("/")[-1].lower()
        if any(w in n for w in _SKIP_WORDS):
            continue
        m = re.match(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?(?:-(.*))?$", n)
        if m:
            version, is_lite, suffix = float(m.group(1)), bool(m.group(2)), m.group(3) or ""
            stable = 0 if not suffix else (1 if suffix.isdigit() else 2)  # "", "001", "preview-xx"
            (lite if is_lite else flash).append((-version, stable, n))
            continue
        g = re.match(r"gemma-(\d+)-(\d+)b(?:-it)?$", n)
        if g:
            gemma.append((-int(g.group(1)), -int(g.group(2)), n))
    order = lambda xs: [x[-1] for x in sorted(xs)]  # noqa: E731
    lite, flash, gemma = order(lite), order(flash), order(gemma)
    return {"fast": lite + flash + gemma, "smart": flash + lite + gemma}


# Used when the model list cannot be fetched. The "-latest" aliases follow Google's current Flash / Flash-Lite.
FALLBACK_CHAINS = {"fast": ["gemini-flash-lite-latest", "gemini-2.5-flash-lite", "gemini-flash-latest"],
                   "smart": ["gemini-flash-latest", "gemini-2.5-flash", "gemini-flash-lite-latest"]}


class GeminiLLM(LLM):
    """Gemini with automatic model selection per tier and fallback when a model's quota is used up."""

    available = True
    _cooldown: dict[str, float] = {}  # model -> time until which it is skipped (shared across sessions in this process)

    def __init__(self, api_key: str, fast: str = "", smart: str = ""):
        super().__init__()
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.chains = self._discover()
        if fast:
            self.chains["fast"] = [fast] + [m for m in self.chains["fast"] if m != fast]
        if smart:
            self.chains["smart"] = [smart] + [m for m in self.chains["smart"] if m != smart]
        self.name = f"gemini (fast: {self.chains['fast'][0]}, smart: {self.chains['smart'][0]})"

    def _discover(self) -> dict[str, list[str]]:
        try:
            names = [m.name for m in self._client.models.list()
                     if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
            chains = rank_gemini_models(names)
            if chains["fast"] and chains["smart"]:
                self.available_models = [n.split("/")[-1] for n in names]
                return chains
        except Exception as exc:
            log.warning("Could not list Gemini models (%s); using default chain", exc)
        self.available_models = []
        return {k: list(v) for k, v in FALLBACK_CHAINS.items()}

    def _config(self, model, system, json_mode, temperature):
        from google.genai import types

        if model.startswith("gemma"):  # Gemma on the Gemini API: no system instruction or JSON mode
            return types.GenerateContentConfig(temperature=temperature)
        return types.GenerateContentConfig(system_instruction=system or None, temperature=temperature,
                                           response_mime_type="application/json" if json_mode else "text/plain")

    def complete(self, prompt, system="", json_mode=False, temperature=0.4, tier="fast"):
        errors = []
        now = time.time()
        for model in self.chains.get(tier, self.chains["fast"]):
            if self._cooldown.get(model, 0) > now:
                continue
            contents = (f"{system}\n\n{prompt}" if system else prompt) if model.startswith("gemma") else prompt
            try:
                resp = self._client.models.generate_content(model=model, contents=contents, config=self._config(model, system, json_mode, temperature))
                if not resp.text:
                    raise LLMError("empty response")
                if model != self.chains[tier][0]:
                    self.note(f"Gemini: {self.chains[tier][0]} unavailable, used {model} instead.")
                self.last_model = model
                return resp.text
            except Exception as exc:
                msg = str(exc)
                errors.append(f"{model}: {msg[:120]}")
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    per_day = "PerDay" in msg or "per day" in msg.lower()
                    self._cooldown[model] = now + (6 * 3600 if per_day else 60)
                    self.note(f"Gemini quota reached for {model}{' (daily limit)' if per_day else ''}; switching model.")
                elif "404" in msg or "NOT_FOUND" in msg or "not supported" in msg.lower():
                    self._cooldown[model] = now + 24 * 3600
                elif "API key" in msg or "PERMISSION_DENIED" in msg or "401" in msg or "403" in msg:
                    raise LLMError(f"Gemini rejected the API key: {msg[:160]}") from exc
        raise LLMError("All Gemini models failed or are over quota: " + " | ".join(errors[-3:]))


class GroqLLM(LLM):
    available = True

    def __init__(self, api_key: str, model: str | None = None):
        super().__init__()
        self.model = model or config.GROQ_MODEL
        self.name = f"groq:{self.model}"
        self._key = api_key

    def complete(self, prompt, system="", json_mode=False, temperature=0.4, tier="fast"):
        body = {
            "model": self.model,
            "temperature": temperature,
            "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self._key}"},
                json=body,
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMError(f"Groq request failed: {exc}") from exc


class OllamaLLM(LLM):
    available = True

    def __init__(self, model: str | None = None, url: str | None = None):
        super().__init__()
        self.model = model or config.OLLAMA_MODEL
        self.url = (url or config.OLLAMA_URL).rstrip("/")
        self.name = f"ollama:{self.model}"

    def complete(self, prompt, system="", json_mode=False, temperature=0.4, tier="fast"):
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
        }
        if json_mode:
            body["format"] = "json"
        try:
            r = requests.post(f"{self.url}/api/chat", json=body, timeout=180)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except Exception as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc


def parse_json(text: str):
    """Parse model output that should be JSON, tolerating code fences and stray prose."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError("Model did not return valid JSON")


def make_llm(provider: str, api_key: str = "", model: str = "", smart_model: str = "") -> LLM:
    """Build a provider. Falls back to the offline ``LLM`` when it cannot be configured."""
    try:
        if provider.startswith("Gemini"):
            key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
            return GeminiLLM(key, fast=model or os.getenv("GEMINI_FAST_MODEL", ""), smart=smart_model or os.getenv("GEMINI_SMART_MODEL", "")) if key else LLM()
        if provider.startswith("Groq"):
            key = api_key or os.getenv("GROQ_API_KEY", "")
            return GroqLLM(key, model or None) if key else LLM()
        if provider.startswith("Ollama"):
            return OllamaLLM(model or None)
    except Exception as exc:
        log.warning("Could not initialise %s: %s", provider, exc)
    return LLM()
