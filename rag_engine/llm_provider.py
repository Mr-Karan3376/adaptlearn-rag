import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]

class LLMProvider:
    """
    Unified AI backend with automatic failover:
      1. Google Gemini API (via google-genai SDK) when GEMINI_API_KEY is configured
      2. Local Ollama server when reachable at OLLAMA_URL
      3. Grounded Offline RAG fallback (returns None so study_generator runs deterministic synthesis)
    """

    def __init__(self) -> None:
        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
        self.ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        self.last_error: str | None = None

    def configure(
        self,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        ollama_url: str | None = None,
        ollama_model: str | None = None,
    ) -> dict[str, Any]:
        if gemini_api_key is not None:
            self.gemini_api_key = gemini_api_key.strip()
        if gemini_model:
            self.gemini_model = gemini_model.strip()
        if ollama_url:
            self.ollama_url = ollama_url.strip().rstrip("/")
        if ollama_model:
            self.ollama_model = ollama_model.strip()
        self.last_error = None
        return self.get_status()

    def _is_ollama_reachable(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.ollama_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                return resp.status == 200
        except Exception:
            return False

    def get_status(self) -> dict[str, Any]:
        if self.gemini_api_key:
            active_mode = "gemini"
        elif self._is_ollama_reachable():
            active_mode = "ollama"
        else:
            active_mode = "offline_rag"

        return {
            "active_mode": active_mode,
            "gemini_configured": bool(self.gemini_api_key),
            "gemini_model": self.gemini_model,
            "ollama_url": self.ollama_url,
            "ollama_model": self.ollama_model,
            "last_error": self.last_error,
        }

    def _call_gemini(self, prompt: str, system_instruction: str, temperature: float = 0.3) -> tuple[str | None, str | None]:
        if not self.gemini_api_key:
            return None, None

        client = genai.Client(api_key=self.gemini_api_key)
        candidate_models = [self.gemini_model] + [m for m in DEFAULT_GEMINI_MODELS if m != self.gemini_model]
        last_err = None

        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    self.gemini_model = model_name
                    self.last_error = None
                    return text, f"gemini ({model_name})"
            except Exception as exc:
                last_err = str(exc)
                # Stop retrying other models if key itself is invalid
                if "API_KEY_INVALID" in last_err or "401" in last_err or "UNAUTHENTICATED" in last_err:
                    break

        self.last_error = last_err
        return None, None

    def _call_ollama(self, prompt: str, system_instruction: str, temperature: float = 0.3) -> tuple[str | None, str | None]:
        if not self._is_ollama_reachable():
            return None, None
        payload = json.dumps({
            "model": self.ollama_model,
            "system": system_instruction,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = (data.get("response") or "").strip()
                if text:
                    self.last_error = None
                    return text, f"ollama ({self.ollama_model})"
        except Exception as exc:
            self.last_error = str(exc)
        return None, None

    def generate_text(
        self,
        prompt: str,
        system_instruction: str = "You are AdaptLearn, a clear, curriculum-grounded academic tutor.",
        temperature: float = 0.3,
    ) -> tuple[str | None, str]:
        text, provider = self._call_gemini(prompt, system_instruction, temperature)
        if text and provider:
            return text, provider

        text, provider = self._call_ollama(prompt, system_instruction, temperature)
        if text and provider:
            return text, provider

        return None, "offline_rag"

    def generate_json(
        self,
        prompt: str,
        system_instruction: str = "Return ONLY valid JSON with no markdown or extra commentary.",
        temperature: float = 0.25,
    ) -> tuple[Any | None, str]:
        raw, provider = self.generate_text(prompt, system_instruction, temperature)
        if not raw:
            return None, "offline_rag"

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
        try:
            return json.loads(cleaned), provider
        except json.JSONDecodeError:
            # Extract first JSON array or object block if model wrapped prose around it
            match = re.search(r"(\[.*\]|\{.*\})", cleaned, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1)), provider
                except json.JSONDecodeError:
                    pass
        return None, "offline_rag"