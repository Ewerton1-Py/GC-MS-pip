"""
Ollama local model client.

Uses stdlib urllib only — no external HTTP libraries required.
Reads defaults from config.yaml (llm.ollama_url, llm.model_name, etc.).
Supports mock_mode for testing without a running Ollama instance.
"""

import json
import urllib.error
import urllib.request
from typing import List, Optional

from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Mock response ─────────────────────────────────────────────────────────────

_MOCK_RESPONSE: dict = {
    "what_was_measured":          "Carbonyl compounds in meteorite extract (mock mode)",
    "sample_or_material":         "Mock meteorite sample",
    "analytical_method":          "GC-MS with PFBHA derivatization (mock)",
    "main_result":                "Mock result — no LLM was called.",
    "authors_interpretation":     "Mock interpretation",
    "limitations_or_uncertainties": "Mock mode active — this is not a real extraction.",
    "useful_for_my_manuscript":   "Not applicable in mock mode.",
    "risk_of_overinterpretation": "low — mock data only",
    "important_terms":            ["mock", "carbonyl", "GC-MS"],
    "compounds":                  ["formaldehyde (mock)", "acetaldehyde (mock)"],
    "meteorites_or_samples":      ["Mock Meteorite CM2"],
    "isotope_systems":            [],
    "quantitative_values":        ["12 ± 1 ppb (mock)"],
    "evidence_sentences":         [
        "This is a mock evidence sentence copied from the source text (mock mode)."
    ],
}


# ── Client ────────────────────────────────────────────────────────────────────

class OllamaConnectionError(Exception):
    """Raised when the Ollama server cannot be reached."""


class OllamaClient:
    """
    HTTP client for a locally running Ollama instance.

    All requests are made synchronously using urllib.request.
    Raise OllamaConnectionError on network failures so the caller
    can handle it gracefully (e.g. mark extraction as failed).
    """

    def __init__(
        self,
        model:       Optional[str]   = None,
        base_url:    Optional[str]   = None,
        timeout:     Optional[int]   = None,
        temperature: Optional[float] = None,
        mock_mode:   Optional[bool]  = None,
    ) -> None:
        cfg = get_config()
        self.model       = model       or cfg.model_name
        self.base_url    = (base_url   or cfg.ollama_url).rstrip("/")
        self.timeout     = timeout     if timeout     is not None else cfg.llm_timeout
        self.temperature = temperature if temperature is not None else cfg.temperature
        self.mock_mode   = mock_mode   if mock_mode   is not None else cfg.mock_mode

    # ── Public API ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """
        Return True if Ollama is reachable and the configured model is loaded.
        Uses a short (5 s) timeout so the GUI status indicator stays responsive.
        """
        if self.mock_mode:
            return True
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/api/tags", timeout=5
            ) as resp:
                data = json.loads(resp.read().decode())
            names = [m.get("name", "") for m in data.get("models", [])]
            return any(self.model in n for n in names)
        except Exception as exc:
            logger.debug(f"Ollama availability check failed: {exc}")
            return False

    def list_models(self) -> List[str]:
        """Return the names of all models currently loaded in Ollama."""
        if self.mock_mode:
            return [f"mock-model ({self.model})"]
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/api/tags", timeout=5
            ) as resp:
                data = json.loads(resp.read().decode())
            return [m.get("name", "") for m in data.get("models", [])]
        except Exception as exc:
            logger.warning(f"Could not list Ollama models: {exc}")
            return []

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        """
        Send a completion request to Ollama and return the response text.

        Uses /api/generate with stream=false.
        Raises OllamaConnectionError on network failure.
        """
        if self.mock_mode:
            logger.info("mock_mode=true — returning canned extraction response.")
            return json.dumps(_MOCK_RESPONSE, ensure_ascii=False)

        payload: dict = {
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p":       0.9,
                "num_predict": 2048,
            },
        }
        if system:
            payload["system"] = system

        body = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode())
            text = result.get("response", "")
            logger.debug(f"Ollama response: {len(text)} chars")
            return text
        except urllib.error.URLError as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}: {exc}"
            ) from exc
        except Exception as exc:
            raise OllamaConnectionError(
                f"Unexpected error calling Ollama: {exc}"
            ) from exc
