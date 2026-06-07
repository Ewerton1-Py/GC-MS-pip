"""Ollama local model client using stdlib urllib only."""

import json
import urllib.error
import urllib.request
from typing import List, Optional

from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)


_MOCK_EXTRACTION = {
    "what_was_measured": "Mock measurement (mock mode enabled)",
    "sample_or_material": "Mock sample",
    "analytical_method": "Mock GC-MS",
    "main_result": "Mock result returned for testing — no LLM was called.",
    "authors_interpretation": "Mock interpretation",
    "limitations_or_uncertainties": "Mock mode active — no real extraction performed.",
    "useful_for_my_manuscript": "Not applicable in mock mode.",
    "risk_of_overinterpretation": "low — mock data only",
    "important_terms": ["mock", "test"],
    "compounds": [],
    "meteorites_or_samples": [],
    "isotope_systems": [],
    "quantitative_values": [],
    "evidence_sentences": ["This is a mock response for testing without Ollama."],
}


class OllamaConnectionError(Exception):
    pass


class OllamaClient:
    """HTTP client for a locally running Ollama instance."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        mock_mode: Optional[bool] = None,
    ) -> None:
        cfg = get_config()
        self.model = model or cfg.llm_model
        self.base_url = (base_url or cfg.llm_base_url).rstrip("/")
        self.timeout = timeout if timeout is not None else cfg.llm_timeout
        self.mock_mode = mock_mode if mock_mode is not None else cfg.mock_mode

    # ── Public API ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama is running and the configured model is loaded."""
        if self.mock_mode:
            return True
        try:
            url = f"{self.base_url}/api/tags"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            loaded = [m.get("name", "") for m in data.get("models", [])]
            return any(self.model in m for m in loaded)
        except Exception as exc:
            logger.warning(f"Ollama not reachable: {exc}")
            return False

    def list_models(self) -> List[str]:
        """Return list of model names available in the Ollama instance."""
        if self.mock_mode:
            return ["mock-model"]
        try:
            url = f"{self.base_url}/api/tags"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            return [m.get("name", "") for m in data.get("models", [])]
        except Exception as exc:
            logger.warning(f"Could not list models: {exc}")
            return []

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        """
        Send a generation request to Ollama.
        Returns the model's text response.
        """
        if self.mock_mode:
            logger.info("Mock mode: returning canned extraction response.")
            return json.dumps(_MOCK_EXTRACTION)

        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
                "num_predict": 2048,
            },
        }
        if system:
            payload["system"] = system

        url = f"{self.base_url}/api/generate"
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode())
            text = result.get("response", "")
            logger.debug(f"LLM response: {len(text)} chars")
            return text
        except urllib.error.URLError as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}: {exc}"
            ) from exc
