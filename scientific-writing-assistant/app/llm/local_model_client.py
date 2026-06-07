"""
local_model_client.py — stub, not used in MVP.

# TODO: Implement Ollama HTTP client when LLM extraction is added.
#
#   Interface contract (implement this class):
#
#   class OllamaClient:
#       def __init__(self, model, base_url, timeout, mock_mode): ...
#       def is_available(self) -> bool: ...
#       def list_models(self) -> List[str]: ...
#       def generate(self, prompt: str, system: str = None) -> str: ...
#
#   Use stdlib urllib only (no requests dependency).
#   Set temperature=0.1 for factual extraction tasks.
#   Support mock_mode=True for testing without Ollama running.
#
#   Configurable via config.yaml:
#     llm.model      — model name (e.g. llama3.1, mistral, qwen2.5)
#     llm.base_url   — Ollama server URL
#     llm.timeout    — request timeout in seconds
#     llm.mock_mode  — return canned JSON instead of calling Ollama
"""


class OllamaConnectionError(Exception):
    pass


# TODO: replace this stub with the full OllamaClient implementation
class OllamaClient:
    """Stub — not functional until LLM integration is implemented."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "OllamaClient is not yet implemented. "
            "See TODO in app/llm/local_model_client.py."
        )
