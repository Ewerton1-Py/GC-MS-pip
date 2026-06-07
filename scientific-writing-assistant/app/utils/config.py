"""Configuration loader for the Scientific Writing Assistant."""

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "llm": {
        "ollama_url":      "http://localhost:11434",
        "model_name":      "llama3.1",
        "max_chunk_chars": 2000,
        "temperature":     0.1,
        "timeout":         120,
        "mock_mode":       False,
    },
    "chunking": {
        "max_chunk_size": 2000,
    },
    "database": {
        "path": "data/database/papers.db",
    },
    "logging": {
        "level": "INFO",
        "file":  "data/outputs/app.log",
    },
    "sections": {
        "priority": ["Results", "Discussion", "Results and Discussion"],
        "detect": [
            "Abstract", "Introduction", "Background",
            "Materials and Methods", "Methods", "Experimental",
            "Results", "Discussion", "Results and Discussion",
            "Conclusion", "References", "Supplementary",
        ],
    },
}


class Config:
    """Application configuration manager (singleton via get_config())."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        self._data: Dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self._config_path = config_path or self._find_config()
        self._load()

    # ── Internal ──────────────────────────────────────────────────────────

    def _find_config(self) -> Optional[str]:
        candidates = [
            "config.yaml",
            str(Path(__file__).parent.parent.parent / "config.yaml"),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load(self) -> None:
        if self._config_path and os.path.exists(self._config_path):
            with open(self._config_path, "r", encoding="utf-8") as fh:
                file_cfg = yaml.safe_load(fh) or {}
            self._deep_merge(self._data, file_cfg)

    def _deep_merge(self, base: dict, override: dict) -> None:
        for key, val in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(val, dict):
                self._deep_merge(base[key], val)
            else:
                base[key] = val

    # ── Generic accessor ──────────────────────────────────────────────────

    def get(self, *keys: str, default: Any = None) -> Any:
        data = self._data
        for key in keys:
            if not isinstance(data, dict):
                return default
            data = data.get(key, default)
            if data is None:
                return default
        return data

    def set(self, *keys: str, value: Any) -> None:
        """Set a runtime value (not written to disk)."""
        data = self._data
        for key in keys[:-1]:
            data = data.setdefault(key, {})
        data[keys[-1]] = value

    # ── LLM properties ────────────────────────────────────────────────────

    @property
    def ollama_url(self) -> str:
        return self.get("llm", "ollama_url", default="http://localhost:11434")

    @property
    def model_name(self) -> str:
        return self.get("llm", "model_name", default="llama3.1")

    @property
    def max_chunk_chars(self) -> int:
        return int(self.get("llm", "max_chunk_chars", default=2000))

    @property
    def temperature(self) -> float:
        return float(self.get("llm", "temperature", default=0.1))

    @property
    def llm_timeout(self) -> int:
        return int(self.get("llm", "timeout", default=120))

    @property
    def mock_mode(self) -> bool:
        return bool(self.get("llm", "mock_mode", default=False))

    # ── Chunking properties ───────────────────────────────────────────────

    @property
    def max_chunk_size(self) -> int:
        return int(self.get("chunking", "max_chunk_size", default=2000))

    # ── Database / logging properties ─────────────────────────────────────

    @property
    def db_path(self) -> str:
        return self.get("database", "path", default="data/database/papers.db")

    @property
    def log_level(self) -> str:
        return self.get("logging", "level", default="INFO")

    @property
    def log_file(self) -> Optional[str]:
        return self.get("logging", "file")

    # ── Section properties ────────────────────────────────────────────────

    @property
    def priority_sections(self) -> List[str]:
        return self.get("sections", "priority", default=["Results", "Discussion"])

    @property
    def detectable_sections(self) -> List[str]:
        return self.get("sections", "detect", default=[])


# ── Singleton ─────────────────────────────────────────────────────────────────

_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    global _instance
    if _instance is None:
        _instance = Config(config_path)
    return _instance


def reset_config() -> None:
    """Reset the singleton — useful in tests."""
    global _instance
    _instance = None
