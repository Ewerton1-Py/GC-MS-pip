"""Configuration loader for the Scientific Writing Assistant."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "llm": {
        "provider": "ollama",
        "model": "llama3.1",
        "base_url": "http://localhost:11434",
        "timeout": 120,
        "mock_mode": False,
    },
    "chunking": {
        "max_chunk_size": 2000,
        "overlap": 200,
    },
    "database": {
        "path": "data/database/papers.db",
    },
    "logging": {
        "level": "INFO",
        "file": "data/outputs/app.log",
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
    """Application configuration manager."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        self._data: Dict[str, Any] = self._deep_copy(DEFAULT_CONFIG)
        self._config_path = config_path or self._find_config()
        self._load()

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
            with open(self._config_path, "r", encoding="utf-8") as f:
                file_config = yaml.safe_load(f) or {}
            self._deep_merge(self._data, file_config)

    def _deep_copy(self, d: dict) -> dict:
        import copy
        return copy.deepcopy(d)

    def _deep_merge(self, base: dict, override: dict) -> None:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value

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
        """Set a config value at runtime (not persisted to disk)."""
        data = self._data
        for key in keys[:-1]:
            data = data.setdefault(key, {})
        data[keys[-1]] = value

    @property
    def llm_model(self) -> str:
        return self.get("llm", "model", default="llama3.1")

    @property
    def llm_base_url(self) -> str:
        return self.get("llm", "base_url", default="http://localhost:11434")

    @property
    def llm_timeout(self) -> int:
        return self.get("llm", "timeout", default=120)

    @property
    def mock_mode(self) -> bool:
        return bool(self.get("llm", "mock_mode", default=False))

    @property
    def max_chunk_size(self) -> int:
        return int(self.get("chunking", "max_chunk_size", default=2000))

    @property
    def chunk_overlap(self) -> int:
        return int(self.get("chunking", "overlap", default=200))

    @property
    def db_path(self) -> str:
        return self.get("database", "path", default="data/database/papers.db")

    @property
    def log_level(self) -> str:
        return self.get("logging", "level", default="INFO")

    @property
    def log_file(self) -> Optional[str]:
        return self.get("logging", "file")

    @property
    def priority_sections(self) -> List[str]:
        return self.get("sections", "priority", default=["Results", "Discussion"])

    @property
    def detectable_sections(self) -> List[str]:
        return self.get("sections", "detect", default=[])


_config_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """Return the singleton Config instance."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance


def reset_config() -> None:
    """Reset the singleton (useful for testing)."""
    global _config_instance
    _config_instance = None
