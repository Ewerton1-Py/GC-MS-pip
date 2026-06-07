"""Validate and sanitise LLM JSON output."""

import json
from typing import Dict, Optional, Tuple

from app.utils.logger import get_logger

logger = get_logger(__name__)


_EXTRACTION_REQUIRED = [
    "what_was_measured",
    "sample_or_material",
    "analytical_method",
    "main_result",
    "authors_interpretation",
    "limitations_or_uncertainties",
    "useful_for_my_manuscript",
    "risk_of_overinterpretation",
    "important_terms",
    "compounds",
    "meteorites_or_samples",
    "isotope_systems",
    "quantitative_values",
    "evidence_sentences",
]

_COMPARISON_REQUIRED = [
    "common_findings",
    "conflicting_findings",
    "methodological_differences",
    "confidence_level",
    "relevance_to_manuscript",
]

_LIST_KEYS = [
    "important_terms", "compounds", "meteorites_or_samples",
    "isotope_systems", "quantitative_values", "evidence_sentences",
]


# ── Public helpers ────────────────────────────────────────────────────────────

def validate_extraction_json(
    raw: str,
) -> Tuple[bool, Optional[Dict], str]:
    """
    Parse and validate extraction output.

    Returns (ok, parsed_dict, error_message).
    """
    text = strip_code_block(raw.strip())
    parsed = _parse_json(text)
    if parsed is None:
        return False, None, "Response is not valid JSON."

    missing = [k for k in _EXTRACTION_REQUIRED if k not in parsed]
    if missing:
        return False, None, f"Missing keys: {missing}"

    # Sanitise: ensure list fields are lists
    for key in _LIST_KEYS:
        if not isinstance(parsed.get(key), list):
            parsed[key] = []

    # Sanitise: ensure critical string fields are not blank
    for key in ("what_was_measured", "main_result", "analytical_method"):
        if not parsed.get(key) or not str(parsed[key]).strip():
            parsed[key] = "not reported"

    return True, parsed, ""


def validate_comparison_json(
    raw: str,
) -> Tuple[bool, Optional[Dict], str]:
    """Parse and validate comparison output."""
    text = strip_code_block(raw.strip())
    parsed = _parse_json(text)
    if parsed is None:
        return False, None, "Response is not valid JSON."
    missing = [k for k in _COMPARISON_REQUIRED if k not in parsed]
    if missing:
        return False, None, f"Missing keys: {missing}"
    # Ensure list fields
    for key in ("common_findings", "conflicting_findings",
                "methodological_differences", "analyte_differences",
                "isotope_differences", "gaps_in_literature"):
        if not isinstance(parsed.get(key), list):
            parsed[key] = []
    return True, parsed, ""


def strip_code_block(text: str) -> str:
    """Remove markdown code-fence wrappers (```json ... ```)."""
    if text.startswith("```"):
        lines = text.splitlines()
        inner = lines[1:]
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        return "\n".join(inner).strip()
    return text


def _parse_json(text: str) -> Optional[Dict]:
    """Try json.loads, then try to extract embedded JSON object."""
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # Try extracting the outermost {...} block
    start = text.find("{")
    end = text.rfind("}") + 1
    if 0 <= start < end:
        try:
            result = json.loads(text[start:end])
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    return None
