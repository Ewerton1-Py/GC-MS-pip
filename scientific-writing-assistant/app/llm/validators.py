"""
Validate and sanitise LLM JSON output.

validate_extraction_json(raw) → (ok, parsed_dict, error_message)

Strategy:
  1. Strip markdown code fences if present.
  2. Try json.loads on the full string.
  3. If that fails, try to extract the outermost {...} block.
  4. Check all required keys are present.
  5. Coerce list fields to lists; coerce string fields to non-empty strings.
  6. Return (True, sanitised_dict, "") on success.
  7. Return (False, None, reason) on failure — let the caller do one repair retry.
"""

import json
from typing import Dict, Optional, Tuple

from app.utils.logger import get_logger

logger = get_logger(__name__)


REQUIRED_KEYS = [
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

_LIST_KEYS = [
    "important_terms",
    "compounds",
    "meteorites_or_samples",
    "isotope_systems",
    "quantitative_values",
    "evidence_sentences",
]

_STRING_KEYS = [
    "what_was_measured",
    "sample_or_material",
    "analytical_method",
    "main_result",
    "authors_interpretation",
    "limitations_or_uncertainties",
    "useful_for_my_manuscript",
    "risk_of_overinterpretation",
]


def validate_extraction_json(raw: str) -> Tuple[bool, Optional[Dict], str]:
    """
    Parse, validate, and sanitise an extraction response.

    Returns
    -------
    (True,  sanitised_dict, "")       on success
    (False, None,           reason)   on failure
    """
    cleaned = _strip_code_fences(raw.strip())
    parsed  = _parse_json(cleaned)
    if parsed is None:
        return False, None, "Response could not be parsed as JSON."

    # ── Required keys ─────────────────────────────────────────────────────
    missing = [k for k in REQUIRED_KEYS if k not in parsed]
    if missing:
        return False, None, f"Missing required keys: {missing}"

    # ── Coerce list fields ────────────────────────────────────────────────
    for key in _LIST_KEYS:
        val = parsed.get(key)
        if isinstance(val, list):
            # Remove blank entries
            parsed[key] = [str(v).strip() for v in val if str(v).strip()]
        elif val and str(val).strip():
            # Scalar accidentally put in a list field → wrap it
            parsed[key] = [str(val).strip()]
        else:
            parsed[key] = []

    # ── Coerce string fields ──────────────────────────────────────────────
    for key in _STRING_KEYS:
        val = parsed.get(key)
        s   = str(val).strip() if val is not None else ""
        parsed[key] = s if s else "not reported"

    return True, parsed, ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers."""
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    # Drop first line (```json / ```) and last line (```)
    inner = lines[1:]
    if inner and inner[-1].strip().lstrip("`") == "":
        inner = inner[:-1]
    return "\n".join(inner).strip()


def _parse_json(text: str) -> Optional[Dict]:
    """
    Try json.loads first; on failure try to extract the first {...} block.
    Returns a dict or None.
    """
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # Embedded object — scan for the outermost braces
    start = text.find("{")
    end   = text.rfind("}") + 1
    if 0 <= start < end:
        try:
            result = json.loads(text[start:end])
            if isinstance(result, dict):
                logger.debug("Extracted embedded JSON object from LLM response.")
                return result
        except (json.JSONDecodeError, ValueError):
            pass

    return None
