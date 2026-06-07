"""Method extraction: regex first, optional LLM cleanup."""

import json
from typing import Dict, Optional

from app.extraction.meteorite_extractor import extract_domain_specific
from app.llm.validators import strip_code_block, _parse_json
from app.utils.logger import get_logger

logger = get_logger(__name__)


class MethodExtractor:
    """Extracts analytical method details from paper text."""

    def __init__(self, client=None) -> None:
        self._client = client  # OllamaClient or None

    def extract(self, text: str) -> Dict:
        """
        Extract method information.
        Phase 1: regex-based domain extraction.
        Phase 2: optional LLM refinement for sample_preparation detail.
        """
        domain = extract_domain_specific(text)

        result: Dict = {
            "analytical_methods": domain.analytical_methods,
            "isotope_systems": domain.isotope_systems,
            "compounds_by_group": domain.compounds_by_group,
            "meteorites": domain.meteorites,
            "meteorite_classes": domain.meteorite_classes,
            "quantitative_values": domain.quantitative_values,
            "sample_preparation": "not reported",
            "llm_notes": "",
        }

        if self._client and not self._client.mock_mode:
            try:
                from app.llm.prompts import method_extraction_prompt
                prompt = method_extraction_prompt(text[:3000])
                raw = self._client.generate(prompt)
                parsed = _parse_json(strip_code_block(raw.strip()))
                if parsed:
                    for key in ("derivatization", "instruments",
                                "columns_or_conditions", "detection_limits",
                                "standards_used"):
                        if isinstance(parsed.get(key), list):
                            result[key] = parsed[key]
                    result["sample_preparation"] = parsed.get(
                        "sample_preparation", "not reported"
                    )
                    result["llm_notes"] = parsed.get("notes", "")
                    # Merge LLM-found methods with regex-found ones
                    if isinstance(parsed.get("analytical_methods"), list):
                        combined = list(set(
                            result["analytical_methods"] + parsed["analytical_methods"]
                        ))
                        result["analytical_methods"] = combined
            except Exception as exc:
                logger.warning(f"LLM method extraction skipped: {exc}")

        return result
