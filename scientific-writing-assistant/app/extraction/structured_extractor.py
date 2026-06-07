"""
Structured extractor — MVP version (regex-only, no LLM).

Runs domain-specific regex patterns (meteorite_extractor.py) over each chunk
and saves structured JSON to the extractions table immediately after chunking.

# TODO (next iteration): Replace or extend with LLM-based extraction via
#   app/llm/local_model_client.py and app/llm/prompts.py once Ollama
#   integration is added. The DB schema and caller interface are already
#   designed to accept LLM output in the same json_output field.
"""

import json
from datetime import datetime
from typing import Callable, List, Optional

from app.database.db import Database
from app.database.models import Extraction
from app.extraction.meteorite_extractor import extract_domain_specific
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)

ProgressFn = Callable[[int, int, str], None]


class StructuredExtractor:
    """
    MVP: extracts structured information using regex only.
    Saves results to the extractions table so the Literature Matrix
    is populated immediately after PDF import.
    """

    def __init__(self, db: Database) -> None:
        self.db = db
        self.config = get_config()

    def extract_chunk(
        self,
        chunk_db_id: int,
        chunk_text: str,
        source_trace: dict,
    ) -> Extraction:
        """Run regex extraction on one chunk and persist to DB."""
        result = extract_domain_specific(chunk_text)

        # Flatten compounds_by_group into a single list for the matrix column
        all_compounds: List[str] = []
        for items in result.compounds_by_group.values():
            all_compounds.extend(items)

        output = {
            "analytical_methods": result.analytical_methods,
            "compounds":          sorted(set(all_compounds)),
            "compounds_by_group": result.compounds_by_group,
            "isotope_systems":    result.isotope_systems,
            "quantitative_values": result.quantitative_values,
            "meteorites":         result.meteorites,
            "meteorite_classes":  result.meteorite_classes,
            # TODO (LLM): add what_was_measured, main_result, authors_interpretation,
            #   limitations_or_uncertainties, risk_of_overinterpretation, evidence_sentences
        }

        extraction = Extraction(
            chunk_id=chunk_db_id,
            json_output=json.dumps(output, ensure_ascii=False),
            model_name="regex",
            status="success",
        )
        extraction.id = self.db.insert_extraction(extraction)
        logger.debug(
            f"Regex extraction saved: chunk {chunk_db_id}, "
            f"methods={result.analytical_methods}, "
            f"compounds={len(all_compounds)}"
        )
        return extraction

    def extract_paper(
        self,
        paper_id: int,
        priority_only: bool = True,
        progress_fn: Optional[ProgressFn] = None,
    ) -> List[Extraction]:
        """
        Extract all (or priority) chunks for a paper.
        progress_fn(current, total, message) is called after each chunk.
        """
        priority = [p.lower() for p in self.config.priority_sections]
        chunks = self.db.get_chunks_for_paper(paper_id)

        if priority_only:
            def _section(c) -> str:
                try:
                    return json.loads(c.source_trace).get("section", "")
                except Exception:
                    return ""

            target = [
                c for c in chunks
                if any(p in _section(c).lower() for p in priority)
            ]
            if not target:
                logger.warning("No priority sections found — processing all chunks.")
                target = chunks
        else:
            target = chunks

        total = len(target)
        results: List[Extraction] = []

        for i, chunk in enumerate(target):
            if progress_fn:
                trace = {}
                try:
                    trace = json.loads(chunk.source_trace)
                except Exception:
                    pass
                progress_fn(
                    i, total,
                    f"{trace.get('section', '?')} — chunk {chunk.chunk_index}"
                )
            trace = {}
            try:
                trace = json.loads(chunk.source_trace)
            except Exception:
                pass
            ext = self.extract_chunk(chunk.id, chunk.text, trace)
            results.append(ext)

        if progress_fn:
            progress_fn(total, total, "Done")

        return results
