"""Orchestrates structured LLM extraction for paper chunks."""

import json
from datetime import datetime
from typing import Callable, List, Optional

from app.database.db import Database
from app.database.models import Extraction
from app.llm.local_model_client import OllamaClient, OllamaConnectionError
from app.llm.prompts import (
    SYSTEM_SCIENTIFIC_EXTRACTION,
    repair_json_prompt,
    scientific_chunk_summary_prompt,
)
from app.llm.validators import validate_extraction_json
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)

ProgressFn = Callable[[int, int, str], None]


class StructuredExtractor:
    """Runs extraction for all relevant chunks of one or more papers."""

    def __init__(
        self,
        db: Database,
        client: Optional[OllamaClient] = None,
    ) -> None:
        self.db = db
        self.client = client or OllamaClient()
        self.config = get_config()

    # ── Public API ────────────────────────────────────────────────────────

    def extract_chunk(
        self,
        chunk_db_id: int,
        chunk_text: str,
        source_trace: dict,
    ) -> Extraction:
        """
        Run extraction on one chunk, save to DB, and return the Extraction.
        """
        model_name = "mock" if self.client.mock_mode else self.client.model
        source_info = (
            f"{source_trace.get('paper_filename', '?')} | "
            f"{source_trace.get('section', '')} | "
            f"{source_trace.get('subsection') or ''} | "
            f"chunk {source_trace.get('chunk_index', '')}"
        )
        prompt = scientific_chunk_summary_prompt(chunk_text, source_info)

        logger.info(f"Extracting chunk {chunk_db_id}: {source_info[:80]}")

        raw = ""
        try:
            raw = self.client.generate(
                prompt=prompt,
                system=SYSTEM_SCIENTIFIC_EXTRACTION,
            )
        except OllamaConnectionError as exc:
            logger.error(f"Ollama unreachable: {exc}")
            return self._save_failed(chunk_db_id, model_name, str(exc))
        except Exception as exc:
            logger.error(f"Unexpected LLM error: {exc}")
            return self._save_failed(chunk_db_id, model_name, str(exc))

        ok, parsed, err = validate_extraction_json(raw)

        if not ok:
            logger.warning(f"Invalid JSON ({err}). Attempting repair.")
            try:
                repaired = self.client.generate(repair_json_prompt(raw))
                ok, parsed, err = validate_extraction_json(repaired)
            except Exception as exc:
                logger.error(f"Repair call failed: {exc}")
                ok = False

        if ok and parsed is not None:
            output = json.dumps(parsed, ensure_ascii=False)
            status = "success"
        else:
            logger.error(f"Extraction permanently failed for chunk {chunk_db_id}: {err}")
            output = json.dumps({"error": err, "raw_response_excerpt": raw[:400]})
            status = "failed"

        extraction = Extraction(
            chunk_id=chunk_db_id,
            json_output=output,
            model_name=model_name,
            status=status,
        )
        extraction.id = self.db.insert_extraction(extraction)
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
            def _chunk_section_name(c) -> str:
                try:
                    return json.loads(c.source_trace).get("section", "")
                except Exception:
                    return ""

            target = [
                c for c in chunks
                if any(p in _chunk_section_name(c).lower() for p in priority)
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
                progress_fn(i, total, f"{chunk.section_name} — chunk {chunk.chunk_index}")

            trace = json.loads(chunk.source_trace)
            extraction = self.extract_chunk(
                chunk_db_id=chunk.id,
                chunk_text=chunk.text,
                source_trace=trace,
            )
            results.append(extraction)

        if progress_fn:
            progress_fn(total, total, "Done")

        return results

    # ── Internals ─────────────────────────────────────────────────────────

    def _save_failed(
        self, chunk_id: int, model_name: str, error: str
    ) -> Extraction:
        extraction = Extraction(
            chunk_id=chunk_id,
            json_output=json.dumps({"error": error}),
            model_name=model_name,
            status="failed",
        )
        extraction.id = self.db.insert_extraction(extraction)
        return extraction
