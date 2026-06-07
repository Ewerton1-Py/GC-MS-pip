"""
Extraction layer — two classes:

  StructuredExtractor  regex-only, runs automatically on PDF import.
  LLMExtractor         Ollama-backed, triggered manually by the user.

Both write to the same `extractions` table with different model_name values
("regex" vs the actual Ollama model name).  The Literature Matrix prefers the
most-recent LLM extraction for each chunk; regex results serve as a fallback.
"""

import json
from typing import Callable, List, Optional

from app.database.db import Database
from app.database.models import Extraction
from app.extraction.meteorite_extractor import extract_domain_specific
from app.utils.config import get_config
from app.utils.logger import get_logger

logger = get_logger(__name__)

ProgressFn = Callable[[int, int, str], None]


# ─────────────────────────────────────────────────────────────────────────────
# Regex-only extractor  (always runs on import, no LLM required)
# ─────────────────────────────────────────────────────────────────────────────

class StructuredExtractor:
    """
    Regex-based extraction using domain patterns from meteorite_extractor.py.
    Saves results immediately after chunking so the matrix is always populated.
    """

    def __init__(self, db: Database) -> None:
        self.db     = db
        self.config = get_config()

    def extract_chunk(
        self,
        chunk_db_id:  int,
        chunk_text:   str,
        source_trace: dict,
    ) -> Extraction:
        """Run regex patterns on one chunk and persist to DB."""
        result = extract_domain_specific(chunk_text)

        all_compounds: List[str] = []
        for items in result.compounds_by_group.values():
            all_compounds.extend(items)

        output = {
            "analytical_methods":  result.analytical_methods,
            "compounds":           sorted(set(all_compounds)),
            "compounds_by_group":  result.compounds_by_group,
            "isotope_systems":     result.isotope_systems,
            "quantitative_values": result.quantitative_values,
            "meteorites":          result.meteorites,
            "meteorite_classes":   result.meteorite_classes,
        }

        extraction = Extraction(
            chunk_id=chunk_db_id,
            json_output=json.dumps(output, ensure_ascii=False),
            model_name="regex",
            status="success",
        )
        extraction.id = self.db.insert_extraction(extraction)
        logger.debug(
            f"Regex chunk {chunk_db_id}: "
            f"methods={result.analytical_methods}, "
            f"compounds={len(all_compounds)}"
        )
        return extraction

    def extract_paper(
        self,
        paper_id:     int,
        priority_only: bool = True,
        progress_fn:  Optional[ProgressFn] = None,
    ) -> List[Extraction]:
        """Extract all (or priority) chunks for a paper."""
        priority = [p.lower() for p in self.config.priority_sections]
        chunks   = self.db.get_chunks_for_paper(paper_id)

        if priority_only:
            target = [
                c for c in chunks
                if any(p in _chunk_section(c).lower() for p in priority)
            ]
            if not target:
                logger.warning("No priority sections — processing all chunks.")
                target = chunks
        else:
            target = chunks

        results: List[Extraction] = []
        total = len(target)

        for i, chunk in enumerate(target):
            trace = _load_trace(chunk)
            if progress_fn:
                progress_fn(
                    i, total,
                    f"{trace.get('section', '?')} — chunk {chunk.chunk_index}",
                )
            results.append(self.extract_chunk(chunk.id, chunk.text, trace))

        if progress_fn:
            progress_fn(total, total, "Done")

        return results


# ─────────────────────────────────────────────────────────────────────────────
# LLM extractor  (Ollama-backed, triggered manually)
# ─────────────────────────────────────────────────────────────────────────────

class LLMExtractor:
    """
    Sends each chunk to a local Ollama model and saves the validated JSON
    to the extractions table.

    On invalid JSON the client makes one repair attempt before marking
    the extraction as "failed" and saving the raw response for debugging.
    """

    def __init__(self, db: Database, client) -> None:
        """
        Parameters
        ----------
        db     : Database instance
        client : OllamaClient instance (from app.llm.local_model_client)
        """
        self.db     = db
        self.client = client
        self.config = get_config()

    # ── Public API ────────────────────────────────────────────────────────

    def extract_chunk(
        self,
        chunk_db_id:  int,
        chunk_text:   str,
        source_trace: dict,
    ) -> Extraction:
        """
        Run LLM extraction on one chunk and save to DB.

        Steps:
          1. Truncate text to llm.max_chunk_chars.
          2. Build extraction prompt.
          3. Call Ollama.
          4. Validate JSON response.
          5. If invalid: one repair attempt.
          6. Save result (success or failed) to extractions table.
        """
        from app.llm.local_model_client import OllamaConnectionError
        from app.llm.prompts import (
            SYSTEM_SCIENTIFIC_EXTRACTION,
            extraction_prompt,
            repair_json_prompt,
        )
        from app.llm.validators import validate_extraction_json

        max_chars   = self.config.max_chunk_chars
        text        = chunk_text[:max_chars]
        if len(chunk_text) > max_chars:
            text += f"\n[… truncated at {max_chars} chars]"

        source_info = (
            f"{source_trace.get('paper_filename', '?')} | "
            f"{source_trace.get('section', '')} | "
            f"chunk {source_trace.get('chunk_index', '')}"
        )
        prompt = extraction_prompt(text, source_info)

        logger.info(f"LLM extract: chunk {chunk_db_id} ({source_info})")

        # ── Step 3: call model ────────────────────────────────────────────
        raw = ""
        try:
            raw = self.client.generate(
                prompt=prompt,
                system=SYSTEM_SCIENTIFIC_EXTRACTION,
            )
        except OllamaConnectionError as exc:
            logger.error(f"Ollama unreachable for chunk {chunk_db_id}: {exc}")
            return self._save(chunk_db_id, json.dumps({"error": str(exc)}), "failed")
        except Exception as exc:
            logger.exception(f"Unexpected error for chunk {chunk_db_id}")
            return self._save(chunk_db_id, json.dumps({"error": str(exc)}), "failed")

        # ── Step 4: validate ──────────────────────────────────────────────
        ok, parsed, err = validate_extraction_json(raw)

        # ── Step 5: repair if needed (one attempt) ────────────────────────
        if not ok:
            logger.warning(
                f"Chunk {chunk_db_id}: invalid JSON ({err}). Attempting repair."
            )
            try:
                repaired = self.client.generate(repair_json_prompt(raw))
                ok, parsed, err = validate_extraction_json(repaired)
            except Exception as exc:
                logger.error(f"Repair call failed: {exc}")
                ok = False

        # ── Step 6: persist ───────────────────────────────────────────────
        if ok and parsed is not None:
            output = json.dumps(parsed, ensure_ascii=False)
            status = "success"
            logger.debug(f"Chunk {chunk_db_id}: extraction OK")
        else:
            logger.error(
                f"Chunk {chunk_db_id}: extraction failed after repair. Reason: {err}"
            )
            output = json.dumps(
                {"error": err, "raw_excerpt": raw[:500]},
                ensure_ascii=False,
            )
            status = "failed"

        model_label = "mock" if self.client.mock_mode else self.client.model
        return self._save(chunk_db_id, output, status, model_label)

    def extract_paper(
        self,
        paper_id:     int,
        priority_only: bool = True,
        progress_fn:  Optional[ProgressFn] = None,
    ) -> List[Extraction]:
        """Extract all (or priority) chunks for a paper via LLM."""
        priority = [p.lower() for p in self.config.priority_sections]
        chunks   = self.db.get_chunks_for_paper(paper_id)

        if priority_only:
            target = [
                c for c in chunks
                if any(p in _chunk_section(c).lower() for p in priority)
            ]
            if not target:
                logger.warning("No priority sections — processing all chunks.")
                target = chunks
        else:
            target = chunks

        total   = len(target)
        results: List[Extraction] = []

        for i, chunk in enumerate(target):
            trace = _load_trace(chunk)
            if progress_fn:
                progress_fn(
                    i, total,
                    f"{trace.get('section', '?')} — chunk {chunk.chunk_index}",
                )
            results.append(self.extract_chunk(chunk.id, chunk.text, trace))

        if progress_fn:
            progress_fn(total, total, "Done")

        return results

    # ── Internal ──────────────────────────────────────────────────────────

    def _save(
        self,
        chunk_id:   int,
        output:     str,
        status:     str,
        model_name: Optional[str] = None,
    ) -> Extraction:
        if model_name is None:
            model_name = "mock" if self.client.mock_mode else self.client.model
        ext = Extraction(
            chunk_id=chunk_id,
            json_output=output,
            model_name=model_name,
            status=status,
        )
        ext.id = self.db.insert_extraction(ext)
        return ext


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_trace(chunk) -> dict:
    try:
        return json.loads(chunk.source_trace)
    except Exception:
        return {}


def _chunk_section(chunk) -> str:
    return _load_trace(chunk).get("section", "")
