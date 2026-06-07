"""CSV export for the Literature Matrix."""

import csv
from pathlib import Path
from typing import Dict, List

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Columns written to CSV (matches the flat dicts from db.get_all_matrix_rows)
_FIELDS = [
    "paper",
    "section",
    "subsection",
    "chunk_index",
    "source",
    "excerpt",
    "what_was_measured",
    "sample_or_material",
    "analytical_method",
    "main_result",
    "authors_interpretation",
    "limitations_or_uncertainties",
    "risk_of_overinterpretation",
    "compounds",
    "isotope_systems",
    "quantitative_values",
    "meteorites",
    "evidence_sentences",
]


def export_matrix_csv(rows: List[Dict], output_path: str) -> str:
    """
    Write literature matrix rows to a CSV file.
    List-valued fields are joined with '; '.
    Returns the output path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = {}
            for field in _FIELDS:
                val = row.get(field, "")
                if isinstance(val, list):
                    flat[field] = "; ".join(str(v) for v in val) if val else ""
                else:
                    flat[field] = str(val) if val is not None else ""
            writer.writerow(flat)

    logger.info(f"Exported {len(rows)} rows → {output_path}")
    return output_path
