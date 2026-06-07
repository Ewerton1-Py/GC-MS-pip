"""CSV export for the literature matrix."""

import csv
from pathlib import Path
from typing import Dict, List

from app.utils.logger import get_logger

logger = get_logger(__name__)

_FIELDNAMES = [
    "extraction_id",
    "paper",
    "section",
    "subsection",
    "chunk_index",
    "sample_or_material",
    "analytical_method",
    "compounds",
    "isotope_systems",
    "main_result",
    "authors_interpretation",
    "limitations_or_uncertainties",
    "risk_of_overinterpretation",
    "quantitative_values",
    "evidence_sentences",
    "model_name",
    "status",
]


def export_matrix_csv(rows: List[Dict], output_path: str) -> str:
    """
    Write the literature matrix to a CSV file.

    Each row dict should contain the flattened extraction fields plus
    paper/section/chunk metadata.
    Returns the output path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=_FIELDNAMES, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            for key in ("compounds", "isotope_systems", "quantitative_values",
                        "evidence_sentences", "important_terms",
                        "meteorites_or_samples"):
                val = flat.get(key, [])
                if isinstance(val, list):
                    flat[key] = "; ".join(str(v) for v in val)
            writer.writerow(flat)

    logger.info(f"Exported {len(rows)} rows → {output_path}")
    return output_path
