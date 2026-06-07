"""Reusable prompt templates for scientific literature extraction."""

from typing import List, Optional


# ── System message ────────────────────────────────────────────────────────────

SYSTEM_SCIENTIFIC_EXTRACTION = (
    "You are a scientific literature extraction assistant specialised in "
    "analytical chemistry, geochemistry, and meteoritics.\n\n"
    "Strict rules:\n"
    "1. Extract ONLY what is explicitly stated in the provided text.\n"
    "2. Do NOT invent, guess, or infer facts absent from the text.\n"
    "3. If information is absent write exactly: \"not reported\".\n"
    "4. Preserve exact quantitative values with their units and uncertainties.\n"
    "5. Clearly separate authors' stated interpretations from raw results.\n"
    "6. Flag uncertainty and overinterpretation risk honestly.\n"
    "7. Return ONLY a valid JSON object. No markdown fences, no prose."
)


# ── A. Structured chunk extraction ───────────────────────────────────────────

def scientific_chunk_summary_prompt(chunk_text: str, source_info: str) -> str:
    """
    Build the extraction prompt for one Results/Discussion chunk.
    source_info: human-readable string identifying paper/section/chunk.
    """
    return f"""Extract structured scientific information from the excerpt below.

Source: {source_info}

Excerpt:
\"\"\"
{chunk_text}
\"\"\"

Return a JSON object with EXACTLY these keys (no extras, no omissions):

{{
  "what_was_measured": "What was measured or analysed. 'not reported' if absent.",
  "sample_or_material": "Sample name, meteorite, or material. 'not reported' if absent.",
  "analytical_method": "Technique(s) used (e.g. GC-MS, LC-IRMS). 'not reported' if absent.",
  "main_result": "Main quantitative or qualitative finding. 'not reported' if absent.",
  "authors_interpretation": "What the authors say the result means — use their framing.",
  "limitations_or_uncertainties": "Uncertainties, caveats, or limitations mentioned. 'not reported' if none.",
  "useful_for_my_manuscript": "How this finding could inform a related manuscript.",
  "risk_of_overinterpretation": "Rate low/medium/high and briefly explain.",
  "important_terms": ["key", "terms"],
  "compounds": ["chemical compound names mentioned"],
  "meteorites_or_samples": ["meteorite names or sample IDs"],
  "isotope_systems": ["e.g. delta13C, deltaD, delta15N"],
  "quantitative_values": ["e.g. '12.3 ± 0.5 ppb', '−28 ‰ VPDB'"],
  "evidence_sentences": ["Short verbatim excerpts from the text supporting the main result"]
}}

Return ONLY the JSON object."""


# ── B. Method extraction ──────────────────────────────────────────────────────

def method_extraction_prompt(chunk_text: str) -> str:
    """Prompt to extract analytical methods and sample preparation."""
    return f"""Extract analytical method and sample preparation details.

Text:
\"\"\"
{chunk_text}
\"\"\"

Return ONLY valid JSON:
{{
  "analytical_methods": ["list of methods, e.g. GC-MS, LC-IRMS"],
  "derivatization": ["reagents, e.g. PFBHA, PFBCF"],
  "sample_preparation": "Description of preparation steps. 'not reported' if absent.",
  "instruments": ["instrument names/models mentioned"],
  "columns_or_conditions": ["GC/LC column or temperature program details"],
  "detection_limits": ["LOD/LOQ values if mentioned"],
  "standards_used": ["reference standards or certified materials"],
  "notes": "Other relevant methodological details."
}}

Return ONLY the JSON object."""


# ── C. Comparison ─────────────────────────────────────────────────────────────

def comparison_prompt(
    records: List[dict],
    topic: Optional[str] = None,
) -> str:
    """Prompt to compare structured extractions from multiple papers."""
    records_text = "\n\n".join(
        f"Record {i + 1} [{r.get('paper_filename', 'unknown')} | "
        f"{r.get('section', '')} chunk {r.get('chunk_index', '')}]:\n"
        f"  Result: {r.get('main_result', 'not reported')}\n"
        f"  Method: {r.get('analytical_method', 'not reported')}\n"
        f"  Interpretation: {r.get('authors_interpretation', 'not reported')}\n"
        f"  Compounds: {', '.join(r.get('compounds', []))}\n"
        f"  Isotopes: {', '.join(r.get('isotope_systems', []))}"
        for i, r in enumerate(records)
    )
    topic_line = f"\nManuscript focus: {topic}" if topic else ""

    return f"""Compare the following extracted scientific records from multiple papers.{topic_line}

{records_text}

Return ONLY valid JSON:
{{
  "common_findings": ["findings reported consistently across papers"],
  "conflicting_findings": ["contradictions between papers, with explanation"],
  "methodological_differences": ["key differences in analytical approach"],
  "analyte_differences": ["differences in compounds or analytes studied"],
  "isotope_differences": ["differences in isotope systems or reported values"],
  "confidence_level": "low | medium | high",
  "confidence_notes": "Explain the confidence rating.",
  "gaps_in_literature": ["important questions not addressed by these papers"],
  "relevance_to_manuscript": "How these papers together inform a manuscript on this topic."
}}

Return ONLY the JSON object."""


# ── D. Manuscript draft ───────────────────────────────────────────────────────

def manuscript_draft_prompt(
    records: List[dict],
    section_type: str = "Results and Discussion",
    topic: Optional[str] = None,
) -> str:
    """Prompt to generate a conservative draft paragraph from evidence records."""
    records_text = "\n\n".join(
        f"[Paper: {r.get('paper_filename', 'unknown')}, "
        f"{r.get('section', '')}, chunk_{r.get('chunk_index', '')}]\n"
        f"Result: {r.get('main_result', 'not reported')}\n"
        f"Method: {r.get('analytical_method', 'not reported')}\n"
        f"Authors' interpretation: {r.get('authors_interpretation', 'not reported')}\n"
        f"Evidence: {' | '.join(r.get('evidence_sentences', []))}"
        for r in records
    )
    topic_line = f"Topic: {topic}\n" if topic else ""

    return f"""{topic_line}Write a conservative, evidence-based paragraph for the {section_type} \
section of a scientific manuscript using ONLY the records below.

Rules:
- Use ONLY information present in the provided records.
- Do NOT invent data, values, or interpretations.
- Use hedged language: "suggests", "is consistent with", "may indicate",
  "within the limits of the available data", "the authors interpreted this as".
- Avoid strong causal claims unless directly supported by the source text.
- Cite each claim with a placeholder: [Paper: filename, section, chunk_N]
- Clearly distinguish what was empirically reported from what is interpreted.
- Do not fabricate references.

Records:
{records_text}

Write the paragraph:"""


# ── E. JSON repair ────────────────────────────────────────────────────────────

def repair_json_prompt(broken: str) -> str:
    """Prompt to fix malformed JSON from a prior LLM response."""
    return f"""The text below was supposed to be valid JSON but contains errors.
Fix it and return ONLY the corrected valid JSON object.

Broken text:
\"\"\"
{broken}
\"\"\"

Return ONLY the corrected JSON:"""
