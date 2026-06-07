"""
Prompt templates for structured scientific extraction.

Design principles:
- The system message forbids invention and requires verbatim evidence.
- The extraction prompt is explicit about the exact JSON schema.
- If a field is absent the model must write "not reported", never guess.
- Evidence sentences must be short, verbatim excerpts from the source text.
- A repair prompt is available for a single retry when the first response is invalid.
"""

from typing import Optional


# ── System message ────────────────────────────────────────────────────────────

SYSTEM_SCIENTIFIC_EXTRACTION = """\
You are a scientific literature extraction assistant specialised in analytical \
chemistry, geochemistry, and meteoritics.

You must follow these rules without exception:
1. Extract ONLY information that is explicitly present in the provided text.
2. Do NOT invent, infer, generalise, or guess any fact not stated in the text.
3. When a field's information is absent, write exactly the string: not reported
4. Copy quantitative values (numbers, units, uncertainties) verbatim from the text.
5. Separate what the authors MEASURED (result) from what they CONCLUDED (interpretation).
6. Evidence sentences must be short verbatim excerpts copied directly from the source text.
7. Return ONLY a valid JSON object — no markdown fences, no preamble, no explanation.\
"""


# ── A. Structured extraction ──────────────────────────────────────────────────

def extraction_prompt(chunk_text: str, source_info: str) -> str:
    """
    Build the extraction prompt for one Results / Discussion chunk.

    Parameters
    ----------
    chunk_text  : the raw section text (already truncated to max_chunk_chars)
    source_info : human-readable label, e.g. "paper.pdf | Results | chunk 2"
    """
    return f"""\
Extract structured scientific information from the text excerpt below.

Source: {source_info}

Text:
\"\"\"
{chunk_text}
\"\"\"

Return a JSON object with EXACTLY these fourteen keys (no extras, no omissions):

{{
  "what_was_measured": "What was measured or analysed. Write 'not reported' if absent.",
  "sample_or_material": "Sample name, meteorite name, or material type. Write 'not reported' if absent.",
  "analytical_method": "Analytical technique(s) used, e.g. GC-MS, GC-C-IRMS. Write 'not reported' if absent.",
  "main_result": "The main quantitative or qualitative finding. Write 'not reported' if absent.",
  "authors_interpretation": "What the authors state the result means. Use their exact framing. Write 'not reported' if absent.",
  "limitations_or_uncertainties": "Uncertainties, caveats, or limitations explicitly mentioned. Write 'not reported' if none are mentioned.",
  "useful_for_my_manuscript": "How this finding could inform a manuscript on related topics. Write 'not reported' if unclear.",
  "risk_of_overinterpretation": "Rate: low | medium | high — then briefly explain the rating in one sentence.",
  "important_terms": ["key", "scientific", "terms", "from", "the", "text"],
  "compounds": ["chemical compound names explicitly mentioned in the text"],
  "meteorites_or_samples": ["meteorite names or sample IDs explicitly mentioned"],
  "isotope_systems": ["isotope systems mentioned, e.g. delta13C, deltaD, delta15N, VPDB"],
  "quantitative_values": ["numbers with units copied verbatim, e.g. '12.3 +/- 0.5 ppb', '-28 per mil VPDB'"],
  "evidence_sentences": ["short verbatim excerpts (1-2 sentences) from the text that directly support the main result"]
}}

Return ONLY the JSON object. No markdown code fences. No explanation before or after.\
"""


# ── B. JSON repair (one retry on invalid output) ──────────────────────────────

def repair_json_prompt(broken: str) -> str:
    """
    Ask the model to fix a response that failed JSON validation.
    Used for a single retry before marking the extraction as failed.
    """
    return f"""\
The text below was supposed to be a valid JSON object but it contains errors.
Fix ONLY the formatting errors and return the corrected valid JSON object.
Do not change any field values. Do not add any explanation.

Broken text:
\"\"\"
{broken}
\"\"\"

Return ONLY the corrected JSON object:\
"""
