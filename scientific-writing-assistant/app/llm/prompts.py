"""
prompts.py — stub, not used in MVP.

# TODO: Implement prompt templates when LLM extraction is added.
#   Required prompts (see full design in git history / README):
#
#   A. scientific_chunk_summary_prompt(chunk_text, source_info)
#      → structured JSON extraction (Results/Discussion chunks)
#      → must forbid invention of facts; use "not reported" for absent info
#      → must separate result from interpretation
#      → must flag overinterpretation risk
#
#   B. method_extraction_prompt(chunk_text)
#      → analytical methods, sample preparation, instruments
#
#   C. comparison_prompt(records, topic)
#      → common findings, conflicts, methodological differences
#
#   D. manuscript_draft_prompt(records, section_type, topic)
#      → conservative paragraph with citation placeholders
#      → must use hedged language: "suggests", "is consistent with",
#        "may indicate", "within the limits of the available data"
#
#   E. repair_json_prompt(broken_json)
#      → fix malformed JSON output from a failed extraction
#
#   SYSTEM_SCIENTIFIC_EXTRACTION constant — system message forbidding invention
"""
