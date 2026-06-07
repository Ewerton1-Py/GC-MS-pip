"""
validators.py — stub, not used in MVP.

# TODO: Implement LLM output validation when Ollama integration is added.
#
#   Required functions:
#
#   validate_extraction_json(raw: str) -> Tuple[bool, Optional[dict], str]
#     - Strip markdown code fences
#     - Parse JSON (try raw, then extract embedded {...})
#     - Check all required keys are present
#     - Sanitise list fields (ensure they are lists, not None)
#     - Ensure critical string fields are not blank ("not reported" default)
#     - Return (True, parsed, "") on success
#     - Return (False, None, error_message) on failure
#
#   validate_comparison_json(raw: str) -> Tuple[bool, Optional[dict], str]
#     - Same flow for comparison prompt output
#
#   Required extraction keys:
#     what_was_measured, sample_or_material, analytical_method, main_result,
#     authors_interpretation, limitations_or_uncertainties,
#     useful_for_my_manuscript, risk_of_overinterpretation,
#     important_terms, compounds, meteorites_or_samples, isotope_systems,
#     quantitative_values, evidence_sentences
#
#   On invalid JSON: caller should retry once with repair_json_prompt,
#   then mark status='failed' and save raw_response to DB.
"""
