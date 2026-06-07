"""Tests for section_detector.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from app.ingestion.section_detector import detect_sections, _normalize


# ── Fixtures ──────────────────────────────────────────────────────────────────

SIMPLE_PAPER = """
Title of the paper

Abstract

This is the abstract text.

1 Introduction

Introduction text here.

2 Materials and Methods

Methods text.

3 Results

We detected carbonyl compounds with GC-MS.
The δ13C value was −28 ‰ VPDB.

3.1 Aldehydes

Aldehyde results.

3.2 Amino acids

Amino acid results.

4 Discussion

Discussion text.

5 Conclusion

Conclusion text.

References

Ref 1. Author et al.
"""

UPPERCASE_PAPER = """
ABSTRACT

Short abstract.

INTRODUCTION

Introduction text.

RESULTS AND DISCUSSION

Results and discussion combined.
"""

NUMBERED_COMPACT = """
1. Introduction

Intro.

2. Results

Results here.

3. Discussion

Discussion.
"""


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_detects_basic_sections():
    sections = detect_sections(SIMPLE_PAPER)
    names = [s.name for s in sections]
    assert any("Introduction" in n for n in names)
    assert any("Results" in n for n in names)
    assert any("Discussion" in n for n in names)


def test_detects_uppercase_sections():
    sections = detect_sections(UPPERCASE_PAPER)
    names = [s.name for s in sections]
    assert any("Introduction" in n for n in names)
    assert any("Results" in n for n in names)


def test_detects_subsections():
    sections = detect_sections(SIMPLE_PAPER)
    results_sec = next((s for s in sections if s.name == "Results"), None)
    assert results_sec is not None
    assert len(results_sec.subsections) >= 1


def test_section_text_not_empty():
    sections = detect_sections(SIMPLE_PAPER)
    for sec in sections:
        if sec.name not in ("References",):
            assert len(sec.text.strip()) > 0, f"Empty text for section: {sec.name}"


def test_fallback_returns_full_text():
    sections = detect_sections("Just some plain text with no headings.")
    assert len(sections) == 1
    assert sections[0].name == "Full Text"


def test_normalize():
    assert _normalize("results and discussion") == "Results and Discussion"
    assert _normalize("materials & methods") == "Materials and Methods"
    assert _normalize("conclusions") == "Conclusion"


def test_numbered_compact():
    sections = detect_sections(NUMBERED_COMPACT)
    names = [s.name for s in sections]
    assert any("Introduction" in n for n in names)
    assert any("Results" in n for n in names)
    assert any("Discussion" in n for n in names)
