"""Text cleaning for raw PDF-extracted content."""

import re


def clean_text(text: str) -> str:
    """
    Clean raw PDF text: fix ligatures, hyphenated line-breaks,
    control characters, and excessive whitespace.
    """
    # Common PDF ligature artifacts
    text = (text
            .replace("ﬁ", "fi")
            .replace("ﬂ", "fl")
            .replace("ﬀ", "ff")
            .replace("ﬃ", "ffi")
            .replace("ﬄ", "ffl"))

    # Hyphenated line-breaks: "mete-\norite" → "meteorite"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Remove stray control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # Collapse runs of spaces/tabs within a line
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Collapse more than two consecutive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace sequences to a single space."""
    return re.sub(r"\s+", " ", text).strip()
