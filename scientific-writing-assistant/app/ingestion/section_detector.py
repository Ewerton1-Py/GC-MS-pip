"""Rule-based section detector for scientific papers."""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Canonical section names ───────────────────────────────────────────────────

KNOWN_SECTIONS: List[str] = [
    "Abstract",
    "Introduction",
    "Background",
    "Materials and Methods",
    "Materials & Methods",
    "Experimental Section",
    "Experimental",
    "Methods",
    "Results and Discussion",
    "Results & Discussion",
    "Results",
    "Discussion",
    "Conclusions",
    "Conclusion",
    "Acknowledgments",
    "Acknowledgements",
    "References",
    "Supplementary Information",
    "Supporting Information",
    "Supplementary",
]

_SECTION_NORM: dict = {
    s.lower(): s for s in KNOWN_SECTIONS
}
# Extra aliases
_SECTION_NORM.update({
    "material and methods": "Materials and Methods",
    "material & methods": "Materials and Methods",
    "materials & methods": "Materials and Methods",   # override list entry
    "materials and methods": "Materials and Methods",
    "experimental details": "Experimental",
    "supporting information": "Supplementary",
    "supplementary information": "Supplementary",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
})

# Ordered longest-first so multi-word names are tried before sub-strings
_SORTED_NAMES = sorted(KNOWN_SECTIONS, key=len, reverse=True)


# ── Compiled patterns ─────────────────────────────────────────────────────────

# Numbered heading: "1 Introduction", "3.1. Results", "4 Discussion"
_RE_KNOWN_NUMBERED = re.compile(
    r"^(?P<num>\d+(?:\.\d+)*\.?\s+)?(?P<name>"
    + "|".join(re.escape(s) for s in _SORTED_NAMES)
    + r")\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Uppercase-only heading (≥4 chars, no digits)
_RE_UPPERCASE = re.compile(
    r"^(?P<name>[A-Z][A-Z &/\-]{3,60})$",
    re.MULTILINE,
)

# Generic numbered heading: "3. Carbonyl Compounds"
_RE_GENERIC_NUMBERED = re.compile(
    r"^(?P<num>\d+(?:\.\d+)+\.?\s+)(?P<name>[A-Z][^\n]{2,70})$",
    re.MULTILINE,
)

# Subsection: requires at least "N.M" numbering
_RE_SUBSECTION = re.compile(
    r"^(?P<num>\d+\.\d+(?:\.\d+)*\.?\s+)(?P<name>[A-Za-z][^\n]{1,80})$",
    re.MULTILINE,
)


@dataclass
class DetectedSection:
    name: str
    start_char: int
    end_char: int
    text: str
    subsections: List["DetectedSection"] = field(default_factory=list)


def detect_sections(text: str) -> List[DetectedSection]:
    """
    Detect scientific paper sections using rule-based matching.
    Returns sections sorted by position.
    """
    candidates: List[Tuple[int, str]] = []  # (start, canonical_name)

    # Pass 1 – known section names (with optional leading number)
    for m in _RE_KNOWN_NUMBERED.finditer(text):
        name = _normalize(m.group("name"))
        candidates.append((m.start(), name))

    # Pass 2 – uppercase headings that match a known section
    for m in _RE_UPPERCASE.finditer(text):
        raw = m.group("name").strip()
        norm = _normalize(raw)
        if norm in {s.lower() for s in KNOWN_SECTIONS} or _matches_known(raw):
            if not _near_existing(candidates, m.start()):
                candidates.append((m.start(), _normalize(raw)))

    # Pass 3 – generic numbered headings (fallback)
    if len(candidates) < 2:
        for m in _RE_GENERIC_NUMBERED.finditer(text):
            name = m.group("name").strip()
            if not _near_existing(candidates, m.start()):
                candidates.append((m.start(), name))

    candidates.sort(key=lambda x: x[0])
    candidates = _deduplicate(candidates)

    if not candidates:
        logger.warning("No sections detected – returning document as single block.")
        return [DetectedSection("Full Text", 0, len(text), text)]

    sections: List[DetectedSection] = []
    for i, (start, name) in enumerate(candidates):
        # Content starts after the heading line
        newline = text.find("\n", start)
        content_start = newline + 1 if newline != -1 else start
        end = candidates[i + 1][0] if i + 1 < len(candidates) else len(text)
        body = text[content_start:end].strip()

        sec = DetectedSection(
            name=name,
            start_char=start,
            end_char=end,
            text=body,
        )
        sec.subsections = _detect_subsections(body, offset=content_start)
        sections.append(sec)

    logger.info(
        f"Detected {len(sections)} sections: {[s.name for s in sections]}"
    )
    return sections


def _detect_subsections(text: str, offset: int) -> List[DetectedSection]:
    matches = list(_RE_SUBSECTION.finditer(text))
    subsections: List[DetectedSection] = []
    for i, m in enumerate(matches):
        name = f"{m.group('num').strip()} {m.group('name').strip()}"
        s_start = m.start()
        newline = text.find("\n", s_start)
        content_start = newline + 1 if newline != -1 else s_start
        s_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[content_start:s_end].strip()
        subsections.append(DetectedSection(
            name=name,
            start_char=offset + s_start,
            end_char=offset + s_end,
            text=body,
        ))
    return subsections


def _normalize(name: str) -> str:
    key = name.strip().lower()
    return _SECTION_NORM.get(key, name.strip().title())


def _matches_known(name: str) -> bool:
    nl = name.strip().lower()
    return any(nl == k.lower() for k in KNOWN_SECTIONS)


def _near_existing(candidates: list, pos: int, threshold: int = 15) -> bool:
    return any(abs(pos - c[0]) < threshold for c in candidates)


def _deduplicate(candidates: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    if not candidates:
        return candidates
    result = [candidates[0]]
    for item in candidates[1:]:
        if item[0] - result[-1][0] > 10:
            result.append(item)
    return result
