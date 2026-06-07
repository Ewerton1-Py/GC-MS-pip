"""Domain-specific regex extraction for meteorite and organic geochemistry."""

import re
from dataclasses import dataclass, field
from typing import Dict, List

from app.utils.logger import get_logger

logger = get_logger(__name__)


# ── Meteorite names (common in organic-geochemistry literature) ───────────────

_METEORITE_NAMES: List[str] = [
    "Murchison", "Murray", "Cold Bokkeveld", "Orgueil", "Ivuna",
    "Tagish Lake", "Allende", "Sutter's Mill", "Acfer 094",
    "Jbilet Winselwan", "Paris", "Pecora Escarpment",
    "Elephant Moraine", "Meteorite Hills",
]

# Short codes that can appear alone (avoid false positives with full-word boundary)
_METEORITE_CODES: List[str] = [
    "NWA", "EET", "MET", "ALH", "PCA", "QUE", "GRA", "GRO", "LAP",
    "MAC", "MIL", "RBT", "WIS",
]

_METEORITE_CLASS_PATS: List[str] = [
    r"\bCI\d?\b", r"\bCM\d?\b", r"\bCO\d?\b", r"\bCV\d?\b", r"\bCK\d?\b",
    r"\bCR\d?\b", r"\bCH\d?\b", r"\bCB\d?\b",
    r"\bEH\d?\b", r"\bEL\d?\b",
    r"\bLL\d?\b", r"\bL\d\b", r"\bH\d\b",
    r"\bHED\b", r"\bSNC\b", r"\bURE\b",
    r"\bachondrite\b", r"\bchondrite\b", r"\bpallasite\b",
    r"\biron meteorite\b",
]

# ── Organic compound groups ───────────────────────────────────────────────────

_COMPOUND_GROUPS: Dict[str, List[str]] = {
    "aldehydes": [
        r"\b\w*aldehyde\b", r"\bformaldehyde\b", r"\bacetaldehyde\b",
        r"\bpropanal\b", r"\bbutanal\b", r"\bcarbonyl compound\b",
    ],
    "ketones": [
        r"\b\w*ketone\b", r"\bacetone\b", r"\bMEK\b",
        r"\bmethyl vinyl ketone\b", r"\bMVK\b",
    ],
    "amines": [
        r"\b\w*amine\b", r"\bmethylamine\b", r"\bethylamine\b",
        r"\bdimethylamine\b", r"\btrimethylamine\b",
    ],
    "amino_acids": [
        r"\bamino acid\b", r"\bglycine\b", r"\balanine\b", r"\bvaline\b",
        r"\bleucine\b", r"\bisoleucine\b", r"\bproline\b",
        r"\bphenylalanine\b", r"\bserine\b", r"\bthreonine\b",
        r"\baspartate?\b", r"\bglutamate?\b",
        r"\bα-aminoisobutyric acid\b", r"\bAIB\b", r"\bsarcosine\b",
        r"\bβ-alanine\b", r"\bγ-aminobutyric acid\b", r"\bGABA\b",
    ],
    "carboxylic_acids": [
        r"\bcarboxylic acid\b", r"\bformic acid\b", r"\bacetic acid\b",
        r"\bpropionic acid\b", r"\bbutyric acid\b", r"\bpentanoic acid\b",
        r"\bbenzoic acid\b", r"\bfatty acid\b", r"\bdicarboxylic acid\b",
        r"\boxalic acid\b", r"\bmalonic acid\b", r"\bsuccinic acid\b",
        r"\bglutaric acid\b",
    ],
    "hydrocarbons": [
        r"\bhydrocarbon\b", r"\balkane\b", r"\balkene\b", r"\balkyne\b",
        r"\bn-alkane\b", r"\bisoprenoid\b", r"\bpristane\b", r"\bphytane\b",
    ],
    "PAHs": [
        r"\bPAH\b", r"\bpolycyclic aromatic\b", r"\bnaphthalene\b",
        r"\bphenanthrene\b", r"\banthracene\b", r"\bpyrene\b",
        r"\bfluoranthene\b", r"\bchrysene\b", r"\bperylene\b",
        r"\bcoronene\b",
    ],
    "ammonia": [r"\bammonia\b", r"\bNH3\b", r"\bammonium\b", r"\bNH4\+?\b"],
    "alcohols": [
        r"\bmethod alcohol\b", r"\bethanol\b", r"\bpropanol\b",
        r"\bbutanol\b", r"\b\w+ol\b",
    ],
    "VOCs": [
        r"\bVOC\b", r"\bvolatile organic\b", r"\bbenzene\b",
        r"\btoluene\b", r"\bxylene\b", r"\bethylbenzene\b",
    ],
}

# ── Analytical methods ────────────────────────────────────────────────────────

_METHODS: Dict[str, List[str]] = {
    "GC-MS": [r"\bGC[/-]MS\b", r"\bgas chromatograph\w*[/-]mass spectrometr\w*\b"],
    "GC-C-IRMS": [r"\bGC[/-]C[/-]IRMS\b", r"\bGC.combustion.IRMS\b"],
    "GC-IRMS": [r"\bGC[/-]IRMS\b"],
    "LC-MS": [r"\bLC[/-]MS\b", r"\bliquid chromatograph\w*[/-]mass\b"],
    "LC-IRMS": [r"\bLC[/-]IRMS\b"],
    "SPME": [r"\bSPME\b", r"\bsolid.phase microextraction\b"],
    "PFBHA": [r"\bPFBHA\b", r"\bpentafluorobenzylhydroxylamine\b"],
    "PFBCF": [r"\bPFBCF\b", r"\bpentafluorobenzyl chloroformate\b"],
    "pyrolysis": [r"\bpyrolysis\b", r"\bPy-GC\b"],
    "thermal_desorption": [r"\bthermal desorption\b", r"\bTD-GC\b"],
    "solvent_extraction": [
        r"\bsolvent extraction\b", r"\bSoxhlet\b",
        r"\bsonication\b", r"\bultrasonication\b",
    ],
}

# ── Isotope systems ───────────────────────────────────────────────────────────

_ISOTOPES: Dict[str, List[str]] = {
    "δ13C": [r"\bδ13C\b", r"\bdelta.?13C\b", r"\bδ¹³C\b"],
    "δD": [r"\bδD\b", r"\bdelta.?D\b", r"\bδ²H\b", r"\b2H/1H\b"],
    "δ15N": [r"\bδ15N\b", r"\bdelta.?15N\b", r"\bδ¹⁵N\b"],
    "VPDB": [r"\bVPDB\b"],
    "VSMOW": [r"\bVSMOW\b"],
    "vs. AIR": [r"\bvs\.?\s*air\b", r"\brelative to air\b", r"\bair N2\b"],
}

_QUANT = re.compile(
    r"[-+]?\d+\.?\d*\s*(?:±|\+/-|±)?\s*\d*\.?\d*\s*"
    r"(?:ppb|ppm|ppt|nmol|μmol|mmol|mol/g|ng/g|μg/g|ng|μg|mg|g|"
    r"wt\.?%|‰|per mil|per mille|%)",
    re.IGNORECASE,
)


@dataclass
class DomainExtractionResult:
    meteorites: List[str] = field(default_factory=list)
    meteorite_classes: List[str] = field(default_factory=list)
    compounds_by_group: Dict[str, List[str]] = field(default_factory=dict)
    analytical_methods: List[str] = field(default_factory=list)
    isotope_systems: List[str] = field(default_factory=list)
    quantitative_values: List[str] = field(default_factory=list)


def extract_domain_specific(text: str) -> DomainExtractionResult:
    """Run all domain regex extractors over text and return structured results."""
    return DomainExtractionResult(
        meteorites=_find_meteorite_names(text),
        meteorite_classes=_find_classes(text),
        compounds_by_group=_find_compounds(text),
        analytical_methods=_find_methods(text),
        isotope_systems=_find_isotopes(text),
        quantitative_values=_find_quant(text),
    )


def _find_meteorite_names(text: str) -> List[str]:
    found = []
    for name in _METEORITE_NAMES:
        if re.search(r"\b" + re.escape(name) + r"\b", text, re.IGNORECASE):
            found.append(name)
    for code in _METEORITE_CODES:
        if re.search(r"\b" + re.escape(code) + r"\s+\d+", text, re.IGNORECASE):
            found.append(code)
    return found


def _find_classes(text: str) -> List[str]:
    found: set = set()
    for pat in _METEORITE_CLASS_PATS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            found.add(m.group(0).upper())
    return sorted(found)


def _find_compounds(text: str) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    for group, pats in _COMPOUND_GROUPS.items():
        hits: set = set()
        for pat in pats:
            for m in re.finditer(pat, text, re.IGNORECASE):
                hits.add(m.group(0))
        if hits:
            result[group] = sorted(hits)
    return result


def _find_methods(text: str) -> List[str]:
    found = []
    for method, pats in _METHODS.items():
        for pat in pats:
            if re.search(pat, text, re.IGNORECASE):
                found.append(method)
                break
    return found


def _find_isotopes(text: str) -> List[str]:
    found = []
    for system, pats in _ISOTOPES.items():
        for pat in pats:
            if re.search(pat, text, re.IGNORECASE):
                found.append(system)
                break
    return found


def _find_quant(text: str) -> List[str]:
    return list(dict.fromkeys(_QUANT.findall(text)))[:25]
