"""Deterministic stylometry and anti-AI-normalization linter for technical prose.

Measures observable writing invariants (sentence-length burstiness, em-dash overuse,
lexical AI clichés, copula avoidance, participial `-ing` tail clauses, negative-parallelism
symmetry, and US/UK spelling drift) grounded in empirical findings on LLM stylistic
normalization (Baumler et al., ACL 2026; van Nuenen, 2026; Wang et al., EMNLP 2025).
"""
from __future__ import annotations

import re
import statistics
from typing import Any

AI_LEXICON_RE = re.compile(
    r"\b(?:delv(?:e|es|ed|ing)|tapestry|pivotal|vibrant|meticulous(?:ly)?|"
    r"testament|underscor(?:e|es|ed|ing)|intricate|intricacies|interplay|"
    r"garner(?:s|ed|ing)?|bolster(?:s|ed|ing)?|foster(?:s|ed|ing)?|"
    r"showcas(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing)|leverag(?:e|es|ed|ing)|"
    r"facilitat(?:e|es|ed|ing)|encompass(?:es|ed|ing)?|harness(?:es|ed|ing)?|"
    r"holistic|paradigm|transformative|unprecedented|myriad|plethora|"
    r"seamless(?:ly)?|navigat(?:e|es|ed|ing)|embark(?:s|ed|ing)?|multifaceted|"
    r"empower(?:s|ed|ing)?|unlock(?:s|ed|ing)?)\b",
    re.I,
)
ING_TAIL_RE = re.compile(
    r",\s+(?:highlighting|reflecting|symbolizing|emphasizing|underscoring|"
    r"showcasing|fostering|cultivating|encompassing|signaling|demonstrating|"
    r"illustrating|representing|reinforcing|leveraging|aligning|embodying|"
    r"exemplifying|epitomizing)\b",
    re.I,
)
COPULA_AVOID_RE = re.compile(
    r"\b(?:serves as|stands as|functions as|acts as|operates as|marks a turning point|boasts a)\b",
    re.I,
)
NEG_PARALLEL_RE = re.compile(
    r"\b(?:it'?s not (?:just|merely)|it is not (?:just|merely)|not merely [^.\n]{2,50},?\s+but|not only [^.\n]{2,45}\s+but\s+also)\b",
    re.I,
)
CHATBOT_RE = re.compile(
    r"\b(?:as an? (?:ai|llm|language model)|certainly,?\s+here is|i hope this helps|feel free to ask)\b",
    re.I,
)
PLACEHOLDER_RE = re.compile(r"\[\s*(?:INSERT|TODO|TBD|FILL IN|PLACEHOLDER)\b[^\]]*\]", re.I)

US_TO_UK = {
    "analyze": "analyse",
    "analyzing": "analysing",
    "analyzed": "analysed",
    "behavior": "behaviour",
    "behavioral": "behavioural",
    "center": "centre",
    "color": "colour",
    "defense": "defence",
    "emphasize": "emphasise",
    "favor": "favour",
    "labeled": "labelled",
    "modeling": "modelling",
    "normalize": "normalise",
    "normalization": "normalisation",
    "optimize": "optimise",
    "organization": "organisation",
    "prioritize": "prioritise",
    "realize": "realise",
    "recognize": "recognise",
    "rigor": "rigour",
    "standardize": "standardise",
    "summarize": "summarise",
    "utilize": "utilise",
    "visualize": "visualise",
}
UK_TO_US = {v: k for k, v in US_TO_UK.items()}


def _strip_non_prose(text: str) -> str:
    cleaned = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"`[^`\n]+`", " ", cleaned)
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r'["“][^"\n”]{1,400}["”]', " ", cleaned)
    cleaned = re.sub(r"^#.*$", "", cleaned, flags=re.M)
    return cleaned


def _split_sentences(prose: str) -> list[str]:
    flat = re.sub(r"\s+", " ", prose).strip()
    if not flat:
        return []
    for abbr in ("e.g.", "i.e.", "et al.", "Fig.", "Table.", "Sec.", "No.", "vs.", "Dr.", "Prof."):
        flat = flat.replace(abbr, abbr[:-1] + "\u2024")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", flat)
    return [p.replace("\u2024", ".").strip() for p in parts if len(p.split()) >= 2]


def audit_stylometry(
    text: str,
    *,
    variant: str = "us",
    max_em_dash_per_1k: float = 1.5,
    min_burstiness_sd: float = 4.5,
) -> dict[str, Any]:
    """Audit English technical prose for AI-slop tells, rhythm collapse, and US/UK drift."""
    prose = _strip_non_prose(text)
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", prose)
    word_count = len(words)
    sentences = _split_sentences(prose)
    sent_lengths = [len(s.split()) for s in sentences]

    em_dash_count = prose.count("\u2014")
    em_dash_per_1k = (em_dash_count / max(1, word_count)) * 1000.0

    burstiness_sd = statistics.stdev(sent_lengths) if len(sent_lengths) >= 2 else 0.0
    mean_sent_len = statistics.mean(sent_lengths) if sent_lengths else 0.0

    lexicon_hits = sorted({m.group(0).lower() for m in AI_LEXICON_RE.finditer(prose)})
    ing_tail_hits = [m.group(0).strip() for m in ING_TAIL_RE.finditer(prose)]
    copula_hits = [m.group(0).strip() for m in COPULA_AVOID_RE.finditer(prose)]
    neg_parallel_hits = [m.group(0).strip() for m in NEG_PARALLEL_RE.finditer(prose)]
    chatbot_hits = [m.group(0).strip() for m in CHATBOT_RE.finditer(prose)]
    placeholder_hits = [m.group(0).strip() for m in PLACEHOLDER_RE.finditer(prose)]

    drift_map = UK_TO_US if variant.lower() == "us" else US_TO_UK
    spelling_drift = sorted({w.lower() for w in words if w.lower() in drift_map})

    critical: list[str] = []
    warnings: list[str] = []
    if chatbot_hits:
        critical.append(f"Chatbot artifact phrases detected: {chatbot_hits}")
    if placeholder_hits:
        critical.append(f"Unresolved placeholders detected: {placeholder_hits}")
    if lexicon_hits:
        warnings.append(f"LLM cliché lexicon detected ({len(lexicon_hits)}): {lexicon_hits[:8]}")
    if ing_tail_hits:
        warnings.append(f"Participial -ing tail clauses ({len(ing_tail_hits)}): {ing_tail_hits[:5]}")
    if copula_hits:
        warnings.append(f"Copula avoidance phrases ({len(copula_hits)}): {copula_hits[:5]}")
    if neg_parallel_hits:
        warnings.append(f"Negative parallelism templates ({len(neg_parallel_hits)}): {neg_parallel_hits[:5]}")
    if spelling_drift:
        warnings.append(f"US/UK variant drift ({variant.upper()} expected): {spelling_drift}")
    if word_count >= 120 and em_dash_per_1k > max_em_dash_per_1k:
        warnings.append(f"High em-dash density: {em_dash_per_1k:.2f} per 1,000 words (> {max_em_dash_per_1k})")
    if len(sent_lengths) >= 6 and burstiness_sd < min_burstiness_sd:
        warnings.append(f"Low sentence-length burstiness SD={burstiness_sd:.2f} (< {min_burstiness_sd})")

    return {
        "ok": len(critical) == 0,
        "clean": len(critical) == 0 and len(warnings) == 0,
        "word_count": word_count,
        "sentence_count": len(sent_lengths),
        "mean_sentence_length": round(mean_sent_len, 2),
        "sentence_length_sd": round(burstiness_sd, 2),
        "em_dash_count": em_dash_count,
        "em_dash_per_1k": round(em_dash_per_1k, 2),
        "critical": critical,
        "warnings": warnings,
        "lexicon_hits": lexicon_hits,
        "spelling_drift": spelling_drift,
    }
