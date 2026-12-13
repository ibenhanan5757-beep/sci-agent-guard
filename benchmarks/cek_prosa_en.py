#!/usr/bin/env python3
"""Deep structural, rhetorical, and typographic AI-tell gate for English scientific papers.

Grounded in empirical academic-slop research (Sepia/SLOPSHAPE-2026, Kobak 2025,
academic-humanizer, and Wave-3 blind audit diagnostics) to catch both raw LLM smoothness
and second-order humanizer artifacts (mechanical `plus`, slide-card micro-paragraphs,
backticked acronyms/figures, orphan ordinals, and mannered slogans).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

UNIT_TOKENS = {
    "s", "ms", "min", "hr", "h", "d", "b", "kb", "mb", "gb", "tb",
    "m", "k", "pt", "pct", "px", "dpi", "x", "vs", "to", "or", "and",
    "text", "texts", "words", "word", "prompts", "runs", "files", "dirs",
    "usable", "ram", "total", "per", "of", "out",
}

NONCODE_BACKTICK_TOKENS = {
    "bm25", "tcb", "ssim", "ocr", "wcag", "rlvr", "spb", "mcp", "vlm",
    "ab/ba", "ab", "ba", "i20", "i01", "v3", "v4", "v5", "v8", "v9",
    "fm1", "fm2", "fm3", "fm4", "fm5", "fm6",
    "spekta", "formato", "tey", "teknopak", "gebyar", "necsc", "pharfest",
    "navigation", "gempita nusantara", "batik tycoon", "hughes 2026",
    "citecheck", "evilgenie", "skillret", "toolret", "goskills", "seig",
    "claude", "gemini", "gemini flash", "google antigravity", "codex cli",
    "sni 0239:2019", "onnx",
}

CORE_TELEMETRY_LITERALS = [
    "99", "52", "13/13", "0/13", "38/49", "44/44", "60/60", "40/40", "20/20",
    "12.472", "10.23", "3.141", "397.658", "24606.6", "37.08",
    "0.724", "0.237", "0.225", "0.15", "249.31", "0.929", "26.675", "12.45",
    "8.19", "7.08", "97.50", "8.33", "33/33", "30/30", "213", "308",
    "771dc92", "02613ac",
]


def extract_body_paragraphs(md_text: str) -> list[str]:
    """Extract running prose paragraphs before ## References, skipping structural blocks."""
    body = md_text.split("## References")[0]
    paras: list[str] = []
    in_fence = False
    for blk in re.split(r"\n\s*\n", body):
        raw = blk.strip()
        if not raw:
            continue
        if raw.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if (
            raw.startswith("#")
            or raw.startswith("|")
            or raw.startswith("!")
            or raw.startswith("- ")
            or re.match(r"^\d+\.\s", raw)
            or re.match(r"^\*(?:Figure|Table)\s+[A-Z]?\d+", raw)
        ):
            continue
        cleaned = re.sub(r"<!--.*?-->", "", raw).strip()
        if cleaned:
            paras.append(cleaned)
    return paras


def extract_section_paragraphs(md_text: str) -> list[tuple[str, list[str]]]:
    """Group body paragraphs under their immediate ## heading for section-level checks."""
    body = md_text.split("## References")[0]
    sections: list[tuple[str, list[str]]] = []
    cur_sec = "Preamble"
    cur_paras: list[str] = []
    in_fence = False
    for blk in re.split(r"\n\s*\n", body):
        raw = blk.strip()
        if not raw:
            continue
        if raw.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if raw.startswith("#"):
            if cur_paras:
                sections.append((cur_sec, cur_paras))
                cur_paras = []
            cur_sec = raw.lstrip("#").strip()
            continue
        if (
            raw.startswith("|")
            or raw.startswith("!")
            or raw.startswith("- ")
            or re.match(r"^\d+\.\s", raw)
            or re.match(r"^\*(?:Figure|Table)\s+[A-Z]?\d+", raw)
        ):
            continue
        cleaned = re.sub(r"<!--.*?-->", "", raw).strip()
        if cleaned:
            cur_paras.append(cleaned)
    if cur_paras:
        sections.append((cur_sec, cur_paras))
    return sections


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into clean sentences without breaking initials or abbreviations."""
    protected = paragraph
    for abbr in ("et al.", "e.g.", "i.e.", "vs.", "Fig.", "No.", "Dr.", "Prof."):
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`\"(\[])", protected)
    out: list[str] = []
    for part in parts:
        restored = part.replace("<DOT>", ".").strip()
        if len(restored.split()) >= 2:
            out.append(restored)
    return out


def is_backticked_plain_metric(span: str) -> bool:
    """Return True if a backticked span is a numeric literal/ratio/unit rather than a code symbol."""
    s = span.strip()
    if not re.search(r"\d", s):
        return False
    if "_" in s or "(" in s or ")" in s or s.startswith("--"):
        return False
    if re.search(r"\.(?:py|md|json|typ|bib|svg|png|cff|pdf|d2)\b", s):
        return False
    if re.fullmatch(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+", s) and re.search(r"[a-z]{2,}", s):
        return False
    remainder = re.sub(r"[\d.,/%~<>+=\-–—:→]+", " ", s).replace("->", " ")
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]+", remainder)]
    if not tokens or all(tok in UNIT_TOKENS for tok in tokens):
        return True
    return False


def is_backticked_noncode_entity(span: str) -> bool:
    """Flag acronyms, Figure/Table names, and model/run codenames wrongly placed in code spans."""
    s = span.strip()
    low = s.lower()
    if low in NONCODE_BACKTICK_TOKENS:
        return True
    if re.fullmatch(r"(?:figure|table)\s+\d+[a-z]?", low):
        return True
    if re.fullmatch(r"r\s*=\s*[\d.]+|p\s*<\s*[\d.]+|n\s*=\s*\d+", low):
        return True
    return False


def audit_pdf_parity(pdf_path: Path, bib_path: Path | None = None) -> dict[str, Any]:
    """Verify core telemetry numbers and 31 bibliography years appear in compiled PDF text."""
    try:
        import pymupdf
    except ImportError as exc:
        return {"ok": False, "error": f"pymupdf unavailable: {exc}"}

    if not pdf_path.is_file():
        return {"ok": False, "error": f"PDF not found: {pdf_path}"}

    doc = pymupdf.open(str(pdf_path))
    full_text = "\n".join(page.get_text("text") for page in doc)
    compact = re.sub(r"\s+", " ", full_text)

    missing_literals = [lit for lit in CORE_TELEMETRY_LITERALS if lit not in compact]
    missing_bib_years: list[str] = []
    bib_checked = 0
    if bib_path and bib_path.is_file():
        bib_raw = bib_path.read_text(encoding="utf-8", errors="replace")
        entries = re.findall(r"@\w+\{([^,]+),([\s\S]*?)\n\}", bib_raw)
        bib_checked = len(entries)
        for key, body in entries:
            m_year = re.search(r"year\s*=\s*\{?(\d{4})\}?", body)
            if m_year and m_year.group(1) not in compact:
                missing_bib_years.append(f"{key} ({m_year.group(1)})")

    return {
        "ok": (not missing_literals and not missing_bib_years),
        "pages": len(doc),
        "missing_telemetry_literals": missing_literals,
        "bib_entries_checked": bib_checked,
        "missing_bib_years": missing_bib_years,
    }


def analyze_prose(md_path: Path, pdf_path: Path | None = None) -> dict[str, Any]:
    """Run structural, academic, burstiness, and second-order humanizer gates."""
    raw = md_path.read_text(encoding="utf-8", errors="replace")
    paras = extract_body_paragraphs(raw)
    sec_paras = extract_section_paragraphs(raw)
    para_lengths = [len(p.split()) for p in paras]

    sentences: list[str] = []
    sents_per_para: list[int] = []
    outline_first_sentences: list[str] = []
    for p in paras:
        ps = split_sentences(p)
        sents_per_para.append(len(ps))
        if ps:
            outline_first_sentences.append(ps[0])
            sentences.extend(ps)

    sent_lengths = [len(s.split()) for s in sentences]
    prose_all = "\n".join(paras)
    pre_ref_all = raw.split("## References")[0]

    sent_mean = statistics.mean(sent_lengths) if sent_lengths else 0.0
    sent_sd = statistics.stdev(sent_lengths) if len(sent_lengths) > 1 else 0.0
    sent_cv = (sent_sd / sent_mean) if sent_mean else 0.0

    para_mean = statistics.mean(para_lengths) if para_lengths else 0.0
    para_sd = statistics.stdev(para_lengths) if len(para_lengths) > 1 else 0.0
    para_cv = (para_sd / para_mean) if para_mean else 0.0

    mean_sents_per_para = statistics.mean(sents_per_para) if sents_per_para else 0.0
    substantive_paras_5plus = sum(1 for c in sents_per_para if c >= 5)

    short_ratio = (sum(1 for n in sent_lengths if n <= 12) / len(sent_lengths)) if sent_lengths else 0.0
    long_ratio = (sum(1 for n in sent_lengths if n >= 35) / len(sent_lengths)) if sent_lengths else 0.0

    uniform_runs = 0
    for i in range(max(0, len(sent_lengths) - 2)):
        if abs(sent_lengths[i] - sent_lengths[i + 1]) <= 5 and abs(sent_lengths[i + 1] - sent_lengths[i + 2]) <= 5:
            uniform_runs += 1

    overclaim_hits = re.findall(
        r"\b(?:proves?|proved|proving|confirms?|confirmed|demonstrates?|demonstrated|establishes?|established|guarantees?|guaranteed)\b",
        prose_all,
        flags=re.IGNORECASE,
    )
    robotic_fig_hits = re.findall(
        r"(?:^|\.\s+|\n)(?:Figure|Table)\s+\d+[^.\n]*?\b(?:demonstrates?|proves?|establishes?|confirms?)\b",
        prose_all,
    )
    tricolon_hits = re.findall(r",\s+[^,;.]{3,40},\s+and\s+[^,;.]{3,40}", prose_all)
    ing_tail_hits = re.findall(
        r",\s+(?:leaving|yielding|distinguishing|capping|proving|achieving|enabling|ensuring|creating|making|showing|"
        r"demonstrating|highlighting|underscoring|confirming|suggesting|indicating|reflecting|allowing|resulting|"
        r"leading|preventing|reducing|increasing|preserving|maintaining|improving|offering|providing)\b",
        prose_all,
    )
    banned_zero_conn = re.findall(
        r"\b(?:taken together|complementing|in conclusion|it is worth noting|furthermore|moreover|additionally)\b",
        prose_all,
        flags=re.IGNORECASE,
    )
    ly_cluster_hits = re.findall(
        r"\b(?:cleanly|uniformly|strictly|explicitly|deterministically|systematically|seamlessly|effortlessly|robustly)\b",
        prose_all,
        flags=re.IGNORECASE,
    )
    cleanly_count = sum(1 for h in ly_cluster_hits if h.lower() == "cleanly")

    backtick_spans = re.findall(r"`([^`\n]+)`", prose_all)
    backticked_metrics = [sp for sp in backtick_spans if is_backticked_plain_metric(sp)]
    backticked_noncode = [sp for sp in backtick_spans if is_backticked_noncode_entity(sp)]

    macro_opener_hits = re.findall(
        r"(?:^|\n)(?:Agentic|Automated|Large language model) [^\n.]{0,80} (?:frequently|increasingly|now) [^\n.]{0,80}",
        prose_all,
    )
    contrib_list_hits = re.findall(
        r"\bWe make (?:three|four|several) [^\n.]{0,50} contributions\b",
        prose_all,
        flags=re.IGNORECASE,
    )

    comma_plus_hits = re.findall(r",\s+plus\s+", prose_all, flags=re.IGNORECASE)
    all_plus_hits = re.findall(r"\bplus\b", prose_all, flags=re.IGNORECASE)
    alongside_hits = re.findall(r"\b(?:alongside|along with)\b", prose_all, flags=re.IGNORECASE)
    redundant_author_year_hits: list[str] = []
    for s in sentences:
        m_red = re.search(
            r"\b([A-Z][A-Za-z-]+(?:\s+(?:et al\.|and\s+[A-Z][A-Za-z-]+))?)(?=\s|[,;:])[^.?!]{1,220}\(\1,\s*\d{4}\)",
            s,
        )
        if m_red:
            redundant_author_year_hits.append(m_red.group(0)[:65])
    calque_slogan_hits = re.findall(
        r"(?:\bcriticals\b|\bnext to [A-Z]\w*|crime scene|certified an illusion|checksums beat prompts|⚠️)",
        pre_ref_all,
        flags=re.IGNORECASE,
    )

    micro_staccato_hits = [s for s in sentences if len(s.split()) <= 6]
    micro_staccato_ratio = (len(micro_staccato_hits) / len(sentences)) if sentences else 0.0
    participle_openers = [
        s
        for s in sentences
        if re.match(
            r"^[A-Z][a-z]+ing\b[^.\n]{3,120},\s+(?:[A-Z][A-Za-z-]+(?:\s+(?:et al\.|and\s+[A-Z][A-Za-z-]+))?\s*\(\d{4}\)|HALoGEN|rea-visual-verify)",
            s,
        )
    ]
    has_singular_author = bool(
        re.search(r"\bI\s+(?:term|built|indexed|rely|relied|evaluate|audit|present|report)\b", prose_all)
    )
    has_plural_our = bool(re.search(r"\bour\b", prose_all, flags=re.IGNORECASE))
    pronoun_mix = has_singular_author and has_plural_our

    orphan_third: list[str] = []
    for sec_name, sparas in sec_paras:
        sec_text = "\n".join(sparas)
        has_first = bool(re.search(r"\bFirst\b", sec_text))
        has_second = bool(re.search(r"\bSecond\b", sec_text))
        for p in sparas:
            if re.match(r"^(?:Third|Fourth),", p.strip()) and (not has_first or not has_second):
                orphan_third.append(f"{sec_name}: {p[:45]}")

    failures: list[str] = []
    if len(overclaim_hits) > 2:
        failures.append(f"overclaim_verbs={len(overclaim_hits)} (>2): {overclaim_hits[:5]}")
    if robotic_fig_hits:
        failures.append(f"robotic_figure_openers={len(robotic_fig_hits)} (>0)")
    if len(tricolon_hits) > 22:
        failures.append(f"tricolons={len(tricolon_hits)} (>22)")
    if len(ing_tail_hits) > 4:
        failures.append(f"participial_ing_tails={len(ing_tail_hits)} (>4): {ing_tail_hits[:5]}")
    if banned_zero_conn:
        failures.append(f"banned_zero_connectors={banned_zero_conn}")
    if len(ly_cluster_hits) > 4 or cleanly_count > 0:
        failures.append(f"ly_adverb_cluster={len(ly_cluster_hits)} (>4) cleanly={cleanly_count} (>0)")
    if comma_plus_hits or len(all_plus_hits) > 2:
        failures.append(f"mechanical_plus: comma_plus={len(comma_plus_hits)} total_plus={len(all_plus_hits)} (>2)")
    if len(alongside_hits) > 5:
        failures.append(f"alongside_spam={len(alongside_hits)} (>5)")
    if redundant_author_year_hits:
        failures.append(f"redundant_author_year={redundant_author_year_hits[:5]}")
    if backticked_metrics or backticked_noncode:
        failures.append(f"bad_backticks: metrics={backticked_metrics[:5]} noncode={backticked_noncode[:8]}")
    if calque_slogan_hits:
        failures.append(f"calques_or_slogans={calque_slogan_hits}")
    if orphan_third:
        failures.append(f"orphan_ordinals={orphan_third}")
    min_5plus = min(5, max(1, len(paras) // 4))
    if len(paras) >= 5 and (mean_sents_per_para < 3.0 or substantive_paras_5plus < min_5plus):
        failures.append(
            f"slide_card_paragraphs: mean_sents/para={mean_sents_per_para:.2f} (<3.0) paras>=5sents={substantive_paras_5plus} (<{min_5plus})"
        )
    if len(sentences) >= 20 and (len(micro_staccato_hits) > 6 or micro_staccato_ratio > 0.08):
        failures.append(
            f"micro_staccato_sents={len(micro_staccato_hits)} ({100*micro_staccato_ratio:.1f}%): {[s[:40] for s in micro_staccato_hits[:5]]}"
        )
    if len(participle_openers) > 3:
        failures.append(
            f"participle_author_openers={len(participle_openers)} (>3): {[s[:45] for s in participle_openers[:4]]}"
        )
    if pronoun_mix:
        failures.append("single_author_pronoun_mix: mixes singular 'I' with plural 'our'")
    if long_ratio > 0.18:
        failures.append(f"long_sentences>=35w={100*long_ratio:.1f}% (>18%)")
    if short_ratio < 0.12:
        failures.append(f"short_sentences<=12w={100*short_ratio:.1f}% (<12%)")
    if sent_cv < 0.40:
        failures.append(f"sentence_CV={sent_cv:.2f} (<0.40)")
    if uniform_runs > 8:
        failures.append(f"uniform_3sent_runs={uniform_runs} (>8)")
    if para_cv < 0.35:
        failures.append(f"paragraph_CV={para_cv:.2f} (<0.35)")
    if macro_opener_hits or contrib_list_hits:
        failures.append(f"macro_openers_or_contrib_lists={len(macro_opener_hits)+len(contrib_list_hits)} (>0)")

    pdf_parity: dict[str, Any] | None = None
    if pdf_path is not None:
        bib_guess = md_path.resolve().parent.parent / "typst" / "references.bib"
        pdf_parity = audit_pdf_parity(pdf_path, bib_guess if bib_guess.is_file() else None)
        if not pdf_parity.get("ok"):
            failures.append(f"pdf_parity_failed: {pdf_parity}")

    return {
        "ok": len(failures) == 0,
        "file": str(md_path),
        "metrics": {
            "paragraphs": len(paras),
            "sentences": len(sent_lengths),
            "mean_sents_per_para": round(mean_sents_per_para, 2),
            "substantive_paras_5plus": substantive_paras_5plus,
            "sent_mean_words": round(sent_mean, 2),
            "sent_sd_words": round(sent_sd, 2),
            "sent_cv": round(sent_cv, 3),
            "para_cv": round(para_cv, 3),
            "short_ratio_pct": round(100.0 * short_ratio, 1),
            "long_ratio_pct": round(100.0 * long_ratio, 1),
            "uniform_3sent_runs": uniform_runs,
            "micro_staccato_sents": len(micro_staccato_hits),
            "participle_author_openers": len(participle_openers),
            "pronoun_mix": pronoun_mix,
            "overclaim_verbs": len(overclaim_hits),
            "robotic_figure_openers": len(robotic_fig_hits),
            "tricolons": len(tricolon_hits),
            "participial_ing_tails": len(ing_tail_hits),
            "banned_zero_connectors": len(banned_zero_conn),
            "mechanical_plus_total": len(all_plus_hits),
            "comma_plus": len(comma_plus_hits),
            "alongside_count": len(alongside_hits),
            "redundant_author_year": len(redundant_author_year_hits),
            "ly_adverb_cluster": len(ly_cluster_hits),
            "cleanly_count": cleanly_count,
            "backticked_plain_metrics": len(backticked_metrics),
            "backticked_noncode": len(backticked_noncode),
            "calques_slogans": len(calque_slogan_hits),
            "orphan_ordinals": len(orphan_third),
        },
        "failures": failures,
        "outline_first_sentences": [f"P{i:02d}: {s}" for i, s in enumerate(outline_first_sentences, 1)],
        "pdf_parity": pdf_parity,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Structural & rhetorical anti-AI gate for English papers.")
    parser.add_argument("manuscript", type=Path, help="Path to English markdown manuscript")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional compiled PDF path for numeric/bib parity check")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    res = analyze_prose(args.manuscript.resolve(), pdf_path=args.pdf.resolve() if args.pdf else None)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if res["ok"] else "FAIL"
        m = res["metrics"]
        print(
            f"cek_prosa_en: {status} | paras={m['paragraphs']} sents={m['sentences']} "
            f"sents/para={m['mean_sents_per_para']} >=5s_paras={m['substantive_paras_5plus']} "
            f"sent_CV={m['sent_cv']} para_CV={m['para_cv']} short={m['short_ratio_pct']}% long={m['long_ratio_pct']}%"
        )
        print(
            f"  tells: overclaim={m['overclaim_verbs']} fig_open={m['robotic_figure_openers']} "
            f"tricolons={m['tricolons']} ing_tails={m['participial_ing_tails']} "
            f"plus={m['mechanical_plus_total']}(comma={m['comma_plus']}) "
            f"alongside={m['alongside_count']} red_cite={m['redundant_author_year']} "
            f"ly={m['ly_adverb_cluster']} "
            f"bt_num={m['backticked_plain_metrics']} bt_noncode={m['backticked_noncode']} "
            f"calques={m['calques_slogans']} orphans={m['orphan_ordinals']}"
        )
        for fail in res["failures"]:
            print(f"  [FAIL] {fail}")
        if res["pdf_parity"] is not None:
            print(f"  pdf_parity: {res['pdf_parity']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
