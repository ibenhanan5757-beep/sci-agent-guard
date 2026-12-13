#!/usr/bin/env python3
"""Linter deterministik 0-token untuk memeriksa kesesuaian suara Benhanan & anti-AI-slop.

Mendukung pemeriksaan berkas Markdown (.md), konfigurasi blog YAML (.yaml/.yml),
atau direktori penuh, serta kalibrasi internal (`evaluasi-emas`).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from typing import Any

import yaml

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SLOP_FILE_READONLY = pathlib.Path(__file__).resolve().parent / "frasa_slop.txt"

EXTRA_CALQUES = [
    "di persimpangan",
    "lebih membumi",
    "membumi",
    "menyingkap",
    "dengan sendirinya",
    "berkesempatan bertanding",
    "jurang psikologis",
    "menawarkan ruang yang berkebalikan",
    "di era linimasa",
    "dirawat secara berkala",
    "kanal yang paling nyaman",
    "tantangan terbesarnya bukan",
    "kelemahan terbesar",
    "penyakit klasik",
    "menegaskan pelajaran",
    "pendekatan yang lebih",
    "merawat catatan",
    "di luar dugaan awal",
    "dengan umpan balik tertinggi",
    "bukan proyek pemeliharaan",
]

NATURAL_MARKERS: list[tuple[str, re.Pattern[str]]] = [
    ("aku", re.compile(r"\baku\b", re.I)),
    ("ku_affix", re.compile(r"\bku[a-z]{3,}\b|\b[a-z]{3,}ku\b", re.I)),
    ("jadi", re.compile(r"\bjadi\b", re.I)),
    ("kalau", re.compile(r"\b(?:kalau|kalo)\b", re.I)),
    ("tapi", re.compile(r"\btapi\b", re.I)),
    ("biar", re.compile(r"\bbiar\b", re.I)),
    ("soalnya", re.compile(r"\bsoalnya\b", re.I)),
    ("cuma", re.compile(r"\bcuma\b", re.I)),
    ("misal", re.compile(r"\bmisal(?:nya)?\b", re.I)),
    ("terus", re.compile(r"\bterus\b", re.I)),
    ("padahal", re.compile(r"\bpadahal\b", re.I)),
    ("malah", re.compile(r"\bmalah\b", re.I)),
    ("langsung", re.compile(r"\blangsung\b", re.I)),
    ("intinya", re.compile(r"\bintinya\b", re.I)),
    ("simpel", re.compile(r"\b(?:simpel|simple)\b", re.I)),
    ("kayak", re.compile(r"\bkayak\b", re.I)),
    ("nah", re.compile(r"\bnah\b", re.I)),
    ("buat", re.compile(r"\bbuat\b", re.I)),
    ("sama", re.compile(r"\bsama\b", re.I)),
    ("bikin", re.compile(r"\bbikin\b", re.I)),
]

SEVERITY_PENALTY = {
    "KRITIS": 20,
    "TINGGI": 10,
    "PERINGATAN": 5,
}


def load_slop_phrases() -> list[str]:
    phrases: list[str] = []
    if SLOP_FILE_READONLY.is_file():
        for ln in SLOP_FILE_READONLY.read_text(encoding="utf-8-sig").splitlines():
            s = ln.strip()
            if s and not s.startswith("#"):
                phrases.append(s.lower())
    for p in EXTRA_CALQUES:
        if p.lower() not in phrases:
            phrases.append(p.lower())
    return phrases


def strip_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    for abbr in ("dkk.", "dll.", "dsb.", "Dr.", "Prof.", "No.", "SNI.", "vs."):
        cleaned = cleaned.replace(abbr, abbr[:-1] + "\u2024")
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9\"“(\[])", cleaned)
    return [p.replace("\u2024", ".").strip() for p in parts if len(p.split()) >= 2]


def parse_markdown_sections(raw: str) -> tuple[str, str, list[str]]:
    """Kembalikan (prose_text, full_list_text, non_quote_lines) bebas code/math/URL/caption."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
    header_texts: list[str] = []
    body = raw
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
            if isinstance(meta, dict):
                for key in ("title", "subtitle"):
                    if meta.get(key):
                        header_texts.append(str(meta[key]))
        except Exception:
            pass
        body = m.group(2)

    # Buang fenced code block & display math
    body = re.sub(r"```[\s\S]*?```", "\n", body)
    body = re.sub(r"\$\$[\s\S]*?\$\$", "\n", body)
    # Buang gambar standalone beserta caption museum/aset
    lines_clean: list[str] = []
    list_lines: list[str] = []
    for ln in body.splitlines():
        st = ln.strip()
        if not st:
            continue
        if re.match(r"^!\[[^\]]*\]\([^)]*\)", st):
            continue
        if st.startswith("|"):
            continue
        if re.match(r"^\[\^[A-Za-z0-9_-]+\]:", st):
            st = re.sub(r"^\[\^[A-Za-z0-9_-]+\]:\s*", "", st)
        list_lines.append(ln)
        # Hapus markdown link url & inline code untuk audit prosa
        no_code = re.sub(r"`[^`]+`", "code", st)
        no_url = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", no_code)
        no_fn = re.sub(r"\[\^[A-Za-z0-9_-]+\]", "", no_url)
        no_heading = re.sub(r"^#{1,6}\s+", "", no_fn)
        no_callout = re.sub(r"^>\s*(?:\[![A-Z]+\])?\s*", "", no_heading)
        lines_clean.append(no_callout)

    all_prose = "\n".join(header_texts + lines_clean)
    return all_prose, body, list_lines


def extract_yaml_prose(raw: str) -> str:
    data = yaml.safe_load(raw) or {}
    chunks: list[str] = []
    site = data.get("site") or {}
    for k in ("subtitle", "description"):
        if site.get(k):
            chunks.append(str(site[k]))
    home = data.get("home") or {}
    for k in ("greeting", "lead", "beliefs_heading", "likes_heading"):
        if home.get(k):
            chunks.append(str(home[k]))
    for p in home.get("paragraphs") or []:
        chunks.append(strip_html_tags(str(p)))
    for b in home.get("beliefs") or []:
        chunks.append(str(b))
    for lk in home.get("likes") or []:
        chunks.append(strip_html_tags(str(lk)))
    cats = data.get("categories") or {}
    for _, cinfo in cats.items():
        if isinstance(cinfo, dict) and cinfo.get("description"):
            chunks.append(str(cinfo["description"]))
    for proj in data.get("projects") or []:
        if isinstance(proj, dict) and proj.get("summary"):
            chunks.append(str(proj["summary"]))
    contact = data.get("contact") or {}
    for k in ("heading", "intro", "colophon_title"):
        if contact.get(k):
            chunks.append(str(contact[k]))
    for col in contact.get("colophon_items") or []:
        chunks.append(strip_html_tags(str(col)))
    return "\n".join(re.sub(r"\s+", " ", c).strip() for c in chunks if c and str(c).strip())


def count_clause_dashes(text: str) -> tuple[int, list[str]]:
    hits: list[str] = []
    # Semua em-dash U+2014 dihitung (baik rapat kata—kata maupun berspasi)
    for m in re.finditer(r"[^\n]{0,20}—[^\n]{0,20}", text):
        hits.append(m.group(0).strip())
    # En-dash U+2013 HANYA dihitung bila bukan rentang angka/tahun/skor (misal 2025–2026 atau 14–20 aman)
    for m in re.finditer(r"\s–\s", text):
        start = max(0, m.start() - 20)
        end = min(len(text), m.end() + 20)
        hits.append(text[start:end].strip())
    return len(hits), hits


def strip_quoted_spans(text: str) -> str:
    return re.sub(r'"[^"\n]*"|“[^”\n]*”', " ", text)


def analyze_text(
    prose: str,
    *,
    register: str,
    slop_phrases: list[str],
    raw_body_for_lists: str = "",
    label: str = "<teks>",
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    words = re.findall(r"\b\w+\b", prose)
    word_count = len(words)

    # 1. EM_DASH
    dash_count, dash_samples = count_clause_dashes(prose)
    if register in ("R2", "R3", "R4") and dash_count > 0:
        findings.append({
            "kode": "EM_DASH",
            "tingkat": "KRITIS",
            "jumlah": dash_count,
            "pesan": f"Ditemukan {dash_count} em-dash/en-dash pemisah klausa (target {register}: 0).",
            "contoh": dash_samples[:4],
        })
    elif register == "R5" and dash_count > 1:
        findings.append({
            "kode": "EM_DASH",
            "tingkat": "PERINGATAN",
            "jumlah": dash_count,
            "pesan": f"Em-dash di R5 berlebih ({dash_count}x, anjuran <= 1).",
            "contoh": dash_samples[:4],
        })

    # 2. PRONOMINA_TIDAK_COCOK
    unquoted = strip_quoted_spans(prose)
    if register in ("R2", "R3", "R4"):
        saya_hits = re.findall(r"\bsaya\b", unquoted, re.I)
        if saya_hits:
            findings.append({
                "kode": "PRONOMINA_TIDAK_COCOK",
                "tingkat": "KRITIS",
                "jumlah": len(saya_hits),
                "pesan": f"Pronomina 'saya' muncul {len(saya_hits)}x pada register {register} (wajib 'aku'/'-ku').",
                "contoh": saya_hits[:4],
            })
    elif register == "R5":
        aku_hits = re.findall(r"\baku\b", unquoted, re.I)
        if aku_hits:
            findings.append({
                "kode": "PRONOMINA_TIDAK_COCOK",
                "tingkat": "PERINGATAN",
                "jumlah": len(aku_hits),
                "pesan": f"Pronomina 'aku' muncul {len(aku_hits)}x pada register R5 formal.",
                "contoh": aku_hits[:4],
            })

    # 3. STRUKTUR_NOT_X_BUT_Y
    bukan_melainkan = re.findall(r"\bbukan\b[^.!?\n]{1,95}\bmelainkan\b", prose, re.I)
    if bukan_melainkan:
        findings.append({
            "kode": "STRUKTUR_NOT_X_BUT_Y",
            "tingkat": "KRITIS",
            "jumlah": len(bukan_melainkan),
            "pesan": f"Pola AI 'bukan ... melainkan ...' muncul {len(bukan_melainkan)}x (0x di korpus asli).",
            "contoh": [x.strip() for x in bukan_melainkan[:3]],
        })
    tidak_hanya = re.findall(
        r"\b(?:tidak|tak)\s+hanya\b[^.!?\n]{1,95}\b(?:tetapi|tapi|melainkan)\s+juga\b",
        prose,
        re.I,
    )
    alih_alih = re.findall(r"(?:^|[.?!]\s+)Alih-alih\b", prose)
    not_x_high = tidak_hanya + alih_alih
    if not_x_high:
        findings.append({
            "kode": "STRUKTUR_KONTRAS_KLise",
            "tingkat": "TINGGI",
            "jumlah": len(not_x_high),
            "pesan": f"Konstruksi kontras klise ('tidak hanya...tetapi juga' / 'Alih-alih') muncul {len(not_x_high)}x.",
            "contoh": [x.strip() for x in not_x_high[:3]],
        })

    # 4. KLISE_AI_DAN_KALK
    matched_slop: list[str] = []
    for ph in slop_phrases:
        if re.search(r"(?<!\w)" + re.escape(ph) + r"(?!\w)", prose, re.I):
            matched_slop.append(ph)
    if matched_slop:
        findings.append({
            "kode": "KLISE_AI_DAN_KALK",
            "tingkat": "KRITIS",
            "jumlah": len(matched_slop),
            "pesan": f"Ditemukan {len(matched_slop)} frasa klise/kalk AI: {', '.join(matched_slop[:6])}.",
            "contoh": matched_slop[:6],
        })

    # 5. DAFTAR_BOLD_COLON_AI (kecuali glosarium pendek <= 3 kata seperti Nyungging)
    if raw_body_for_lists:
        lines = raw_body_for_lists.splitlines()
        run_items: list[str] = []
        bold_blocks: list[list[str]] = []
        rx_bold_item = re.compile(r"^\s*(?:\d+\.|[-*])\s+\*\*([^*]+)\*\*\s*:")
        for ln in lines:
            m_b = rx_bold_item.match(ln)
            if m_b:
                label_txt = m_b.group(1).strip()
                # Pengecualian untuk glosarium istilah teknis/tradisional singkat (<= 3 kata)
                if len(label_txt.split()) >= 4:
                    run_items.append(ln.strip())
                else:
                    if len(run_items) >= 3:
                        bold_blocks.append(run_items)
                    run_items = []
            else:
                if len(run_items) >= 3:
                    bold_blocks.append(run_items)
                run_items = []
        if len(run_items) >= 3:
            bold_blocks.append(run_items)
        if bold_blocks:
            findings.append({
                "kode": "DAFTAR_BOLD_COLON_AI",
                "tingkat": "TINGGI",
                "jumlah": len(bold_blocks),
                "pesan": f"Ditemukan {len(bold_blocks)} blok daftar >=3 butir berpola AI '**Kalimat panjang**: ...'.",
                "contoh": [blk[0][:80] for blk in bold_blocks[:2]],
            })

    # 6. RITME_SERAGAM (hanya jika cukup kalimat >= 8)
    sentences = split_sentences(prose)
    sent_lengths = [len(s.split()) for s in sentences]
    sd_len = 0.0
    if len(sent_lengths) >= 8:
        mean_len = sum(sent_lengths) / len(sent_lengths)
        sd_len = math.sqrt(sum((x - mean_len) ** 2 for x in sent_lengths) / len(sent_lengths))
        uniform_blocks: list[str] = []
        idx = 0
        while idx <= len(sent_lengths) - 4:
            j = idx + 4
            win = sent_lengths[idx:j]
            if all(17 <= w <= 28 for w in win) or ((max(win) - min(win)) <= 4 and min(win) >= 10):
                while j < len(sent_lengths):
                    wn = sent_lengths[j]
                    ext = win + [wn]
                    if all(17 <= w <= 28 for w in ext) or ((max(ext) - min(ext)) <= 4 and wn >= 10):
                        win = ext
                        j += 1
                    else:
                        break
                uniform_blocks.append(f"kal {idx+1}-{j}: {win}")
                idx = j
            else:
                idx += 1
        if sd_len < 4.5 or uniform_blocks:
            findings.append({
                "kode": "RITME_SERAGAM",
                "tingkat": "PERINGATAN",
                "jumlah": max(1, len(uniform_blocks)),
                "pesan": f"Ritme kalimat terlalu seragam (SD={sd_len:.1f}, blok seragam={len(uniform_blocks)}).",
                "contoh": uniform_blocks[:3],
            })

    # 7. TANDA_BACA_ELABORATIF
    semicolon_cnt = unquoted.count(";")
    excl_cnt = unquoted.count("!")
    if register in ("R2", "R3") and (semicolon_cnt > 1 or excl_cnt > 2):
        findings.append({
            "kode": "TANDA_BACA_ELABORATIF",
            "tingkat": "PERINGATAN",
            "jumlah": semicolon_cnt + excl_cnt,
            "pesan": f"Titik koma ({semicolon_cnt}x) atau tanda seru ({excl_cnt}x) agak tinggi untuk {register}.",
            "contoh": [],
        })

    # 8. JEJAK_SUARA_ALAMI (khusus teks cukup panjang >= 150 kata di R2/R3)
    hit_markers = [name for name, rx in NATURAL_MARKERS if rx.search(prose)]
    if register in ("R2", "R3") and word_count >= 150 and len(hit_markers) < 4:
        findings.append({
            "kode": "JEJAK_SUARA_ALAMI",
            "tingkat": "PERINGATAN",
            "jumlah": 1,
            "pesan": f"Penanda alami Benhanan hanya {len(hit_markers)} jenis ({', '.join(hit_markers) or 'nihil'}); target >= 4 jenis.",
            "contoh": hit_markers,
        })

    score = 100
    kritis_cnt = 0
    for f in findings:
        if f["tingkat"] == "KRITIS":
            kritis_cnt += f["jumlah"]
            score -= SEVERITY_PENALTY["KRITIS"] * min(3, f["jumlah"])
        elif f["tingkat"] == "TINGGI":
            score -= SEVERITY_PENALTY["TINGGI"] * min(3, f["jumlah"])
        else:
            score -= SEVERITY_PENALTY["PERINGATAN"]
    score = max(0, score)
    status = "LOLOS" if (kritis_cnt == 0 and score >= 85) else "PERLU_REVISI"

    return {
        "file": label,
        "register": register,
        "word_count": word_count,
        "sentence_count": len(sentences),
        "sentence_sd": round(sd_len, 2),
        "natural_markers_count": len(hit_markers),
        "natural_markers": hit_markers,
        "kritis_count": kritis_cnt,
        "score": score,
        "status": status,
        "findings": findings,
    }


def check_target(target: pathlib.Path, register: str) -> list[dict[str, Any]]:
    slop_phrases = load_slop_phrases()
    files: list[pathlib.Path] = []
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = sorted(
            p for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in (".md", ".yaml", ".yml")
        )
    else:
        raise FileNotFoundError(f"Target tidak ditemukan: {target}")

    results: list[dict[str, Any]] = []
    for fp in files:
        raw = fp.read_text(encoding="utf-8")
        if fp.suffix.lower() in (".yaml", ".yml"):
            prose = extract_yaml_prose(raw)
            body_for_lists = ""
        else:
            prose, body_for_lists, _ = parse_markdown_sections(raw)
        results.append(
            analyze_text(
                prose,
                register=register,
                slop_phrases=slop_phrases,
                raw_body_for_lists=body_for_lists,
                label=fp.as_posix(),
            )
        )
    return results


def run_gold_calibration() -> dict[str, Any]:
    slop_phrases = load_slop_phrases()
    slop_samples = [
        (
            "slop_1_bio_ai",
            "R2",
            "Halo, saya Benhanan. Sehari-hari saya belajar di persimpangan ekonomi dan teknologi. "
            "Di era modern ini, pendekatan yang lebih membumi menjadi kunci—bukan sekadar teori, "
            "melainkan aksi nyata yang menyingkap solusi inovatif secara komprehensif.",
            "",
        ),
        (
            "slop_2_list_ai",
            "R3",
            "Tantangan terbesarnya bukan di kode, melainkan di arsitektur. Dalam kerangka itu, ada tiga "
            "hal krusial yang perlu dicatat:\n\n"
            "1. **Apakah struktur data sudah disiapkan untuk jangka panjang?**: memastikan skalabilitas.\n"
            "2. **Apakah seluruh modul sudah terintegrasi secara holistik?**: menjaga konsistensi sistem.\n"
            "3. **Apakah evaluasi umpan balik sudah dijalankan?**: menghindari kesalahan berulang.\n",
            "1. **Apakah struktur data sudah disiapkan untuk jangka panjang?**: memastikan skalabilitas.\n"
            "2. **Apakah seluruh modul sudah terintegrasi secara holistik?**: menjaga konsistensi sistem.\n"
            "3. **Apakah evaluasi umpan balik sudah dijalankan?**: menghindari kesalahan berulang.\n",
        ),
        (
            "slop_3_kopsis_ai",
            "R3",
            "Saya merancang alat ini agar pengguna mendapatkan pengalaman terbaik—bukan sistem yang rumit, "
            "melainkan antarmuka yang akrab. Pada akhirnya, semua berjalan dengan sendirinya di balik layar.",
            "",
        ),
    ]
    benhanan_samples = [
        (
            "emas_1_bio",
            "R2",
            "Halo, aku Benhanan. Aku kelas XII IPA di MAN Insan Cendekia Pekalongan. "
            "Sehari-hari waktuku habis buat belajar ekonomi, ngulik simulasi sistem, sama nyiapin UTBK. "
            "Awalnya aku tertarik lihat alur produksi waktu sering merhatiin usaha popcorn orang tua di rumah. "
            "Kalau mau beneran paham cara kerja sesuatu, biasanya aku coba bikin dulu versi simpelnya dari nol biar ketahuan macetnya di mana.",
            "",
        ),
        (
            "emas_2_teknis",
            "R3",
            "Waktu ngerjain Kopsis Peka, masalah aslinya simpel: pengurus koperasi sudah biasa pakai Google Sheets, "
            "tapi sering lupa catat tanggal restok dan telat sadar kalau stok hampir habis. Jadi bukannya bikin aplikasi baru "
            "yang malah bikin orang malas pakai, aku biarkan mereka tetap di spreadsheet biasa. Bedanya, di belakangnya kupasang "
            "Google Apps Script biar pengecekan stok jalan otomatis. Kalau mau ubah batas stok minimum, tinggal ganti angka di kolom tabelnya langsung.",
            "",
        ),
        (
            "emas_3_refleksi",
            "R2",
            "Kalau kepala sudah penuh sama soal latihan, aku biasanya jalan santai pagi di jalur hutan. "
            "Tanpa target langkah, tanpa buka HP. Anehnya, ide buat ngeberesin bug atau paham soal ekonomi sering muncul justru pas lagi jalan pelan gitu. "
            "Dulu di redaksi OZON aku juga belajar hal yang sama: tulisan yang enak dibaca itu biasanya langsung ke intinya dan jujur apa adanya.",
            "",
        ),
    ]

    tp = fp_cnt = tn = fn = 0
    cases: list[dict[str, Any]] = []
    for name, reg, txt, raw_list in slop_samples:
        r = analyze_text(txt, register=reg, slop_phrases=slop_phrases, raw_body_for_lists=raw_list, label=name)
        pred_slop = r["status"] == "PERLU_REVISI" and r["score"] < 60
        if pred_slop:
            tp += 1
        else:
            fn += 1
        cases.append({"case": name, "expected": "SLOP(<60)", "score": r["score"], "status": r["status"], "ok": pred_slop})

    for name, reg, txt, raw_list in benhanan_samples:
        r = analyze_text(txt, register=reg, slop_phrases=slop_phrases, raw_body_for_lists=raw_list, label=name)
        pred_clean = r["status"] == "LOLOS" and r["score"] >= 85
        if pred_clean:
            tn += 1
        else:
            fp_cnt += 1
        cases.append({"case": name, "expected": "EMAS(LOLOS>=85)", "score": r["score"], "status": r["status"], "ok": pred_clean})

    precision = tp / max(tp + fp_cnt, 1)
    recall = tp / max(tp + fn, 1)
    all_ok = all(c["ok"] for c in cases)
    return {
        "lolos": all_ok,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp,
        "fp": fp_cnt,
        "tn": tn,
        "fn": fn,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Linter kesesuaian suara Benhanan & anti-AI-slop")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cek = sub.add_parser("cek", help="Audit berkas .md / .yaml atau folder")
    p_cek.add_argument("target", type=pathlib.Path)
    p_cek.add_argument("--register", choices=["R2", "R3", "R4", "R5"], default="R2")
    p_cek.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("evaluasi-emas", help="Uji kalibrasi precision/recall pada 3 slop vs 3 emas")
    p_eval.add_argument("--json", action="store_true")

    args = parser.parse_args()

    if args.cmd == "evaluasi-emas":
        res = run_gold_calibration()
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"Evaluasi Emas: lolos={res['lolos']} | precision={res['precision']} | recall={res['recall']}")
            for c in res["cases"]:
                print(f"  - {c['case']:20s} -> skor={c['score']:3d} status={c['status']:12s} ({'OK' if c['ok'] else 'GAGAL'})")
        return 0 if res["lolos"] else 1

    try:
        results = check_target(args.target, args.register)
    except Exception as e:
        print(f"GALAT: {e}", file=sys.stderr)
        return 1

    overall_ok = all(r["status"] == "LOLOS" for r in results)
    payload = {
        "lolos": overall_ok,
        "register": args.register,
        "total_files": len(results),
        "results": results,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(
                f"[{r['status']}] {r['file']} | skor={r['score']} | kritis={r['kritis_count']} | "
                f"kata={r['word_count']} | markers={r['natural_markers_count']} | SD={r['sentence_sd']}"
            )
            for f in r["findings"]:
                print(f"    - {f['tingkat']} [{f['kode']}]: {f['pesan']}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
