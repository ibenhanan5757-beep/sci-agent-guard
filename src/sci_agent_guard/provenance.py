"""Cryptographic source-cache provenance, DOI verification, and claim-to-source auditing.

Provides zero-dependency Python 3.10+ utilities to prevent Source-Cache Compliance Theater:
every downloaded scholarly document is hashed (SHA-256) into a `_manifest.json` ledger,
every manuscript statistic is bound to an explicit `<!--Kn-->` claim ID, and every verbatim
quote fragment is verified directly against the archived source text on disk.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = "_manifest.json"
CLAIM_TAG_RE = re.compile(r"<!--\s*(K\d+(?:\s*,\s*K\d+)*)\s*-->")
NUMBER_PATTERNS_EN = [
    re.compile(r"(?:\$|USD|EUR|GBP)\s?\d[\d.,]*(?:\s?(?:thousand|million|billion|trillion|[KMBT]\b))?", re.I),
    re.compile(r"\d+(?:[.,]\d+)?\s?(?:%|percent\b)", re.I),
    re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b"),
    re.compile(r"\b\d+\.\d+\b"),
    re.compile(r"\b(?:in|since|from|between|by|during|through|year)\s+((?:19|20)\d{2})\b", re.I),
]


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(source_dir: Path, filename: str = MANIFEST_FILENAME) -> dict[str, Any]:
    """Load an existing provenance manifest or initialize an empty ledger."""
    manifest_path = source_dir / filename
    if not manifest_path.is_file():
        return {"schema": "sci-agent-guard/manifest-1.0", "entries": {}}
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if "entries" not in data or not isinstance(data["entries"], dict):
        data["entries"] = {}
    return data


def record_download(
    source_dir: Path,
    file_path: Path,
    *,
    source_url: str,
    doi: str | None = None,
    fetcher: str = "manual",
    manifest_filename: str = MANIFEST_FILENAME,
) -> dict[str, Any]:
    """Record a downloaded source file and its SHA-256 checksum into `_manifest.json`."""
    source_dir.mkdir(parents=True, exist_ok=True)
    resolved_file = file_path.resolve()
    digest = sha256_file(resolved_file)
    size_bytes = resolved_file.stat().st_size
    rel_name = resolved_file.name

    manifest = load_manifest(source_dir, manifest_filename)
    entry = {
        "filename": rel_name,
        "sha256": digest,
        "size_bytes": size_bytes,
        "source_url": source_url,
        "doi": doi or "",
        "fetcher": fetcher,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest["entries"][rel_name] = entry
    (source_dir / manifest_filename).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return entry


def _is_html_challenge(path: Path) -> bool:
    """Detect HTTP 403 / anti-bot HTML challenge pages cached on disk."""
    try:
        head = path.read_bytes()[:8192].decode("utf-8", errors="ignore")
    except OSError:
        return False
    has_html = bool(re.search(r"(?:<!doctype\s+html|<html\b)", head, re.I))
    has_gate = bool(
        re.search(
            r"(?:403\s+forbidden|access\s+denied|just\s+a\s+moment|attention\s+required|"
            r"verify\s+you\s+are\s+human|cloudflare|enable\s+javascript\s+and\s+cookies|captcha)",
            head,
            re.I,
        )
    )
    return has_html and has_gate


def _is_abstract_only_stub(path: Path, meta: dict[str, Any], *, min_fulltext_words: int = 250) -> bool:
    """Detect abstract-only / metadata-only files that clear byte-floor and HTML checks."""
    fetcher = str(meta.get("fetcher") or "").lower()
    if "abstract" in fetcher or "abstrak" in fetcher:
        return True
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    head = text[:1024]
    if re.search(r"(?i)(?:abstract[- ]only|bagian:\s*judul\s+dan\s+abstrak|metadata[- ]only)", head):
        return True
    return len(re.findall(r"\b\w+\b", text)) < min_fulltext_words


def verify_manifest(
    source_dir: Path,
    *,
    manifest_filename: str = MANIFEST_FILENAME,
    min_bytes: int = 64,
    reject_html_challenges: bool = True,
    reject_abstract_only: bool = False,
    min_fulltext_words: int = 250,
) -> dict[str, Any]:
    """Verify that every non-manifest file in `source_dir` is registered with intact SHA-256."""
    manifest_path = source_dir / manifest_filename
    if not source_dir.is_dir():
        return {
            "ok": False,
            "error": f"Source directory not found: {source_dir}",
            "unmanifested": [],
            "corrupted": [],
            "missing": [],
            "undersized": [],
            "html_challenges": [],
            "abstract_only": [],
        }

    manifest = load_manifest(source_dir, manifest_filename)
    entries = manifest.get("entries", {})

    unmanifested: list[str] = []
    corrupted: list[dict[str, str]] = []
    missing: list[str] = []
    undersized: list[str] = []
    html_challenges: list[str] = []
    abstract_only: list[str] = []
    verified_count = 0

    disk_files = {
        p.name: p
        for p in sorted(source_dir.iterdir())
        if p.is_file() and p.name != manifest_filename and not p.name.startswith(".")
    }

    for fname in sorted(disk_files):
        if fname not in entries:
            unmanifested.append(fname)

    for fname, meta in sorted(entries.items()):
        fpath = disk_files.get(fname)
        if fpath is None:
            missing.append(fname)
            continue
        actual_hash = sha256_file(fpath)
        expected_hash = str(meta.get("sha256") or "")
        if actual_hash != expected_hash:
            corrupted.append({"filename": fname, "expected": expected_hash, "actual": actual_hash})
            continue
        if fpath.stat().st_size < min_bytes:
            undersized.append(fname)
            continue
        if reject_html_challenges and _is_html_challenge(fpath):
            html_challenges.append(fname)
            continue
        if reject_abstract_only and _is_abstract_only_stub(fpath, meta, min_fulltext_words=min_fulltext_words):
            abstract_only.append(fname)
            continue
        verified_count += 1

    ok = (
        manifest_path.is_file()
        and not unmanifested
        and not corrupted
        and not missing
        and not undersized
        and not html_challenges
        and not abstract_only
    )
    return {
        "ok": ok,
        "manifest_present": manifest_path.is_file(),
        "verified_count": verified_count,
        "unmanifested": unmanifested,
        "corrupted": corrupted,
        "missing": missing,
        "undersized": undersized,
        "html_challenges": html_challenges,
        "abstract_only": abstract_only,
    }


def _http_get_json(url: str, *, timeout: float = 15.0, headers: dict[str, str] | None = None) -> dict[str, Any]:
    req_headers = {"User-Agent": "sci-agent-guard/1.0 (mailto:ibenhanan5757@gmail.com)"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def query_crossref_doi(doi: str, *, timeout: float = 15.0) -> dict[str, Any]:
    """Query Crossref Works API to verify DOI existence and bibliographic metadata."""
    clean_doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    encoded = urllib.parse.quote(clean_doi, safe="")
    url = f"https://api.crossref.org/works/{encoded}"
    try:
        payload = _http_get_json(url, timeout=timeout)
        msg = payload.get("message", {})
        titles = msg.get("title") or []
        authors = [
            f"{a.get('given', '')} {a.get('family', '')}".strip()
            for a in (msg.get("author") or [])
        ]
        year = None
        for key in ("published-print", "published-online", "issued", "created"):
            parts = ((msg.get(key) or {}).get("date-parts") or [[]])[0]
            if parts:
                year = parts[0]
                break
        return {
            "found": True,
            "doi": msg.get("DOI", clean_doi),
            "title": titles[0] if titles else "",
            "authors": authors,
            "year": year,
            "venue": (msg.get("container-title") or [""])[0],
            "retracted": any(
                str(rel.get("type", "")).lower() == "retraction"
                for rel in (msg.get("update-to") or [])
            ),
        }
    except urllib.error.HTTPError as exc:
        return {"found": False, "doi": clean_doi, "error": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"found": False, "doi": clean_doi, "error": str(exc)}


def query_openalex_work(doi: str, *, timeout: float = 15.0) -> dict[str, Any]:
    """Query OpenAlex Works API for retraction status, open-access status, and citation count."""
    clean_doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi.strip(), flags=re.I)
    encoded = urllib.parse.quote(f"https://doi.org/{clean_doi}", safe="")
    url = f"https://api.openalex.org/works/{encoded}"
    try:
        data = _http_get_json(url, timeout=timeout)
        oa = data.get("open_access") or {}
        return {
            "found": True,
            "doi": clean_doi,
            "openalex_id": data.get("id", ""),
            "title": data.get("title", ""),
            "publication_year": data.get("publication_year"),
            "cited_by_count": data.get("cited_by_count", 0),
            "is_retracted": bool(data.get("is_retracted", False)),
            "is_oa": bool(oa.get("is_oa", False)),
            "oa_url": oa.get("oa_url") or "",
        }
    except urllib.error.HTTPError as exc:
        return {"found": False, "doi": clean_doi, "error": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"found": False, "doi": clean_doi, "error": str(exc)}


def normalize_number_token(token: str) -> str:
    """Normalize numeric expressions ('1,200.5', '21.6 %') for exact equality matching."""
    s = token.lower().replace(" ", "").replace("percent", "%")
    prefix = ""
    for p in ("usd", "eur", "gbp", "$"):
        if s.startswith(p):
            prefix = p
            s = s[len(p) :]
            break
    m = re.match(r"([\d.,]+)(.*)", s)
    if not m:
        return prefix + s
    core, suffix = m.groups()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", core):
        core = core.replace(",", "")
    elif "," in core and "." in core:
        core = core.replace(",", "")
    elif "," in core and not re.fullmatch(r"\d+,\d{1,2}", core):
        core = core.replace(",", "")
    else:
        core = core.replace(",", ".")
    return prefix + core.rstrip(".") + suffix


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract statistical/numeric tokens from English prose while ignoring plain citation years."""
    found: list[str] = []
    for pat in NUMBER_PATTERNS_EN:
        for m in pat.finditer(text):
            val = m.group(1) if m.groups() and m.group(1) else m.group(0)
            found.append(val)
    return found


def parse_claim_map(claim_map_md: str) -> dict[str, dict[str, Any]]:
    """Parse markdown claim-map tables (`| ID | ... | Source | Quote | Status |`)."""
    claims: dict[str, dict[str, Any]] = {}
    col_source, col_quote = 2, 3
    for line in claim_map_md.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and cells[0].lower() == "id":
            for i, col in enumerate(cells):
                low = col.lower()
                if "source" in low or "sumber" in low:
                    col_source = i
                elif "quote" in low or "kutipan" in low:
                    col_quote = i
            continue
        if cells and re.fullmatch(r"K\d+", cells[0]):
            cid = cells[0]
            source = cells[col_source] if len(cells) > col_source else ""
            quote = cells[col_quote] if len(cells) > col_quote else ""
            status = cells[-1]
            claims[cid] = {
                "id": cid,
                "source": source,
                "quote": quote,
                "status": status,
                "verified": ("✅" in status) or ("verified" in status.lower()) or ("pass" in status.lower()),
            }
    return claims


def _strip_references_and_headings(manuscript_md: str) -> str:
    body = re.split(
        r"^##\s+(?:References|Bibliography|Works\s+Cited|Appendix|Appendices)\s*:?\s*$",
        manuscript_md,
        flags=re.M | re.I,
    )[0]
    body = re.sub(r"^```.*?^```", "", body, flags=re.S | re.M)
    return re.sub(r"^#.*$", "", body, flags=re.M)


def audit_claims_against_map(manuscript_md: str, claim_map_md: str) -> dict[str, Any]:
    """Verify claim IDs, duplicate-ID misuse, and numeric grounding against a markdown claim map."""
    claims = parse_claim_map(claim_map_md)
    body = _strip_references_and_headings(manuscript_md)

    used_ids: list[str] = []
    duplicate_ids: list[str] = []
    seen: set[str] = set()
    for grp in CLAIM_TAG_RE.findall(body):
        for cid in (x.strip() for x in grp.split(",")):
            used_ids.append(cid)
            if cid in seen and cid not in duplicate_ids:
                duplicate_ids.append(cid)
            seen.add(cid)

    missing_ids = sorted(cid for cid in seen if cid not in claims)
    unverified_ids = sorted(cid for cid in seen if cid in claims and not claims[cid]["verified"])

    map_numbers = {normalize_number_token(n) for n in extract_numeric_tokens(claim_map_md)}
    body_clean = CLAIM_TAG_RE.sub("", body)
    body_clean = re.sub(r"`[^`\n]+`", " ", body_clean)
    ungrounded_numbers = sorted(
        {
            raw
            for raw in extract_numeric_tokens(body_clean)
            if normalize_number_token(raw) not in map_numbers
        }
    )

    ok = not missing_ids and not unverified_ids and not duplicate_ids and not ungrounded_numbers
    return {
        "ok": ok,
        "claims_defined": len(claims),
        "claims_used": len(seen),
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "unverified_ids": unverified_ids,
        "ungrounded_numbers": ungrounded_numbers,
    }


def _norm_tokens(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "").lower().replace("ﬁ", "fi").replace("ﬂ", "fl")
    norm = re.sub(r"-\s*\n\s*", "", norm)
    return " ".join(re.findall(r"[a-z0-9]+", norm))


def audit_verbatim_quotes(claim_map_md: str, source_dir: Path) -> dict[str, Any]:
    """Check that every verified claim quote actually appears in archived texts under `source_dir`."""
    claims = parse_claim_map(claim_map_md)
    if not source_dir.is_dir():
        return {"ok": False, "error": f"Source directory not found: {source_dir}", "missing_quotes": []}

    corpus_parts: list[str] = []
    for p in sorted(source_dir.iterdir()):
        if p.is_file() and p.name != MANIFEST_FILENAME and p.suffix.lower() in {".md", ".txt"}:
            corpus_parts.append(_norm_tokens(p.read_text(encoding="utf-8-sig", errors="replace")))
    full_corpus = " ".join(corpus_parts)

    missing_quotes: list[dict[str, str]] = []
    checked = 0
    for cid, meta in claims.items():
        if not meta["verified"]:
            continue
        quote = meta["quote"].strip().strip('"').strip("'")
        if not quote or len(quote.split()) < 3:
            continue
        checked += 1
        fragments = [f.strip() for f in re.split(r"\.\.\.|…", quote) if len(f.strip().split()) >= 3]
        if not fragments:
            fragments = [quote]
        for frag in fragments:
            norm_frag = _norm_tokens(frag)
            if norm_frag and norm_frag not in full_corpus:
                missing_quotes.append({"id": cid, "fragment": frag[:100]})
                break

    return {"ok": len(missing_quotes) == 0, "checked_claims": checked, "missing_quotes": missing_quotes}
