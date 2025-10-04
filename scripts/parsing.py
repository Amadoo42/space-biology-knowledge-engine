#!/usr/bin/env python3
"""
csv_parse_simple.py

Simple deterministic parser for debugging.

- Reads CSV with columns Title,Link (case-insensitive)
- Processes up to --limit rows (default 10)
- Fetches each URL with requests (no JS)
- Extracts metadata (title, citation_author, publication date), abstract (meta or common selectors)
- Puts abstract into sections['abstract'] (removing leading "Abstract" label)
- Extracts other sections by headings (h1-h4)
- Writes per-paper JSON and combined JSONL
"""
from __future__ import annotations
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ftfy import fix_text

import os
from dotenv import load_dotenv
import cohere

# ---------- Config ----------
USER_AGENT = "SimpleParser/0.1"
TIMEOUT = 25
RATE_SEC = 0.2  # small pause between requests to be polite

DOI_RE = re.compile(r'(10\.\d{4,9}/[^\s"\'<>;,\)\]]+)', flags=re.IGNORECASE)
SECTION_NAMES = re.compile(
    r'^(abstract|introduction|background|methods?|materials|results|discussion|conclusion|conclusions|references)$',
    re.I
)

load_dotenv()
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
COHERE_MODEL = "command-r-08-2024"
COHERE_MAX_RETRIES = 3
COHERE_MAX_TOKENS = 180

def init_cohere_client():
    """Return a cohere.Client instance or None."""
    if not COHERE_API_KEY or not cohere:
        return None
    try:
        return cohere.Client(COHERE_API_KEY)
    except Exception:
        return None

def _extract_json_from_text(text: str):
    """Try to get JSON object from a fenced ```json``` block or first {...} block."""
    if not text:
        return None, text
    # prefer fenced block
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        cand = m.group(1)
    else:
        start = text.find("{")
        if start == -1:
            return None, text
        stack = []
        end = None
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                stack.append(i)
            elif ch == "}":
                if stack:
                    stack.pop()
                    if not stack:
                        end = i
                        break
        cand = text[start:end+1] if end else text[start:]
    cand2 = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", " ", cand)
    try:
        return json.loads(cand2), cand2
    except Exception:
        # quick repairs: remove trailing commas
        repaired = re.sub(r",\s*([\]}])", r"\1", cand2)
        try:
            return json.loads(repaired), repaired
        except Exception:
            return None, cand2

def cohere_keywords_and_summary(client, title, abstract, context_snippet=None, model=COHERE_MODEL):
    """
    Return (keywords_list, short_summary, debug_raw) or (None, None, debug_raw) on failure.
    keywords_list: list[str]
    short_summary: str
    """
    if not client:
        return None, None, "no-client"

    # prepare short prompt (keep it small to save tokens)
    pieces = []
    if title:
        pieces.append(f"TITLE: {title.strip()}")
    if abstract:
        pieces.append("ABSTRACT: " + (abstract.strip()[:3000]))
    if context_snippet:
        pieces.append("CONTEXT: " + context_snippet.strip()[:2000])
    prompt_text = (
        "You are an expert scientific summarizer. Given the TITLE and ABSTRACT (and optional CONTEXT), "
        "return a JSON object ONLY wrapped in a single ```json``` block with keys:\n"
        '  "keywords": an array of 5-12 short keywords (no stopwords, concise),\n'
        '  "short_summary": a 1-2 sentence plain English summary (<= 35 words).\n\n'
        "Return only the JSON inside a fenced ```json``` block.\n\n"
        "INPUT:\n" + "\n\n".join(pieces) + "\n"
    )

    last_raw = None
    for attempt in range(1, COHERE_MAX_RETRIES + 1):
        try:
            # Cohere chat API: use client.chat(...) per docs
            resp = client.chat(model=model, message=prompt_text, max_tokens=COHERE_MAX_TOKENS, temperature=0.0)
            raw = getattr(resp, "text", None) or str(resp)
            parsed, raw_extracted = _extract_json_from_text(raw)
            if parsed:
                kws = parsed.get("keywords") if isinstance(parsed.get("keywords"), list) else None
                summary = parsed.get("short_summary") if isinstance(parsed.get("short_summary"), str) else None
                return kws, summary, raw
            last_raw = raw
        except Exception as e:
            last_raw = f"ERROR: {e}"
        # backoff a bit
        time.sleep(0.6 * attempt)
    return None, None, last_raw or ""


# ---------- Helpers ----------
def normalize_text(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    t = str(s)
    t = fix_text(t)  # fixes mojibake like â¢ -> • etc.
    t = t.replace('\r\n', '\n').replace('\r', '\n')
    t = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]+', ' ', t)
    t = t.replace('\u2013', '-').replace('\u2014', '-').replace('\u00a0', ' ')
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n\n', t).strip()
    return t or None

def safe_filename(s: str, max_len: int = 100) -> str:
    if not s:
        return "paper"
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = s.replace('/', ' ').replace('\\', ' ')
    s = re.sub(r'[^\w\s\-\.,;()&]', '', s)
    s = re.sub(r'\s+', '_', s).strip('_')
    if len(s) > max_len:
        s = s[:max_len].rstrip('_')
    return s or "paper"

def fetch_html(url: str) -> Tuple[str, str]:
    headers = {"User-Agent": USER_AGENT}
    r = requests.get(url, headers=headers, timeout=TIMEOUT)
    r.raise_for_status()
    if not r.encoding:
        r.encoding = r.apparent_encoding or "utf-8"
    return r.text, r.url

def extract_dois(*texts: Optional[str]) -> List[str]:
    seen: List[str] = []
    for t in texts:
        if not t:
            continue
        for m in DOI_RE.findall(str(t)):
            d = m.strip().rstrip('.,;:)]')
            if d not in seen:
                seen.append(d)
    return seen

def clean_abstract_label(s: Optional[str]) -> Optional[str]:
    """Remove leading 'Abstract', 'ABSTRACT:', 'Abstract —', 'Abstract.' etc."""
    if not s:
        return None
    t = s.strip()
    # remove a leading word 'abstract' with common separators, case-insensitive
    t = re.sub(r'^\s*abstract[\s\:\-\u2014\.]*', '', t, count=1, flags=re.I)
    return normalize_text(t)


# ---------- HTML parsing ----------
def parse_html(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    meta = {}

    # title
    tag_t = soup.find("meta", {"name": "citation_title"}) or soup.find("meta", {"property": "og:title"})
    if tag_t and tag_t.get("content"):
        meta["title"] = tag_t["content"].strip()
    else:
        t = soup.find("title")
        meta["title"] = t.text.strip() if t else None

    # authors
    authors: List[str] = []
    for a in soup.find_all("meta", {"name": "citation_author"}):
        if a.get("content"):
            authors.append(a["content"].strip())
    if not authors:
        author_el = soup.select_one(".authors, .author, #authors")
        if author_el:
            raw = author_el.get_text(";", strip=True)
            authors = [p.strip() for p in re.split(r';|\band\b|,', raw) if p.strip()]
    meta["authors"] = authors

    # year
    year = None
    pub = soup.find("meta", {"name": "citation_publication_date"}) or soup.find("meta", {"name": "date"})
    if pub and pub.get("content"):
        m = re.search(r'(\d{4})', pub["content"])
        if m:
            year = int(m.group(1))
    if not year:
        m = re.search(r'([12]\d{3})', soup.get_text(" ", strip=True))
        if m:
            year = int(m.group(1))
    meta["year"] = year

    # abstract
    abstract = None
    meta_ab = soup.find("meta", {"name": "citation_abstract"})
    if meta_ab and meta_ab.get("content"):
        abstract = meta_ab["content"].strip()
    else:
        el = soup.select_one("div.abstract, section.abstract, #abstract, .abstract")
        if el:
            abstract = el.get_text(" ", strip=True)

    # sections by headings
    container = soup.select_one("article") or soup.body
    sections = {}
    if container:
        current = None
        buf: List[str] = []
        for el in container.descendants:
            if getattr(el, "name", None) and el.name in ("h1", "h2", "h3", "h4"):
                # commit previous
                if current and buf:
                    txt = " ".join(buf).strip()
                    if txt:
                        sections.setdefault(current, []).append(txt)
                buf = []
                heading = el.get_text(" ", strip=True)
                m = SECTION_NAMES.match(heading)
                if m:
                    current = m.group(1).lower()
                else:
                    # map heuristics
                    hlow = heading.lower()
                    if "introd" in hlow:
                        current = "introduction"
                    elif "method" in hlow or "material" in hlow:
                        current = "methods"
                    elif "result" in hlow:
                        current = "results"
                    elif "discuss" in hlow:
                        current = "discussion"
                    elif "conclus" in hlow:
                        current = "conclusion"
                    else:
                        current = None
                continue
            if getattr(el, "name", None) and el.name in ("p", "div", "section"):
                txt = el.get_text(" ", strip=True)
                if txt and current:
                    cls = " ".join(el.get("class") or [])
                    if not any(cc in cls.lower() for cc in ("ref", "references", "fig", "figure", "citation")):
                        buf.append(txt)
        # final commit
        if current and buf:
            txt = " ".join(buf).strip()
            if txt:
                sections.setdefault(current, []).append(txt)

    # flatten lists
    flat = {k: "\n\n".join(v) for k, v in sections.items()}
    return {"meta": meta, "abstract": abstract, "sections": flat}

# ---------- Main processing ----------
def process_row(idx: int, title_raw: str, link: str) -> dict:
    pid = f"{idx+1:03d}"
    rec = {
        "paper_id": pid,
        "title": None,
        "authors": [],
        "year": None,
        "URL": link,
        "sections": {},   # abstract will be sections['abstract']
        "full_text": None,
        "references": []
    }

    try:
        html, final = fetch_html(link)
        time.sleep(RATE_SEC)
    except Exception as e:
        rec["_error_fetch"] = str(e)
        return rec

    parsed = parse_html(html)
    meta = parsed["meta"]

    rec["title"] = normalize_text(meta.get("title") or title_raw)
    rec["authors"] = [normalize_text(a) for a in meta.get("authors", []) if a]
    rec["year"] = meta.get("year")
    rec["URL"] = final or link

    # handle abstract: clean label and put into sections['abstract'] if present
    raw_abstract = parsed.get("abstract")
    clean_abs = clean_abstract_label(raw_abstract)
    if clean_abs:
        rec["sections"]["abstract"] = clean_abs

    # copy other sections but skip any that are identical to the abstract (avoid duplication)
    for k, v in parsed.get("sections", {}).items():
        if not v:
            continue
        key = k.lower()
        # if heading is 'abstract', skip (we already handled abstract)
        if key == "abstract":
            continue
        vnorm = normalize_text(v)
        if not vnorm:
            continue
        # skip if identical to abstract content
        if "abstract" in rec["sections"] and vnorm.strip() == rec["sections"]["abstract"].strip():
            continue
        rec["sections"][key] = vnorm

    # build full_text from title + ordered sections (abstract first)
    parts: List[str] = []
    if rec["title"]:
        parts.append(rec["title"])
    section_order = ["abstract", "introduction", "methods", "results", "discussion", "conclusion"]
    # add sections in order, then any other sections
    for k in section_order:
        if k in rec["sections"]:
            parts.append(rec["sections"][k])
    for k, v in rec["sections"].items():
        if k not in section_order:
            parts.append(v)
    # dedupe preserving first occurrence
    seen = set()
    uniq_parts: List[str] = []
    for p in parts:
        key = p.strip()
        if not key:
            continue
        if key in seen:
            continue
        uniq_parts.append(p)
        seen.add(key)
    rec["full_text"] = "\n\n".join(uniq_parts).strip() or None

    # --- Cohere enrichment: keywords and short summary ---
    client = init_cohere_client()
    if client:
        # pass small context (first 1200 chars of full_text) to help generation
        context_snip = (rec["full_text"] or "")[:1200]
        kws, summ, debug_raw = cohere_keywords_and_summary(client, rec.get("title") or "", (rec.get("sections") or {}).get("abstract"), context_snip)
        if kws:
            # ensure strings and normalize
            rec["keywords"] = [normalize_text(str(k)) for k in kws if k and isinstance(k, (str,))]
        else:
            rec["keywords"] = []
            # keep debug info if needed
            rec["_cohere_debug"] = (debug_raw or "")[:1000]
        if summ:
            rec["short_summary"] = normalize_text(summ)
        else:
            # fallback: first 1-2 sentences of abstract or first 30 words of full_text
            ab = (rec.get("sections") or {}).get("abstract") or ""
            if ab:
                # split sentences naively
                sents = re.split(r'(?<=[.!?])\s+', ab)
                rec["short_summary"] = normalize_text(" ".join(sents[:2]) ) or ""
            else:
                words = (rec.get("full_text") or "").split()
                rec["short_summary"] = " ".join(words[:30]) + ("..." if len(words) > 30 else "")
    else:
        # no client: deterministic fallback (empty keywords, short summary from abstract)
        rec["keywords"] = []
        ab = (rec.get("sections") or {}).get("abstract") or ""
        if ab:
            sents = re.split(r'(?<=[.!?])\s+', ab)
            rec["short_summary"] = normalize_text(" ".join(sents[:2])) or ""
        else:
            words = (rec.get("full_text") or "").split()
            rec["short_summary"] = " ".join(words[:30]) + ("..." if len(words) > 30 else "")


    # DOIs
    dois = extract_dois(rec["URL"], rec["full_text"] or "")
    rec["references"] = [{"title": None, "doi": d} for d in dois]

    return rec

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="CSV path with Title,Link")
    p.add_argument("--out", required=True, help="combined JSONL output path")
    p.add_argument("--dir", required=True, help="output directory for per-paper JSON files")
    p.add_argument("--limit", type=int, default=10, help="how many rows to process (default 10)")
    args = p.parse_args()

    csv_path = Path(args.input)
    if not csv_path.exists():
        raise SystemExit(f"Input not found: {csv_path}")

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # read CSV (try utf-8 then latin1)
    try:
        df = pd.read_csv(csv_path, engine="python", keep_default_na=False)
    except Exception:
        df = pd.read_csv(csv_path, engine="python", encoding="latin-1", keep_default_na=False)

    cols = {c.lower(): c for c in df.columns}
    if "title" not in cols or "link" not in cols:
        raise SystemExit("CSV must contain Title and Link columns (case-insensitive)")

    total = min(len(df), args.limit)
    print(f"Processing first {total} rows sequentially (limit={args.limit})")

    with out_jsonl.open("w", encoding="utf-8") as jl:
        for idx in range(0, total):
            row = df.iloc[idx]
            title_raw = row[cols["title"]]
            link = row[cols["link"]]
            print(f"[{idx+1}/{total}] {title_raw[:80]} -> {link}")
            rec = process_row(idx, title_raw, link)
            fname = safe_filename(f"paper_{rec['paper_id']}_{rec.get('title') or 'untitled'}") + ".json"
            outp = out_dir / fname
            outp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()

    print("Done. Outputs:", out_jsonl, "per-paper dir:", out_dir)

if __name__ == "__main__":
    main()
