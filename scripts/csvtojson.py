#!/usr/bin/env python3
"""
csv_to_json_deterministic.py
Deterministic CSV -> JSONL pipeline for the hackathon.

Usage:
  python3 csv_to_json_deterministic.py --input Data/output.csv --out outputs/papers.jsonl --dir outputs/papers --start 0

What it guarantees:
- No LLM calls, fully deterministic processing.
- Sequential paper IDs (001, 002, ...).
- Safe filenames and robust text cleaning.
- Extracts DOIs deterministically.
- Writes per-paper JSON and a combined JSONL.

Dependencies:
  pip install pandas python-dotenv

"""
import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from collections import Counter

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ------------------ Config ------------------
MIN_KEYWORD_LEN = 4
NUM_KEYWORDS = 8
STOPWORDS = {
    "about","above","after","again","against","all","am","an","and","any","are","aren't","as","at","be","because","been",
    "before","being","below","between","both","but","by","could","couldn't","did","didn't","do","does","doesn't","doing",
    "don't","down","during","each","few","for","from","further","had","hadn't","has","hasn't","have","haven't","having",
    "he","he'd","he'll","he's","her","here","here's","hers","herself","him","himself","his","how","how's","i","i'd","i'll",
    "i'm","i've","if","in","into","is","isn't","it","it's","its","itself","let's","me","more","most","mustn't","my","myself",
    "no","nor","not","of","off","on","once","only","or","other","ought","our","ours","ourselves","out","over","own","same",
    "shan't","she","she'd","she'll","she's","should","shouldn't","so","some","such","than","that","that's","the","their",
    "theirs","them","themselves","then","there","there's","these","they","they'd","they'll","they're","they've","this",
    "those","through","to","too","under","until","up","very","was","wasn't","we","we'd","we'll","we're","we've","were",
    "weren't","what","what's","when","when's","where","where's","which","while","who","who's","whom","why","why's","with",
    "won't","would","wouldn't","you","you'd","you'll","you're","you've","your","yours","yourself","yourselves"
}
# regex for a DOI (simplified, practical)
DOI_RE = re.compile(r'(10\.\d{4,9}/[^\s"\'<>;,\)]+)', flags=re.IGNORECASE)

# characters to replace as spacing
SEPARATOR_CHARS = {
    '\u2028': '\n', '\u2029': '\n', '\x85': '\n', '\r\n': '\n', '\r': '\n'
}

# ------------------ Helpers ------------------
def normalize_line_terminators_bytes(in_path: Path, out_path: Path):
    b = in_path.read_bytes()
    # replace NEL and unicode paragraph separators bytes
    b = b.replace(b'\x85', b'\n')
    b = b.replace(b'\xe2\x80\xa8', b'\n')
    b = b.replace(b'\xe2\x80\xa9', b'\n')
    out_path.write_bytes(b)

def safe_read_csv(path: Path):
    """
    Try common encodings; use pandas engine='python' to handle embedded newlines.
    Returns DataFrame.
    """
    encodings = ["utf-8", "latin-1", "cp1252"]
    last_exc = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, engine='python', encoding=enc)
            print(f"Loaded CSV with encoding {enc}, shape={df.shape}")
            return df
        except Exception as e:
            last_exc = e
            print(f"Failed to read with {enc}: {e}")
    raise RuntimeError(f"Failed to read CSV. Last error: {last_exc}")

def clean_text(s):
    """Normalize unicode, remove control chars, normalize whitespace, strip weird punctuation."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return None
    t = str(s)
    # replace common separators with newline
    for k, v in SEPARATOR_CHARS.items():
        t = t.replace(k, v)
    # normalize unicode
    t = unicodedata.normalize("NFKC", t)
    # remove control characters
    t = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', ' ', t)
    # fix common bad whitespace and hyphenation
    t = t.replace('\u2011', '-')  # non-breaking hyphen
    # collapse repeated whitespace
    t = re.sub(r'[ \t\f\v]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n\n', t)  # collapse multiple empty lines
    t = t.strip()
    if t == '':
        return None
    return t

def safe_filename(s: str, max_len=80):
    """Make a safe short filename from text."""
    if not s:
        return "paper"
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = s.replace('/', ' ').replace('\\',' ')
    # remove problematic characters, keep letters, numbers, space, _-.
    s = re.sub(r'[^\w\s\-\.,;()&]', '', s)
    s = re.sub(r'\s+', '_', s).strip('_')
    if len(s) > max_len:
        s = s[:max_len].rstrip('_')
    return s or "paper"

def extract_dois(text):
    if not text:
        return []
    found = DOI_RE.findall(text)
    # canonicalize and dedupe preserving order
    seen = set()
    out = []
    for d in found:
        d = d.strip().rstrip('.,;')
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out

def extract_keywords_from_text(text, n=NUM_KEYWORDS):
    """
    Deterministic keyword extraction:
    - lower, find words [a-z]{4,}
    - filter stopwords
    - frequency-based pick top n unique words
    """
    if not text:
        return []
    text = text.lower()
    words = re.findall(r"[a-z]{4,}", text)
    # filter stopwords
    words = [w for w in words if w not in STOPWORDS]
    if not words:
        return []
    counts = Counter(words)
    # pick top n by frequency, deterministic tie-breaker via alphabetical order
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    keywords = [w for w, _ in items][:n]
    return keywords

# ------------------ Main worker ------------------
def process_csv(input_csv, out_jsonl_path, out_dir, start_index=0):
    in_path = Path(input_csv)
    norm_path = in_path.with_suffix('.normalized.csv')
    # Normalize unusual bytes -> write normalized file
    print("Normalizing line terminators...")
    normalize_line_terminators_bytes(in_path, norm_path)

    print("Reading CSV...")
    df = safe_read_csv(norm_path)

    # Ensure columns exist; if missing fill with empty
    expected_cols = ['paper_id','title','authors','year','url','abstract','results','conclusion']
    for c in expected_cols:
        if c not in df.columns:
            df[c] = None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl_path = Path(out_jsonl_path)
    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(df)
    print(f"Total rows: {total}; starting at index {start_index}")

    # Open jsonl in append mode
    with out_jsonl_path.open("a", encoding="utf-8") as jsonl_f:
        # iterate rows deterministically
        for idx in range(start_index, total):
            row = df.iloc[idx]
            seq_id = idx + 1  # 1-based index
            paper_id = f"{seq_id:03d}"  # 001, 002, ...
            # Clean fields
            title = clean_text(row.get('title'))
            authors_raw = row.get('authors')
            # deterministic split authors: prefer semicolon, then pipe, then ' and ', else keep as single
            if pd.isna(authors_raw) or authors_raw is None:
                authors = []
            else:
                a_str = str(authors_raw).strip()
                if ';' in a_str:
                    authors = [clean_text(x) for x in a_str.split(';') if clean_text(x)]
                elif '|' in a_str:
                    authors = [clean_text(x) for x in a_str.split('|') if clean_text(x)]
                elif re.search(r'\band\b', a_str, flags=re.I):
                    authors = [clean_text(x) for x in re.split(r'\band\b', a_str, flags=re.I) if clean_text(x)]
                else:
                    # if many commas but not semicolons, keep as one entry to avoid splitting last, first
                    if a_str.count(',') > 2:
                        authors = [clean_text(a_str)]
                    else:
                        authors = [clean_text(x) for x in a_str.split(',') if clean_text(x)]

            year_val = row.get('year')
            try:
                year = int(year_val) if not pd.isna(year_val) else None
            except Exception:
                # try to extract 4-digit year
                m = re.search(r'(20\d{2}|19\d{2})', str(year_val or ''))
                year = int(m.group(1)) if m else None

            url = clean_text(row.get('url'))

            abstract = clean_text(row.get('abstract'))
            results = clean_text(row.get('results'))
            conclusion = clean_text(row.get('conclusion'))

            # Build deterministic sections mapping
            sections = {
                "introduction": abstract if abstract else None,
                "methods": None,
                "results": results if results else None,
                "discussion": None,
                "conclusion": conclusion if conclusion else None
            }

            # Build full_text deterministically by concatenating available fields
            parts = []
            for part in [title, abstract, results, conclusion]:
                if part:
                    parts.append(part)
            full_text = "\n\n".join(parts) if parts else None

            # Extract DOIs deterministically from full_text and url and results/conclusion
            doi_set = []
            for text_field in (full_text, url, results, conclusion, abstract):
                if text_field:
                    for d in extract_dois(text_field):
                        if d not in doi_set:
                            doi_set.append(d)
            references = [{"title": None, "doi": d} for d in doi_set] if doi_set else []

            # Keywords deterministic from title+abstract
            kw_text = " ".join([t for t in (title or "", abstract or "") if t])
            keywords = extract_keywords_from_text(kw_text, n=NUM_KEYWORDS)

            # Build final record
            record = {
                "paper_id": paper_id,
                "title": title,
                "authors": authors,
                "year": year,
                "url": url,
                "abstract": abstract,
                "keywords": keywords,
                "sections": sections,
                "full_text": full_text,
                "references": references
            }

            # Write per-paper file (safe filename)
            fname = safe_filename(f"paper_{paper_id}_{title or 'untitled'}", max_len=100) + ".json"
            outp = out_dir / fname
            try:
                outp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as e:
                print(f"Warning: failed to write {outp}: {e}; retrying with fallback name.")
                outp = out_dir / f"paper_{paper_id}.json"
                outp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

            # Append JSONL
            jsonl_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            jsonl_f.flush()

            # Progress
            if (idx + 1) % 25 == 0 or (idx + 1) == total:
                print(f"Processed {idx+1}/{total} (paper_id {paper_id})")
            # small pause to avoid CPU spikes
            time.sleep(0.01)

    print("All done. Outputs written to:", out_jsonl_path, "and per-paper files in", out_dir)
    return

# ------------------ CLI ------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input CSV path")
    p.add_argument("--out", required=True, help="Output JSONL path")
    p.add_argument("--dir", required=True, help="Directory to write per-paper JSON files")
    p.add_argument("--start", type=int, default=0, help="Start index (0-based) for resuming")
    args = p.parse_args()
    process_csv(args.input, args.out, args.dir, start_index=args.start)
