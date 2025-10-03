# llm/parse_pmc_batch.py
import argparse
import csv
import re
from pathlib import Path
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup, Tag

HEADERS = {
    "User-Agent": "SpaceBioBot/0.1 (+https://example.org; email: you@domain)"
}

SECTION_NAMES_RE = re.compile(
    r'^(abstract|introduction|materials and methods|methods|methodology|results|discussion|conclusion|conclusions|results and discussion)$',
    re.I
)

def fetch_html(url: str, timeout: int = 30) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.text

def extract_meta(soup: BeautifulSoup) -> Dict:
    meta = {}
    # Title
    title_meta = soup.find("meta", {"name": "citation_title"})
    if title_meta and title_meta.get("content"):
        meta["title"] = title_meta["content"].strip()
    else:
        t = soup.find("title")
        meta["title"] = t.text.strip() if t else None

    # Authors
    authors = []
    for a in soup.find_all("meta", {"name": "citation_author"}):
        if a.get("content"):
            authors.append(a["content"].strip())
    meta["authors"] = authors

    # Year
    year = None
    pub_meta = soup.find("meta", {"name": "citation_publication_date"}) or soup.find("meta", {"name": "citation_date"})
    if pub_meta and pub_meta.get("content"):
        m = re.search(r'(\d{4})', pub_meta["content"])
        if m:
            year = int(m.group(1))
    meta["year"] = year

    # DOI or canonical url
    doi_meta = soup.find("meta", {"name": "citation_doi"})
    if doi_meta and doi_meta.get("content"):
        meta["doi"] = doi_meta["content"].strip()
    else:
        can = soup.find("link", {"rel": "canonical"})
        meta["canonical_url"] = can["href"] if can and can.get("href") else None

    return meta

def get_abstract(soup: BeautifulSoup) -> Optional[str]:
    abs_div = soup.select_one("div.abstract, div.abstr, section.article-section.abstract")
    if abs_div:
        paras = [p.get_text(" ", strip=True) for p in abs_div.find_all(["p", "div"]) if p.get_text(strip=True)]
        if paras:
            return "\n\n".join(paras)
        return abs_div.get_text(" ", strip=True)

    meta_abs = soup.find("meta", {"name": "citation_abstract"})
    if meta_abs and meta_abs.get("content"):
        return meta_abs["content"].strip()
    return None

def extract_named_sections(soup: BeautifulSoup) -> Dict[str, str]:
    sections = {}
    possible_containers = [
        soup.select_one("div#maincontent"),
        soup.select_one("div#article"),
        soup.select_one("article"),
        soup.body
    ]
    container = next((c for c in possible_containers if c is not None), soup.body)
    if container is None:
        return sections

    current = None
    buf: List[str] = []

    for node in container.descendants:
        if isinstance(node, Tag):
            if node.name in ("h1", "h2", "h3", "h4", "h5"):
                heading_text = node.get_text(" ", strip=True)
                if SECTION_NAMES_RE.match(heading_text):
                    if current and buf:
                        sections.setdefault(current, []).append(" ".join(buf).strip())
                    buf = []
                    current = SECTION_NAMES_RE.match(heading_text).group(1).lower()
                    continue
            if node.name in ("p", "div") and node.get_text(strip=True):
                cls = " ".join(node.get("class") or [])
                if any(x in cls.lower() for x in ["ref", "references", "fig", "affiliation", "citation"]):
                    continue
                text = node.get_text(" ", strip=True)
                if current:
                    buf.append(text)
    if current and buf:
        sections.setdefault(current, []).append(" ".join(buf).strip())

    return {k: "\n\n".join(v) for k, v in sections.items()}

def pick_best(keys: Dict[str, str], prefer: List[str]) -> Optional[str]:
    for p in prefer:
        if p in keys and keys[p] and len(keys[p]) > 40:
            return keys[p]
    for k, v in keys.items():
        if v and len(v) > 80:
            return v
    return None

def build_paper_json(paper_id: str, url: str, soup: BeautifulSoup) -> Dict:
    meta = extract_meta(soup)
    sections = extract_named_sections(soup)
    abstract = get_abstract(soup) or pick_best(sections, ["abstract"])
    results = pick_best(sections, ["results", "results and discussion"])
    conclusion = pick_best(sections, ["conclusion", "conclusions", "discussion"])

    return {
        "paper_id": str(paper_id),
        "title": meta.get("title"),
        "authors": meta.get("authors", []),
        "year": meta.get("year"),
        "url": meta.get("doi") or meta.get("canonical_url") or url,
        "sections": {
            "abstract": abstract,
            "results": results,
            "conclusion": conclusion
        }
    }

def main():
    parser = argparse.ArgumentParser(description="Parse multiple PMC articles into structured CSV")
    parser.add_argument("--infile", required=True, help="Input CSV with Title,Link columns")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    infile = Path(args.infile)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    with infile.open(newline="", encoding="utf-8") as f, outp.open("w", newline="", encoding="utf-8") as outf:
        reader = csv.DictReader(f)
        writer = csv.writer(outf)
        writer.writerow(["paper_id", "title", "authors", "year", "url", "abstract", "results", "conclusion"])

        for row in reader:
            paper_id = row["Title"].strip()
            url = row["Link"].strip()
            print(f"Fetching: {paper_id} ({url})")

            try:
                html = fetch_html(url)
                soup = BeautifulSoup(html, "html.parser")
                paper = build_paper_json(paper_id, url, soup)
                authors_str = "; ".join(paper.get("authors", []))
                sections = paper.get("sections", {})
                writer.writerow([
                    paper.get("paper_id"),
                    paper.get("title"),
                    authors_str,
                    paper.get("year"),
                    paper.get("url"),
                    sections.get("abstract", ""),
                    sections.get("results", ""),
                    sections.get("conclusion", "")
                ])
            except Exception as e:
                print(f"❌ Failed to fetch {url}: {e}")

if __name__ == "__main__":
    main()
