# llm/parse_pmc.py
import argparse
import json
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
    # Title: try meta citation_title, fallback to <title>
    title_meta = soup.find("meta", {"name": "citation_title"})
    if title_meta and title_meta.get("content"):
        meta["title"] = title_meta["content"].strip()
    else:
        t = soup.find("title")
        meta["title"] = t.text.strip() if t else None

    # Authors: multiple meta tags citation_author
    authors = []
    for a in soup.find_all("meta", {"name": "citation_author"}):
        if a.get("content"):
            authors.append(a["content"].strip())
    # fallback: look for author list in page
    if not authors:
        author_meta = soup.select_one(".fm-author .nlm-author-list, .contrib-group")
        if author_meta:
            text = author_meta.get_text(";", strip=True)
            for part in text.split(";"):
                p = part.strip()
                if p:
                    authors.append(p)
    meta["authors"] = authors

    # Year: citation_publication_date or extract from citation_publication_date or citation_date
    year = None
    pub_meta = soup.find("meta", {"name": "citation_publication_date"}) or soup.find("meta", {"name": "citation_date"})
    if pub_meta and pub_meta.get("content"):
        # formats like "2014/10/01" or "2014"
        m = re.search(r'(\d{4})', pub_meta["content"])
        if m:
            year = int(m.group(1))
    if not year:
        # fallback: search for year in page header (e.g., "2014")
        header_text = soup.get_text(" ", strip=True)
        m = re.search(r'([\(,\s])([12][0-9]{3})([\s\),])', header_text)
        if m:
            year = int(m.group(2))
    meta["year"] = year

    # DOI or canonical url
    doi_meta = soup.find("meta", {"name": "citation_doi"})
    if doi_meta and doi_meta.get("content"):
        meta["doi"] = doi_meta["content"].strip()
    else:
        # look for link rel="canonical"
        can = soup.find("link", {"rel": "canonical"})
        meta["canonical_url"] = can["href"] if can and can.get("href") else None

    return meta

def get_abstract(soup: BeautifulSoup) -> Optional[str]:
    # PMC uses <div class="abstract"> often with <p> children
    abs_div = soup.select_one("div.abstract, div.abstr, section.article-section.abstract")
    if abs_div:
        # join paragraphs
        paras = [p.get_text(" ", strip=True) for p in abs_div.find_all(["p","div"]) if p.get_text(strip=True)]
        if paras:
            return "\n\n".join(paras)
        return abs_div.get_text(" ", strip=True)

    # Try meta tag
    meta_abs = soup.find("meta", {"name": "citation_abstract"})
    if meta_abs and meta_abs.get("content"):
        return meta_abs["content"].strip()

    return None

def extract_named_sections(soup: BeautifulSoup) -> Dict[str, str]:
    """
    Walk the article body and split content by headings into canonical sections.
    Return mapping section_name -> text.
    """
    sections = {}
    # PMC article body commonly inside div#page or div#maincontent or div#article-body
    possible_containers = [
        soup.select_one("div#maincontent"),
        soup.select_one("div#article"),
        soup.select_one("div#ext-link"),
        soup.select_one("article"),
        soup.body
    ]
    container = next((c for c in possible_containers if c is not None), soup.body)

    if container is None:
        return sections

    current = None
    buf: List[str] = []

    # iterate through children in source order
    for node in container.descendants:
        if isinstance(node, Tag):
            # detect heading tags
            if node.name in ("h1", "h2", "h3", "h4", "h5"):
                heading_text = node.get_text(" ", strip=True)
                if SECTION_NAMES_RE.match(heading_text):
                    # commit previous
                    if current and buf:
                        sections.setdefault(current, []).append(" ".join(buf).strip())
                    buf = []
                    current = SECTION_NAMES_RE.match(heading_text).group(1).lower()
                    continue
            # paragraph-like content
            if node.name in ("p", "div") and node.get_text(strip=True):
                # skip nav/figures/refs by class heuristics
                cls = " ".join(node.get("class") or [])
                if any(x in cls.lower() for x in ["ref", "references", "fig", "affiliation", "citation"]):
                    continue
                text = node.get_text(" ", strip=True)
                if current:
                    buf.append(text)
    # commit last
    if current and buf:
        sections.setdefault(current, []).append(" ".join(buf).strip())

    # flatten lists
    flat = {}
    for k, v in sections.items():
        flat[k] = "\n\n".join(v) if isinstance(v, list) else v
    return flat

def pick_best(keys: Dict[str, str], prefer: List[str]) -> Optional[str]:
    for p in prefer:
        if p in keys and keys[p] and len(keys[p]) > 40:
            return keys[p]
    # fallback to any long section
    for k, v in keys.items():
        if v and len(v) > 80:
            return v
    return None

def build_paper_json(paper_id: str, url: str, soup: BeautifulSoup) -> Dict:
    meta = extract_meta(soup)
    sections = extract_named_sections(soup)
    abstract = get_abstract(soup) or pick_best(sections, ["abstract"])
    results = pick_best(sections, ["results", "results and discussion", "results and conclusions", "results and discussion"])
    conclusion = pick_best(sections, ["conclusion", "conclusions", "discussion"])

    paper = {
        "paper_id": str(paper_id),
        "title": meta.get("title"),
        "authors": meta.get("authors", []),
        "year": meta.get("year"),
        "abstract": abstract,
        "url": meta.get("doi") or meta.get("canonical_url") or url,
        "sections": {
            "abstract": abstract,
            "results": results,
            "conclusion": conclusion
        }
    }
    return paper

def main():
    parser = argparse.ArgumentParser(description="Parse PMC (or similar) article HTML into structured JSON")
    parser.add_argument("--url", required=True, help="Article URL (e.g., https://pmc.ncbi.nlm.nih.gov/articles/PMC4136787/)")
    parser.add_argument("--paper-id", required=True, help="paper_id to write into JSON")
    parser.add_argument("--out", required=True, help="output json path")
    args = parser.parse_args()

    html = fetch_html(args.url)
    soup = BeautifulSoup(html, "html.parser")
    paper = build_paper_json(args.paper_id, args.url, soup)

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(paper, indent=2, ensure_ascii=False))
    print("Wrote", outp)
    print(json.dumps(paper, indent=2, ensure_ascii=False)[:2000])  # print first chunk

if __name__ == "__main__":
    main()

