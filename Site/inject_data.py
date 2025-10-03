import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "papers.db")

# Initialize embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# --- Create tables if not exist ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Main metadata table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS papers (
        paper_id TEXT PRIMARY KEY,
        title TEXT,
        abstract TEXT,
        sections TEXT,
        keywords TEXT,
        authors TEXT,
        year INTEGER,
        url TEXT,
        refers TEXT,
        confidence REAL
    )
    """)

    # Embeddings for semantic search
    cur.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        paper_id TEXT,
        embedding BLOB,
        FOREIGN KEY(paper_id) REFERENCES papers(paper_id)
    )
    """)

    # NEW: store file paths to original PDFs
    cur.execute("""
    CREATE TABLE IF NOT EXISTS paper_files (
        paper_id TEXT,
        pdf_path TEXT,
        FOREIGN KEY(paper_id) REFERENCES papers(paper_id)
    )
    """)

    conn.commit()
    conn.close()


# --- Insert one paper ---
def insert_paper(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        paper = json.load(f)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Insert metadata
    cur.execute("""
    INSERT OR REPLACE INTO papers
    (paper_id, title, abstract, sections, keywords, authors, year, url, refers, confidence)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        paper.get("paper_id"),
        paper.get("title"),
        paper.get("abstract"),
        json.dumps(paper.get("sections", {})),   # store dict as JSON
        json.dumps(paper.get("keywords", [])),
        json.dumps(paper.get("authors", [])),
        paper.get("year"),
        paper.get("url"),
        json.dumps(paper.get("references", [])),
        paper.get("confidence", None)
    ))

    # Compute embedding (use title + abstract + keywords)
    text_for_embedding = " ".join([
        paper.get("title", ""),
        paper.get("abstract", ""),
        " ".join(paper.get("keywords", []))
    ])
    embedding = model.encode(text_for_embedding, convert_to_numpy=True)
    embedding_blob = embedding.astype(np.float32).tobytes()

    # Insert embedding
    cur.execute("INSERT OR REPLACE INTO embeddings (paper_id, embedding) VALUES (?, ?)",
                (paper["paper_id"], embedding_blob))

    conn.commit()
    conn.close()
    print(f"✅ Inserted paper: {paper['title']}")


if __name__ == "__main__":
    init_db()
    insert_paper(r"D:\College\NASA\contest\space-biology-knowledge-engine\Site\data1.json")   # replace with your JSON file path
