import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import sys

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "papers.db")

# --- Initialize Model ---
print("Loading sentence transformer model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.")

# --- Database Functions ---

def init_db():
    """Initializes the database and creates tables if they don't exist."""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS papers (
            paper_id TEXT PRIMARY KEY,
            title TEXT,
            sections TEXT,
            keywords TEXT,
            authors TEXT,
            year INTEGER,
            URL TEXT,
            refers TEXT,
            short_summary TEXT,
            key_findings TEXT,
            impacts TEXT,
            limitations_or_unknowns TEXT,
            knowledge_gaps TEXT,
            research_questions TEXT,
            suggested_experiments_or_methods TEXT,
            data_needed TEXT,
            priority_score REAL
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            paper_id TEXT PRIMARY KEY,
            embedding BLOB,
            FOREIGN KEY(paper_id) REFERENCES papers(paper_id)
        )
        """)
        conn.commit()
    print("Database initialized successfully.")

def insert_paper(cur, paper_data):
    """Inserts a single paper and its embedding into the database."""
    try:
        paper_id = paper_data.get("paper_id")
        if not paper_id:
            print(f"⚠️ Skipping: Missing 'paper_id' for title: {paper_data.get('title','N/A')}")
            return False

        sections_dict = paper_data.get("sections", {})
        references_dict = paper_data.get("refers", {})

        cur.execute("""
        INSERT OR REPLACE INTO papers (
            paper_id, title, sections, keywords, authors, year, URL, refers,
            short_summary, key_findings, impacts, limitations_or_unknowns,
            knowledge_gaps, research_questions, suggested_experiments_or_methods,
            data_needed, priority_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            paper_id,
            paper_data.get("title"),
            json.dumps(sections_dict),
            json.dumps(paper_data.get("keywords", [])),
            json.dumps(paper_data.get("authors", [])),
            paper_data.get("year"),
            paper_data.get("URL"),
            json.dumps(references_dict),
            paper_data.get("short_summary", ""),
            json.dumps(paper_data.get("key_findings", [])),
            json.dumps(paper_data.get("impacts", [])),
            json.dumps(paper_data.get("limitations_or_unknowns", [])),
            json.dumps(paper_data.get("knowledge_gaps", [])),
            json.dumps(paper_data.get("research_questions", [])),
            json.dumps(paper_data.get("suggested_experiments_or_methods", [])),
            json.dumps(paper_data.get("data_needed", [])),
            paper_data.get("priority_score", None)
        ))

        # --- Compute Embedding ---
        text_for_embedding = " ".join(filter(None, [
            paper_data.get("title",""),
            " ".join(paper_data.get("keywords", [])),
            paper_data.get("short_summary",""),
            " ".join(paper_data.get("key_findings", []))
        ]))

        embedding = model.encode(text_for_embedding, convert_to_numpy=True)
        embedding_blob = embedding.astype(np.float32).tobytes()

        cur.execute(
            "INSERT OR REPLACE INTO embeddings (paper_id, embedding) VALUES (?, ?)",
            (paper_id, embedding_blob)
        )

        print(f"✅ Inserted paper: {paper_data.get('title')}")
        return True

    except Exception as e:
        print(f"❌ Error processing paper ID {paper_data.get('paper_id','N/A')}: {e}")
        return False

def process_directory(directory_path):
    """Processes all JSON files in a directory."""
    if not os.path.isdir(directory_path):
        print(f"Error: Directory not found '{directory_path}'")
        return

    json_files = [f for f in os.listdir(directory_path) if f.endswith(".json")]
    if not json_files:
        print(f"No JSON files found in '{directory_path}'")
        return

    print(f"Found {len(json_files)} JSON files to process.")
    successful = 0

    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        for filename in json_files:
            file_path = os.path.join(directory_path, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    paper = json.load(f)
                if insert_paper(cur, paper):
                    successful += 1
            except json.JSONDecodeError:
                print(f"⚠️ Skipping invalid JSON: {filename}")
            except Exception as e:
                print(f"❌ Error with file {filename}: {e}")
        conn.commit()

    print(f"\n--- Done ---\nInserted {successful}/{len(json_files)} papers.")

# --- Main Execution ---
if __name__ == "__main__":
    init_db()
    json_folder_path = r"database"
    process_directory(json_folder_path)
