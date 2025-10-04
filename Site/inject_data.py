# inject_data.py  (updated)
import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import sys
import argparse

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "papers.db")

# --- Initialize Model ---
print("Loading sentence transformer model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.")

EXPECTED_PAPERS_SCHEMA = {
    "paper_id": "TEXT PRIMARY KEY",
    "title": "TEXT",
    "sections": "TEXT",
    "keywords": "TEXT",
    "authors": "TEXT",
    "year": "INTEGER",
    "URL": "TEXT",
    "refers": "TEXT",
    "short_summary": "TEXT",
    "key_findings": "TEXT",
    "impacts": "TEXT",
    "limitations_or_unknowns": "TEXT",
    "knowledge_gaps": "TEXT",
    "research_questions": "TEXT",
    "suggested_experiments_or_methods": "TEXT",
    "data_needed": "TEXT",
    "priority_score": "REAL",
    "related_papers": "TEXT"   # <<-- new column
}

def table_columns(conn, table_name):
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table_name})")
    return [row[1] for row in cur.fetchall()]

def add_column_alter(conn, table_name, column_name, column_def):
    cur = conn.cursor()
    try:
        sql = f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}"
        cur.execute(sql)
        conn.commit()
        print(f"ALTER TABLE success: added column '{column_name}'")
        return True
    except sqlite3.OperationalError as e:
        print(f"ALTER TABLE failed for '{column_name}': {e}")
        return False

def rebuild_table_with_new_schema(conn, table_name):
    """
    Fallback: create a new table with the expected schema, copy existing columns,
    drop old table and rename new table.
    """
    cur = conn.cursor()
    print("Attempting fallback: rebuilding table with new schema...")

    # 1) create new table 'papers_new' with full expected schema
    cols_defs = ",\n    ".join([f"{col} {typ}" for col, typ in EXPECTED_PAPERS_SCHEMA.items()])
    create_sql = f"CREATE TABLE IF NOT EXISTS {table_name}_new (\n    {cols_defs}\n)"
    cur.execute(create_sql)

    # 2) copy existing data (for columns that already exist)
    existing_cols = table_columns(conn, table_name)
    cols_to_copy = [c for c in EXPECTED_PAPERS_SCHEMA.keys() if c in existing_cols]
    if not cols_to_copy:
        # nothing to copy - table empty or schema unknown; leave new table empty
        print("No overlapping columns found; new table created but nothing to copy.")
    else:
        src_cols = ",".join(cols_to_copy)
        dst_cols = ",".join(cols_to_copy)
        copy_sql = f"INSERT INTO {table_name}_new ({dst_cols}) SELECT {src_cols} FROM {table_name}"
        cur.execute(copy_sql)

    # 3) drop old table and rename new
    cur.execute(f"DROP TABLE {table_name}")
    cur.execute(f"ALTER TABLE {table_name}_new RENAME TO {table_name}")
    conn.commit()
    print("Fallback rebuild complete — table replaced with new schema.")

def ensure_related_papers_column(conn):
    """Ensure related_papers exists; try ALTER TABLE first, then fallback if necessary."""
    cols = table_columns(conn, "papers")
    if "related_papers" in cols:
        print("Column 'related_papers' already exists.")
        return

    print("Column 'related_papers' missing. Attempting to add it...")
    success = add_column_alter(conn, "papers", "related_papers", "TEXT")
    if success:
        return

    # ALTER TABLE failed; fallback to rebuild
    rebuild_table_with_new_schema(conn, "papers")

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
            -- related_papers will be added/migrated if missing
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

        # ensure column exists (migrate if needed)
        ensure_related_papers_column(conn)

    print("Database initialized/migrated successfully.")

def insert_paper(cur, paper_data):
    """Inserts a single paper and its embedding into the database."""
    try:
        paper_id = paper_data.get("paper_id")
        if not paper_id:
            print(f"⚠️ Skipping: Missing 'paper_id' for title: {paper_data.get('title','N/A')}")
            return False

        sections_dict = paper_data.get("sections", {})
        references_dict = paper_data.get("refers", {}) or paper_data.get("references", {})

        related_papers = paper_data.get("related_papers", None)
        related_papers_json = json.dumps(related_papers) if related_papers is not None else None

        cur.execute("""
        INSERT OR REPLACE INTO papers (
            paper_id, title, sections, keywords, authors, year, URL, refers,
            short_summary, key_findings, impacts, limitations_or_unknowns,
            knowledge_gaps, research_questions, suggested_experiments_or_methods,
            data_needed, priority_score, related_papers
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            paper_data.get("priority_score", None),
            related_papers_json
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

        print(f"✅ Inserted paper: {paper_data.get('title')} (ID {paper_id})")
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
        # ensure migration in this connection too (safe)
        ensure_related_papers_column(conn)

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inject paper JSONs into papers.db")
    parser.add_argument("--migrate-only", action="store_true", help="Only run DB migration (add related_papers) and exit.")
    parser.add_argument("json_dir", nargs="?", default=r"../scripts/outputs/paper_merged", help="Directory with paper JSON files")
    args = parser.parse_args()

    init_db()  # creates tables and ensures migration

    if args.migrate_only:
        print("Migration completed (migrate-only). Exiting.")
        sys.exit(0)

    process_directory(args.json_dir)
