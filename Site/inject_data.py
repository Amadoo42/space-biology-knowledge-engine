import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import sys

# --- Configuration ---
# Set the base directory to the location of the script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Define the database path
DB_PATH = os.path.join(BASE_DIR, "papers.db")

# --- Initialize Model (do this once) ---
print("Loading sentence transformer model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.")

# --- Database Functions ---

def init_db():
    """Initializes the database and creates tables if they don't exist."""
    with sqlite3.connect(DB_PATH) as conn:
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
            short_summary TEXT,
            confidence REAL
        )
        """)
        # Table for embeddings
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
    """
    Inserts a single paper's data and its embedding into the database.
    This function expects a database cursor and the loaded JSON data.
    """
    try:
        paper_id = paper_data.get("paper_id")
        if not paper_id:
            print(f"⚠️ Skipping file: Missing 'paper_id'. Title: {paper_data.get('title', 'N/A')}")
            return False

        # Safely extract abstract (from sections if not top-level)
        abstract_text = paper_data.get("abstract")
        # The 'sections' field can be inconsistent, so we handle it carefully
        sections_dict = paper_data.get("sections", {})
        if not abstract_text and isinstance(sections_dict, dict):
            abstract_text = sections_dict.get("abstract", "")

        # Insert metadata
        cur.execute("""
        INSERT OR REPLACE INTO papers
        (paper_id, title, abstract, sections, keywords, authors, year, url, refers, short_summary, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            paper_id,
            paper_data.get("title"),
            abstract_text,
            json.dumps(sections_dict),  # Store entire sections dict as JSON string
            json.dumps(paper_data.get("keywords", [])),
            json.dumps(paper_data.get("authors", [])),
            paper_data.get("year"),
            paper_data.get("URL"),
            json.dumps(paper_data.get("refers", [])),
            paper_data.get("short_summary", ""),
            paper_data.get("confidence", None)
        ))

        # --- Compute and Insert Embedding ---
        text_for_embedding = " ".join(filter(None, [
            paper_data.get("title", ""),
            abstract_text or "",
            " ".join(paper_data.get("keywords", [])),
            paper_data.get("short_summary", "")
        ]))

        embedding = model.encode(text_for_embedding, convert_to_numpy=True)
        # Store as float32 for consistency and smaller size
        embedding_blob = embedding.astype(np.float32).tobytes()

        cur.execute(
            "INSERT OR REPLACE INTO embeddings (paper_id, embedding) VALUES (?, ?)",
            (paper_id, embedding_blob)
        )
        
        print(f"✅ Processed paper: {paper_data.get('title')}")
        return True

    except Exception as e:
        print(f"❌ Error processing paper ID {paper_data.get('paper_id', 'N/A')}: {e}")
        return False

def process_directory(directory_path):
    """
    Loops through all .json files in a directory and inserts them into the DB.
    """
    if not os.path.isdir(directory_path):
        print(f"Error: Directory not found at '{directory_path}'")
        return

    json_files = [f for f in os.listdir(directory_path) if f.endswith(".json")]
    if not json_files:
        print(f"No JSON files found in '{directory_path}'.")
        return

    print(f"Found {len(json_files)} JSON files to process.")
    
    successful_inserts = 0
    # Open connection once for all operations
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        for filename in json_files:
            file_path = os.path.join(directory_path, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    paper = json.load(f)
                if insert_paper(cur, paper):
                    successful_inserts += 1
            except json.JSONDecodeError:
                print(f"⚠️ Skipping invalid JSON file: {filename}")
            except Exception as e:
                print(f"❌ An unexpected error occurred with file {filename}: {e}")
        
        # Commit all changes at the end
        conn.commit()
    
    print(f"\n--- Processing Complete ---")
    print(f"Successfully inserted/updated {successful_inserts} of {len(json_files)} papers.")

# --- Main Execution Block ---

if __name__ == "__main__":
    # 1. Initialize the database
    init_db()

    # 2. Define the path to the folder containing your JSON files
    # PLEASE REPLACE THIS with the actual path to your folder.
    json_folder_path = r"scripts\outputs\papers_debug" 
    
    # You can also accept the path from the command line for more flexibility
    # if len(sys.argv) > 1:
    #     json_folder_path = sys.argv[1]

    # 3. Process all JSON files in that directory
    process_directory(json_folder_path)