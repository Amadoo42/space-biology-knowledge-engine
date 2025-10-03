from flask import Flask, request, render_template, jsonify
import sqlite3
import os
import numpy as np
import json

app = Flask(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "papers.db")

# Global variables - will be loaded lazily
model = None
papers = None
corpus = None
embeddings_dict = None
bm25 = None

def get_model():
    """Lazy load the sentence transformer model"""
    global model
    if model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("Loading SentenceTransformer model...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Semantic search will be disabled. Only BM25 and keyword matching will be used.")
            model = False  # Mark as failed to avoid retrying
    return model if model is not False else None

# --- Database connection ---
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# --- Load all papers and embeddings into memory ---
def load_papers_and_embeddings():
    """Load papers, corpus, and embeddings from database"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("SELECT * FROM papers")
        rows = cur.fetchall()
        
        # Load all embeddings at once
        try:
            cur.execute("SELECT paper_id, embedding FROM embeddings")
            embedding_rows = cur.fetchall()
        except sqlite3.OperationalError:
            print("Embeddings table not found or empty")
            embedding_rows = []
        
        conn.close()

        # Create embedding lookup
        emb_dict = {}
        for emb_row in embedding_rows:
            try:
                emb_dict[emb_row["paper_id"]] = np.frombuffer(emb_row["embedding"], dtype=np.float32)
            except Exception as e:
                print(f"Error loading embedding for paper {emb_row['paper_id']}: {e}")

        paper_list = []
        corpus_list = []  # text for BM25
        
        for row in rows:
            paper_dict = dict(row)
            
            # Build text corpus for BM25
            try:
                sections = json.loads(row["sections"]) if row["sections"] else {}
            except:
                sections = {}
            
            try:
                keywords = json.loads(row["keywords"] or "[]")
            except:
                keywords = []
            
            text_blob = " ".join([
                row["title"] or "",
                row["abstract"] or "",
                " ".join(keywords),
                " ".join(sections.values())
            ])
            
            corpus_list.append(text_blob.lower().split())  # tokenized for BM25
            paper_list.append(paper_dict)
        
        print(f"Loaded {len(paper_list)} papers with {len(emb_dict)} embeddings")
        return paper_list, corpus_list, emb_dict
        
    except Exception as e:
        print(f"Error loading papers: {e}")
        conn.close()
        return [], [], {}

def initialize_search_engine():
    """Initialize BM25 and load all data"""
    global papers, corpus, embeddings_dict, bm25
    
    if papers is None:
        papers, corpus, embeddings_dict = load_papers_and_embeddings()
        
        if len(corpus) > 0:
            try:
                from rank_bm25 import BM25Okapi
                bm25 = BM25Okapi(corpus)
                print("BM25 index created successfully")
            except Exception as e:
                print(f"Error creating BM25 index: {e}")
                bm25 = None

# --- Scoring function ---
def score_papers(query, top_n=20):
    """Score papers based on multiple factors with improved relevance"""
    initialize_search_engine()
    
    if not papers:
        return []
    
    query_lower = query.lower()
    query_tokens = [token for token in query_lower.split() if len(token) > 2]  # Filter short words
    query_tokens_set = set(query_tokens)
    
    # Get semantic model (may be None if failed to load)
    semantic_model = get_model()
    query_embedding = None
    if semantic_model:
        try:
            query_embedding = semantic_model.encode(query, convert_to_numpy=True)
        except Exception as e:
            print(f"Error encoding query: {e}")

    # Get BM25 scores for all papers
    bm25_scores = None
    if bm25:
        try:
            bm25_scores = bm25.get_scores(query_tokens)
            # Normalize BM25 scores using logarithmic scaling for better distribution
            if len(bm25_scores) > 0:
                max_bm25 = max(bm25_scores)
                if max_bm25 > 0:
                    # Use log scaling to prevent BM25 from dominating
                    bm25_scores = np.log1p(bm25_scores) / np.log1p(max_bm25)
                else:
                    bm25_scores = np.zeros(len(bm25_scores))
        except Exception as e:
            print(f"Error calculating BM25 scores: {e}")

    scored = []
    for i, paper in enumerate(papers):
        factors = {}
        
        # Semantic similarity (if available)
        semantic_sim = 0
        if query_embedding is not None:
            paper_id = paper.get("paper_id")
            if paper_id and paper_id in embeddings_dict:
                try:
                    emb = embeddings_dict[paper_id]
                    norm_query = np.linalg.norm(query_embedding)
                    norm_emb = np.linalg.norm(emb)
                    if norm_query > 0 and norm_emb > 0:
                        # Cosine similarity - will be in range [-1, 1]
                        cosine_sim = float(np.dot(query_embedding, emb) / (norm_query * norm_emb))
                        # Convert to range [0, 1] using (sim + 1) / 2
                        semantic_sim = (cosine_sim + 1) / 2
                        # Apply power scaling to emphasize high matches
                        semantic_sim = semantic_sim ** 1.5
                except Exception as e:
                    print(f"Error calculating semantic similarity: {e}")
        factors["semantic"] = max(0, min(1, semantic_sim))  # Ensure [0, 1]

        # BM25 (if available)
        bm25_score = 0
        if bm25_scores is not None and i < len(bm25_scores):
            bm25_score = float(bm25_scores[i])
        factors["bm25"] = max(0, min(1, bm25_score))  # Ensure [0, 1]

        # Enhanced keyword overlap with partial matching
        keyword_score = 0
        try:
            paper_keywords = json.loads(paper.get("keywords") or "[]")
            if paper_keywords and query_tokens_set:
                paper_keywords_lower = [kw.lower() for kw in paper_keywords]
                
                # Exact matches
                exact_matches = sum(1 for kw in paper_keywords_lower if kw in query_lower)
                # Partial matches (query token in keyword or keyword in query token)
                partial_matches = 0
                for token in query_tokens_set:
                    for kw in paper_keywords_lower:
                        if token in kw or kw in token:
                            partial_matches += 0.5
                            break
                
                keyword_score = (exact_matches * 2 + partial_matches) / max(len(query_tokens_set) * 2, 1)
        except Exception as e:
            keyword_score = 0
        factors["keyword_overlap"] = max(0, min(1, keyword_score))  # Ensure [0, 1]

        # Enhanced title match with position weighting
        title = (paper.get("title") or "").lower()
        title_score = 0
        try:
            if title and query_tokens_set:
                # Check for exact phrase match in title
                if query_lower in title:
                    title_score = 1.0
                else:
                    # Count individual word matches
                    title_words = title.split()
                    matches = 0
                    for token in query_tokens_set:
                        if token in title:
                            matches += 1
                            # Bonus if word appears early in title
                            for idx, word in enumerate(title_words):
                                if token in word:
                                    position_bonus = 1.0 - (idx / max(len(title_words), 1)) * 0.3
                                    matches += position_bonus * 0.5
                                    break
                    
                    title_score = matches / max(len(query_tokens_set), 1)
        except Exception as e:
            title_score = 0
        factors["title_match"] = max(0, min(1, title_score))  # Ensure [0, 1]

        # Abstract match
        abstract_score = 0
        try:
            abstract = (paper.get("abstract") or "").lower()
            if abstract and query_tokens_set:
                abstract_matches = sum(1 for token in query_tokens_set if token in abstract)
                # Check for phrase proximity
                if len(query_tokens) > 1 and query_lower in abstract:
                    abstract_score = 0.8
                else:
                    abstract_score = (abstract_matches / max(len(query_tokens_set), 1)) * 0.5
        except Exception as e:
            abstract_score = 0
        factors["abstract_match"] = max(0, min(1, abstract_score))  # Ensure [0, 1]

        # Author overlap
        author_score = 0
        try:
            paper_authors = json.loads(paper.get("authors") or "[]")
            if paper_authors and query_tokens_set:
                paper_authors_lower = [auth.lower() for auth in paper_authors]
                for author in paper_authors_lower:
                    for token in query_tokens_set:
                        if token in author:
                            author_score = 1.0
                            break
                    if author_score > 0:
                        break
        except Exception as e:
            author_score = 0
        factors["author_overlap"] = max(0, min(1, author_score))  # Ensure [0, 1]

        # Recency factor with non-linear scaling
        year = paper.get("year") or 2000
        if year >= 2020:
            recency = 1.0
        elif year >= 2015:
            recency = 0.8
        elif year >= 2010:
            recency = 0.6
        elif year >= 2005:
            recency = 0.4
        else:
            recency = 0.2
        factors["recency"] = max(0, min(1, recency))  # Ensure [0, 1]

        # Citation boost
        citation_score = 0
        try:
            refs = len(json.loads(paper.get("refers") or "[]"))
            # Logarithmic scaling for citations
            citation_score = np.log1p(refs) / np.log1p(100)
        except Exception as e:
            citation_score = 0
        factors["citation"] = max(0, min(1, citation_score))  # Ensure [0, 1]

        # Dynamic weighted sum based on what signals are strong
        if semantic_sim > 0:
            # With semantic search available
            final_score = (
                0.35 * factors["semantic"] +
                0.20 * factors["bm25"] +
                0.20 * factors["title_match"] +
                0.10 * factors["keyword_overlap"] +
                0.08 * factors["abstract_match"] +
                0.02 * factors["author_overlap"] +
                0.03 * factors["recency"] +
                0.02 * factors["citation"]
            )
        else:
            # Fallback weights when no semantic search
            final_score = (
                0.35 * factors["bm25"] +
                0.30 * factors["title_match"] +
                0.15 * factors["keyword_overlap"] +
                0.10 * factors["abstract_match"] +
                0.03 * factors["author_overlap"] +
                0.04 * factors["recency"] +
                0.03 * factors["citation"]
            )
        
        # Boost score if multiple signals agree (ensemble effect)
        strong_signals = sum([
            factors["semantic"] > 0.7,
            factors["bm25"] > 0.7,
            factors["title_match"] > 0.5,
            factors["keyword_overlap"] > 0.5,
            factors["abstract_match"] > 0.3
        ])
        
        if strong_signals >= 3:
            final_score *= 1.2
        elif strong_signals >= 2:
            final_score *= 1.1
        
        # Final clamp to ensure score is in [0, 1]
        final_score = max(0, min(1, final_score))

        scored.append((final_score, paper, factors))

    # Sort and take top-N
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_n]
# --- Routes ---
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", results=None, query="")

@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    results = []
    
    if query:
        try:
            top_results = score_papers(query, top_n=20)
            results = [{
                "title": r[1].get("title", "Untitled"),
                "paper_id": r[1].get("paper_id"),
                "score": round(r[0], 3)
            } for r in top_results]
        except Exception as e:
            print(f"Error during search: {e}")
            return render_template("index.html", results=[], query=query, error=str(e))
    
    return render_template("index.html", results=results, query=query)

@app.route("/paper/<paper_id>", methods=["GET"])
def paper_detail(paper_id):
    """Display detailed information for a specific paper"""
    conn = get_db_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,))
        row = cur.fetchone()
        conn.close()
        
        if row:
            paper = dict(row)
            # Parse JSON fields
            paper["authors"] = json.loads(paper.get("authors") or "[]")
            paper["keywords"] = json.loads(paper.get("keywords") or "[]")
            paper["sections"] = json.loads(paper.get("sections") or "{}")
            paper["refers"] = json.loads(paper.get("refers") or "[]")
            
            return render_template("paper.html", paper=paper)
        else:
            return "Paper not found", 404
    except Exception as e:
        print(f"Error loading paper: {e}")
        conn.close()
        return f"Error loading paper: {e}", 500

@app.route("/api/search", methods=["GET"])
def api_search():
    """API endpoint for JSON responses"""
    query = request.args.get("q", "").strip()
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    try:
        top_results = score_papers(query, top_n=20)
        results = [{
            "title": r[1].get("title", "Untitled"),
            "year": r[1].get("year"),
            "url": r[1].get("url"),
            "score": round(r[0], 3),
            "abstract": r[1].get("abstract", ""),
            "authors": json.loads(r[1].get("authors") or "[]"),
            "keywords": json.loads(r[1].get("keywords") or "[]"),
            "factors": r[2]
        } for r in top_results]
        
        return jsonify({"query": query, "results": results, "count": len(results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Flask application...")
    print("Initializing search engine...")
    initialize_search_engine()
    app.run(debug=True, host="0.0.0.0", port=5000)