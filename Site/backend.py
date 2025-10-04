from flask import Flask, request, render_template, jsonify, redirect, url_for
import sqlite3
import os
import numpy as np
import json
from functools import lru_cache
import pickle
from typing import Dict, List, Tuple, Optional
import cohere
from dotenv import load_dotenv


# Load API key from .env
load_dotenv()

api_key = os.getenv("CO_API_KEY")

# Check for API key and initialize Cohere client
co = None
if api_key:
    try:
        co = cohere.Client(api_key)
    except Exception as e:
        print(f"Error initializing Cohere client: {e}")
else:
    print("CO_API_KEY not found in .env. Stance detection will be disabled.")

def stance_detection(paragraph1: str, paragraph2: str) -> dict:
    """
    Detects stance of paragraph2 with respect to paragraph1 using Cohere.
    Returns a dictionary with stance label and explanation.
    """
    if not co:
        return {
            "stance": "DISABLED",
            "explanation": "Cohere API client is not initialized. Check CO_API_KEY in .env."
        }
        
    prompt = f"""
    You are a research assistant.
    Determine the stance of Paragraph 2 with respect to Paragraph 1.
    Only classify as one of: "agree", "disagree", or "neutral".
    Then explain briefly why.

    Paragraph 1: {paragraph1}

    Paragraph 2: {paragraph2}
    """

    resp = co.chat(
        model="command-r-08-2024",
        message=prompt,
        temperature=0.2,
    )

    # Basic cleanup and parsing
    text = resp.text.strip()
    lines = text.split('\n')
    stance_line = lines[0].strip() if lines else "Neutral"
    
    # Simple logic to isolate the stance label
    if stance_line.lower().startswith(("agree", "disagree", "neutral")):
        stance_label = stance_line.split(':')[0].strip()
    else:
        stance_label = stance_line

    return {
        "stance": stance_label,
        "explanation": text
    }

app = Flask(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "papers.db")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "search_cache.pkl")

# Global variables - will be loaded lazily
model = None
papers = None
corpus = None
embeddings_dict = None
bm25 = None
papers_by_id = None  # Quick lookup dictionary

# Precomputed features for optimization
precomputed_features = None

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
            model = False
    return model if model is not False else None

# --- Database connection ---
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# --- Utility Function for Abstract ---
def get_abstract_by_id(paper_id: str) -> Optional[str]:
    """Retrieves the abstract of a paper by its ID."""
    if papers_by_id and paper_id in papers_by_id:
        return papers_by_id[paper_id].get("abstract")
    return None

# --- Precompute paper features for faster scoring ---
def precompute_paper_features(papers_list):
    """Precompute features that don't change with queries"""
    features = []
    
    for paper in papers_list:
        feat = {}
        
        # Parse JSONs once
        try:
            feat['keywords'] = [kw.lower() for kw in json.loads(paper.get("keywords") or "[]")]
        except:
            feat['keywords'] = []
        
        try:
            feat['authors'] = [auth.lower() for auth in json.loads(paper.get("authors") or "[]")]
        except:
            feat['authors'] = []
        
        try:
            feat['refs_count'] = len(json.loads(paper.get("refers") or "[]"))
        except:
            feat['refs_count'] = 0
        
        # Preprocess text fields
        feat['title_lower'] = (paper.get("title") or "").lower()
        feat['title_words'] = feat['title_lower'].split()
        feat['abstract_lower'] = (paper.get("abstract") or "").lower()
        
        # Recency score
        year = paper.get("year") or 2000
        if year >= 2020:
            feat['recency'] = 1.0
        elif year >= 2015:
            feat['recency'] = 0.8
        elif year >= 2010:
            feat['recency'] = 0.6
        elif year >= 2005:
            feat['recency'] = 0.4
        else:
            feat['recency'] = 0.2
        
        # Citation score (precomputed)
        feat['citation_score'] = min(np.log1p(feat['refs_count']) / np.log1p(100), 1.0)
        
        features.append(feat)
    
    return features

# --- Load all papers and embeddings into memory ---
def load_papers_and_embeddings():
    """Load papers, corpus, and embeddings from database with caching"""
    global papers_by_id
    
    # Try to load from cache first
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, 'rb') as f:
                cached_data = pickle.load(f)
                print("Loaded data from cache")
                papers_by_id = {p['paper_id']: p for p in cached_data['papers']}
                return cached_data['papers'], cached_data['corpus'], cached_data['embeddings']
        except Exception as e:
            print(f"Cache load failed: {e}")
    
    conn = get_db_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("SELECT * FROM papers")
        rows = cur.fetchall()
        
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
        corpus_list = []
        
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
            
            corpus_list.append(text_blob.lower().split())
            paper_list.append(paper_dict)
        
        # Create lookup dictionary
        papers_by_id = {p['paper_id']: p for p in paper_list}
        
        # Save to cache
        try:
            with open(CACHE_PATH, 'wb') as f:
                pickle.dump({
                    'papers': paper_list,
                    'corpus': corpus_list,
                    'embeddings': emb_dict
                }, f)
                print("Data cached successfully")
        except Exception as e:
            print(f"Cache save failed: {e}")
        
        print(f"Loaded {len(paper_list)} papers with {len(emb_dict)} embeddings")
        return paper_list, corpus_list, emb_dict
        
    except Exception as e:
        print(f"Error loading papers: {e}")
        conn.close()
        return [], [], {}

def initialize_search_engine():
    """Initialize BM25 and load all data"""
    global papers, corpus, embeddings_dict, bm25, precomputed_features
    
    if papers is None:
        papers, corpus, embeddings_dict = load_papers_and_embeddings()
        
        # Precompute features
        precomputed_features = precompute_paper_features(papers)
        
        if len(corpus) > 0:
            try:
                from rank_bm25 import BM25Okapi
                bm25 = BM25Okapi(corpus)
                print("BM25 index created successfully")
            except Exception as e:
                print(f"Error creating BM25 index: {e}")
                bm25 = None

# --- Optimized scoring function ---
@lru_cache(maxsize=128)
def get_query_features(query: str) -> Tuple:
    """Cache query processing results"""
    query_lower = query.lower()
    query_tokens = tuple(token for token in query_lower.split() if len(token) > 2)
    return query_lower, query_tokens, frozenset(query_tokens)

def score_papers_optimized(query: str, top_n: int = 20) -> List[Tuple]:
    """Optimized scoring function with vectorized operations"""
    initialize_search_engine()
    
    if not papers:
        return []
    
    # Get cached query features
    query_lower, query_tokens, query_tokens_set = get_query_features(query)
    
    # Get semantic embeddings
    semantic_model = get_model()
    query_embedding = None
    if semantic_model:
        try:
            query_embedding = semantic_model.encode(query, convert_to_numpy=True)
        except Exception as e:
            print(f"Error encoding query: {e}")

    # Get BM25 scores (vectorized)
    bm25_scores = np.zeros(len(papers))
    if bm25 and query_tokens:
        try:
            bm25_scores = bm25.get_scores(list(query_tokens))
            if bm25_scores.max() > 0:
                bm25_scores = np.log1p(bm25_scores) / np.log1p(bm25_scores.max())
        except Exception as e:
            print(f"Error calculating BM25 scores: {e}")

    # Vectorized semantic similarity calculation
    semantic_scores = np.zeros(len(papers))
    if query_embedding is not None and embeddings_dict:
        # Batch process all embeddings
        paper_ids = [p.get("paper_id") for p in papers]
        for i, paper_id in enumerate(paper_ids):
            if paper_id in embeddings_dict:
                try:
                    emb = embeddings_dict[paper_id]
                    # Cosine similarity
                    cosine_sim = np.dot(query_embedding, emb) / (np.linalg.norm(query_embedding) * np.linalg.norm(emb))
                    semantic_scores[i] = ((cosine_sim + 1) / 2) ** 1.5
                except:
                    pass

    # Score all papers
    scores = []
    for i, (paper, features) in enumerate(zip(papers, precomputed_features)):
        # Use precomputed features
        factors = {
            "semantic": np.clip(semantic_scores[i], 0, 1),
            "bm25": np.clip(bm25_scores[i], 0, 1),
            "recency": features['recency'],
            "citation": features['citation_score']
        }
        
        # Fast keyword matching using set operations
        if query_tokens_set and features['keywords']:
            keyword_set = set(features['keywords'])
            exact_matches = len(query_tokens_set & keyword_set)
            partial_matches = sum(0.5 for token in query_tokens_set 
                                for kw in keyword_set 
                                if token in kw or kw in token)
            factors["keyword_overlap"] = min((exact_matches * 2 + partial_matches) / (len(query_tokens_set) * 2), 1.0)
        else:
            factors["keyword_overlap"] = 0
        
        # Fast title matching
        if query_tokens_set and features['title_lower']:
            if query_lower in features['title_lower']:
                factors["title_match"] = 1.0
            else:
                matches = sum(1 for token in query_tokens_set if token in features['title_lower'])
                factors["title_match"] = min(matches / len(query_tokens_set), 1.0)
        else:
            factors["title_match"] = 0
        
        # Fast abstract matching
        if query_tokens_set and features['abstract_lower']:
            if len(query_tokens) > 1 and query_lower in features['abstract_lower']:
                factors["abstract_match"] = 0.8
            else:
                matches = sum(1 for token in query_tokens_set if token in features['abstract_lower'])
                factors["abstract_match"] = min(matches / len(query_tokens_set) * 0.5, 1.0)
        else:
            factors["abstract_match"] = 0
        
        # Author matching
        factors["author_overlap"] = 0
        if query_tokens_set and features['authors']:
            for author in features['authors']:
                if any(token in author for token in query_tokens_set):
                    factors["author_overlap"] = 1.0
                    break
        
        # Calculate final score
        if factors["semantic"] > 0:
            weights = [0.35, 0.20, 0.20, 0.10, 0.08, 0.02, 0.03, 0.02]
        else:
            weights = [0, 0.35, 0.30, 0.15, 0.10, 0.03, 0.04, 0.03]
        
        factor_values = [
            factors["semantic"], factors["bm25"], factors["title_match"],
            factors["keyword_overlap"], factors["abstract_match"],
            factors["author_overlap"], factors["recency"], factors["citation"]
        ]
        
        final_score = np.dot(weights, factor_values)
        
        # Ensemble boost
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
        
        final_score = np.clip(final_score, 0, 1)
        scores.append((final_score, paper, factors))
    
    # Use numpy for efficient sorting
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_n]

# --- Paper-to-Paper Similarity for Knowledge Graph ---
def calculate_paper_similarity(paper1_id: str, paper2_id: str, 
                              use_semantic: bool = True,
                              use_citations: bool = True,
                              use_keywords: bool = True,
                              use_authors: bool = True) -> Dict[str, float]:
    """
    Calculate similarity between two papers for knowledge graph construction.
    Returns a dictionary with similarity scores and overall similarity.
    """
    if not papers_by_id or paper1_id not in papers_by_id or paper2_id not in papers_by_id:
        return {"overall": 0, "error": "Papers not found"}
    
    p1 = papers_by_id[paper1_id]
    p2 = papers_by_id[paper2_id]
    
    similarities = {}
    
    # Semantic similarity using embeddings
    if use_semantic and embeddings_dict:
        if paper1_id in embeddings_dict and paper2_id in embeddings_dict:
            emb1 = embeddings_dict[paper1_id]
            emb2 = embeddings_dict[paper2_id]
            cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            similarities["semantic"] = (cosine_sim + 1) / 2  # Normalize to [0, 1]
        else:
            similarities["semantic"] = 0
    
    # Citation overlap (Jaccard similarity)
    if use_citations:
        try:
            refs1 = set(json.loads(p1.get("refers") or "[]"))
            refs2 = set(json.loads(p2.get("refers") or "[]"))
            if refs1 or refs2:
                intersection = len(refs1 & refs2)
                union = len(refs1 | refs2)
                similarities["citation"] = intersection / union if union > 0 else 0
            else:
                similarities["citation"] = 0
        except:
            similarities["citation"] = 0
    
    # Keyword overlap
    if use_keywords:
        try:
            kw1 = set(kw.lower() for kw in json.loads(p1.get("keywords") or "[]"))
            kw2 = set(kw.lower() for kw in json.loads(p2.get("keywords") or "[]"))
            if kw1 or kw2:
                intersection = len(kw1 & kw2)
                union = len(kw1 | kw2)
                similarities["keyword"] = intersection / union if union > 0 else 0
            else:
                similarities["keyword"] = 0
        except:
            similarities["keyword"] = 0
    
    # Author overlap
    if use_authors:
        try:
            auth1 = set(auth.lower() for auth in json.loads(p1.get("authors") or "[]"))
            auth2 = set(auth.lower() for auth in json.loads(p2.get("authors") or "[]"))
            if auth1 & auth2:  # Any common authors
                similarities["author"] = 1.0
            else:
                similarities["author"] = 0
        except:
            similarities["author"] = 0
    
    # Year proximity (papers published close in time are more similar)
    year1 = p1.get("year") or 2000
    year2 = p2.get("year") or 2000
    year_diff = abs(year1 - year2)
    similarities["temporal"] = max(0, 1 - year_diff / 10)  # Linear decay over 10 years
    
    # Calculate weighted overall similarity
    weights = {
        "semantic": 0.4,
        "citation": 0.25,
        "keyword": 0.2,
        "author": 0.1,
        "temporal": 0.05
    }
    
    overall = sum(similarities.get(key, 0) * weight 
                 for key, weight in weights.items())
    
    similarities["overall"] = np.clip(overall, 0, 1)
    
    return similarities

@lru_cache(maxsize=1000)
def get_similar_papers(paper_id: str, top_n: int = 10, 
                       min_similarity: float = 0.3) -> List[Tuple[str, float, Dict]]:
    """
    Find the most similar papers to a given paper.
    Returns list of (paper_id, similarity_score, similarity_details)
    Cached for performance.
    """
    if not papers_by_id or paper_id not in papers_by_id:
        return []
    
    similarities = []
    
    for other_id in papers_by_id:
        if other_id != paper_id:
            sim_details = calculate_paper_similarity(paper_id, other_id)
            if sim_details["overall"] >= min_similarity:
                similarities.append((other_id, sim_details["overall"], sim_details))
    
    # Sort by similarity
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:top_n]

def build_knowledge_graph(similarity_threshold: float = 0.3) -> Dict:
    """
    Build a knowledge graph of paper relationships.
    Returns adjacency list representation.
    """
    if not papers_by_id:
        initialize_search_engine()
    
    graph = {paper_id: [] for paper_id in papers_by_id}
    
    # Calculate pairwise similarities (only upper triangle to avoid duplicates)
    paper_ids = list(papers_by_id.keys())
    total_pairs = len(paper_ids) * (len(paper_ids) - 1) // 2
    processed = 0
    
    for i, p1_id in enumerate(paper_ids):
        for p2_id in paper_ids[i+1:]:
            sim = calculate_paper_similarity(p1_id, p2_id)
            if sim["overall"] >= similarity_threshold:
                # Add bidirectional edge with similarity score
                graph[p1_id].append({"paper_id": p2_id, "similarity": sim["overall"], "details": sim})
                graph[p2_id].append({"paper_id": p1_id, "similarity": sim["overall"], "details": sim})
            
            processed += 1
            if processed % 1000 == 0:
                print(f"Processed {processed}/{total_pairs} paper pairs")
    
    return graph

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
            top_results = score_papers_optimized(query, top_n=20)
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
    if papers_by_id and paper_id in papers_by_id:
        paper = papers_by_id[paper_id].copy()
        # Parse JSON fields
        paper["authors"] = json.loads(paper.get("authors") or "[]")
        paper["keywords"] = json.loads(paper.get("keywords") or "[]")
        paper["sections"] = json.loads(paper.get("sections") or "{}")
        paper["refers"] = json.loads(paper.get("refers") or "[]")
        
        # Get similar papers
        similar = get_similar_papers(paper_id, top_n=5)
        paper["similar_papers"] = [
            {
                "paper_id": sid,
                "title": papers_by_id[sid].get("title", "Untitled"),
                "similarity": round(score, 3),
                "details": details
            }
            for sid, score, details in similar
        ]
        
        return render_template("paper.html", paper=paper)
    else:
        return "Paper not found", 404

# --- NEW COMPARISON ROUTES ---

@app.route("/compare/<paper1_id>", methods=["GET"])
def compare_selection(paper1_id):
    """
    Step 1: Displays a page allowing the user to search for a second paper (paper2).
    """
    initialize_search_engine()

    if not papers_by_id or paper1_id not in papers_by_id:
        return "First paper not found", 404

    paper1_title = papers_by_id[paper1_id].get("title", "Untitled Paper 1")
    
    # We pass paper1_id to the template so it can be used in subsequent requests
    return render_template("compare_selection.html", 
                           paper1_id=paper1_id, 
                           paper1_title=paper1_title)

@app.route("/search_compare/<paper1_id>", methods=["GET"])
def search_compare_api(paper1_id):
    """
    Step 2: API endpoint to search for the second paper from the selection page.
    Returns JSON results.
    """
    query = request.args.get("q", "").strip()

    if not query:
        return jsonify({"results": []})
    
    try:
        # Use existing scoring function
        top_results = score_papers_optimized(query, top_n=10)
        results = [{
            "paper_id": r[1].get("paper_id"),
            "title": r[1].get("title", "Untitled"),
            "year": r[1].get("year"),
            "abstract": r[1].get("abstract", "")[:200] + "..." # Snippet for display
        } for r in top_results if r[1].get("paper_id") != paper1_id] # Exclude paper1

        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/compare_results/<paper1_id>/<paper2_id>", methods=["GET"])
def compare_results(paper1_id, paper2_id):
    """
    Step 3: Fetches both papers, runs stance_detection, and displays the result.
    """
    initialize_search_engine()

    p1 = papers_by_id.get(paper1_id)
    p2 = papers_by_id.get(paper2_id)

    if not p1 or not p2:
        return "One or both papers not found", 404

    abstract1 = get_abstract_by_id(paper1_id)
    abstract2 = get_abstract_by_id(paper2_id)
    
    if not abstract1 or not abstract2:
        return "One or both papers are missing an abstract for comparison", 500

    try:
        # Run the LLM tool
        stance_result = stance_detection(abstract1, abstract2)
    except Exception as e:
        # Fallback if LLM call fails
        stance_result = {
            "stance": "ERROR",
            "explanation": f"Failed to run stance detection: {e}"
        }

    # Prepare data for rendering
    data = {
        "paper1_id": paper1_id,
        "paper2_id": paper2_id,
        "paper1": {
            "title": p1.get("title"), 
            "abstract": abstract1
        },
        "paper2": {
            "title": p2.get("title"), 
            "abstract": abstract2
        },
        "stance": stance_result
    }

    return render_template("compare_results.html", data=data)

# --- END NEW COMPARISON ROUTES ---


@app.route("/api/search", methods=["GET"])
def api_search():
    """API endpoint for JSON responses"""
    query = request.args.get("q", "").strip()
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    try:
        top_results = score_papers_optimized(query, top_n=20)
        results = [{
            "paper_id": r[1].get("paper_id"),
            "title": r[1].get("title", "Untitled"),
            "year": r[1].get("year"),
            "url": r[1].get("url"),
            "score": round(r[0], 3),
            "abstract": r[1].get("abstract", ""),
            "authors": json.loads(r[1].get("authors") or "[]"),
            "keywords": json.loads(r[1].get("keywords") or "[]"),
            "factors": {k: round(v, 3) for k, v in r[2].items()}
        } for r in top_results]
        
        return jsonify({"query": query, "results": results, "count": len(results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/similarity/<paper1_id>/<paper2_id>", methods=["GET"])
def api_paper_similarity(paper1_id, paper2_id):
    """API endpoint for paper-to-paper similarity"""
    try:
        similarity = calculate_paper_similarity(paper1_id, paper2_id)
        return jsonify(similarity)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/similar/<paper_id>", methods=["GET"])
def api_similar_papers(paper_id):
    """API endpoint for finding similar papers"""
    top_n = request.args.get("top_n", 10, type=int)
    min_similarity = request.args.get("min_similarity", 0.3, type=float)
    
    try:
        similar = get_similar_papers(paper_id, top_n=top_n, min_similarity=min_similarity)
        results = [
            {
                "paper_id": sid,
                "title": papers_by_id[sid].get("title", "Untitled"),
                "year": papers_by_id[sid].get("year"),
                "similarity": round(score, 3),
                "similarity_breakdown": {k: round(v, 3) for k, v in details.items()}
            }
            for sid, score, details in similar
        ]
        return jsonify({"paper_id": paper_id, "similar_papers": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/knowledge_graph", methods=["GET"])
def api_knowledge_graph():
    """API endpoint for knowledge graph generation"""
    threshold = request.args.get("threshold", 0.3, type=float)
    
    try:
        graph = build_knowledge_graph(similarity_threshold=threshold)
        # Convert to a more compact format for transmission
        edges = []
        for source, targets in graph.items():
            for target in targets:
                if source < target["paper_id"]:  # Avoid duplicate edges
                    edges.append({
                        "source": source,
                        "target": target["paper_id"],
                        "weight": round(target["similarity"], 3)
                    })
        
        return jsonify({
            "nodes": len(graph),
            "edges": len(edges),
            "graph": edges
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("Starting Flask application...")
    print("Initializing search engine...")
    initialize_search_engine()
    app.run(debug=True, host="0.0.0.0", port=5000)