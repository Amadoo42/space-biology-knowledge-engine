from flask import Flask, request, render_template, jsonify
import sqlite3
import os
import numpy as np
import json
from functools import lru_cache
import pickle
from typing import List, Tuple
import datetime
from collections import Counter

app = Flask(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "papers.db")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "search_cache.pkl")

# --- Global variables ---
model = None
papers = None
corpus = None
embeddings_dict = None
bm25 = None
papers_by_id = None
precomputed_features = None

# --- Lazy load sentence transformer ---
def get_model():
    global model
    if model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("Loading SentenceTransformer model...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            model = False
    return model if model is not False else None

# --- Database connection ---
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# --- Precompute paper features ---
def precompute_paper_features(papers_list):
    features = []
    for paper in papers_list:
        feat = {}
        # Keywords
        try:
            feat['keywords'] = [kw.lower() for kw in json.loads(paper.get("keywords", "[]"))]
        except:
            feat['keywords'] = []
        # Authors
        try:
            feat['authors'] = [auth.lower() for auth in json.loads(paper.get("authors", "[]"))]
        except:
            feat['authors'] = []
        # References count
        try:
            feat['refs_count'] = len(json.loads(paper.get("refers", "[]")))
        except:
            feat['refs_count'] = 0
        # Text fields
        feat['title_lower'] = (paper.get("title") or "").lower()
        feat['title_words'] = feat['title_lower'].split()
        feat['abstract_lower'] = (paper.get("abstract") or "").lower()
        # Recency
        year = paper.get("year") or 2000
        if year >= 2020: feat['recency'] = 1.0
        elif year >= 2015: feat['recency'] = 0.8
        elif year >= 2010: feat['recency'] = 0.6
        elif year >= 2005: feat['recency'] = 0.4
        else: feat['recency'] = 0.2
        # Citation score
        feat['citation_score'] = min(np.log1p(feat['refs_count']) / np.log1p(100), 1.0)
        features.append(feat)
    return features

# --- Load papers and embeddings ---
def load_papers_and_embeddings():
    global papers_by_id
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, 'rb') as f:
                cached = pickle.load(f)
                papers_by_id = {p['paper_id']: p for p in cached['papers']}
                return cached['papers'], cached['corpus'], cached['embeddings']
        except Exception as e:
            print(f"Cache load failed: {e}")

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT * FROM papers")
        rows = cur.fetchall()
        rows = [dict(row) for row in rows]  # <-- convert Row objects to dicts

        try:
            cur.execute("SELECT paper_id, embedding FROM embeddings")
            embedding_rows = cur.fetchall()
        except sqlite3.OperationalError:
            embedding_rows = []
        conn.close()

        emb_dict = {}
        for emb_row in embedding_rows:
            try:
                emb_dict[emb_row["paper_id"]] = np.frombuffer(emb_row["embedding"], dtype=np.float32)
            except:
                pass

        paper_list, corpus_list = [], []
        for paper in rows:
            try:
                sections = json.loads(paper.get("sections", "{}"))
            except:
                sections = {}
            try:
                keywords = json.loads(paper.get("keywords", "[]"))
            except:
                keywords = []
            text_blob = " ".join([
                paper.get("title", ""),
                paper.get("abstract", ""),
                " ".join(keywords),
                " ".join(sections.values())
            ])
            corpus_list.append(text_blob.lower().split())
            paper_list.append(paper)

        papers_by_id = {p['paper_id']: p for p in paper_list}

        # Save cache
        try:
            with open(CACHE_PATH, 'wb') as f:
                pickle.dump({'papers': paper_list, 'corpus': corpus_list, 'embeddings': emb_dict}, f)
        except:
            pass

        print(f"Loaded {len(paper_list)} papers with {len(emb_dict)} embeddings")
        return paper_list, corpus_list, emb_dict
    except Exception as e:
        conn.close()
        print(f"Error loading papers: {e}")
        return [], [], {}

# --- Initialize search engine ---
def initialize_search_engine():
    global papers, corpus, embeddings_dict, bm25, precomputed_features
    if papers is None:
        papers, corpus, embeddings_dict = load_papers_and_embeddings()
        precomputed_features = precompute_paper_features(papers)
        if len(corpus) > 0:
            try:
                from rank_bm25 import BM25Okapi
                bm25 = BM25Okapi(corpus)
            except:
                bm25 = None

# --- Query feature cache ---
@lru_cache(maxsize=128)
def get_query_features(query: str) -> Tuple:
    query_lower = query.lower()
    query_tokens = tuple(t for t in query_lower.split() if len(t) > 2)
    return query_lower, query_tokens, frozenset(query_tokens)

# --- Scoring papers ---
def score_papers_optimized(query: str, top_n: int = 20) -> List[Tuple]:
    initialize_search_engine()
    if not papers: return []

    query_lower, query_tokens, query_tokens_set = get_query_features(query)
    semantic_model = get_model()
    query_embedding = None
    if semantic_model:
        try:
            query_embedding = semantic_model.encode(query, convert_to_numpy=True)
        except:
            pass

    bm25_scores = np.zeros(len(papers))
    if bm25 and query_tokens:
        try:
            bm25_scores = bm25.get_scores(list(query_tokens))
            if bm25_scores.max() > 0:
                bm25_scores = np.log1p(bm25_scores)/np.log1p(bm25_scores.max())
        except:
            pass

    semantic_scores = np.zeros(len(papers))
    if query_embedding is not None and embeddings_dict:
        for i, p in enumerate(papers):
            pid = p.get("paper_id")
            if pid in embeddings_dict:
                emb = embeddings_dict[pid]
                cosine_sim = np.dot(query_embedding, emb) / (np.linalg.norm(query_embedding) * np.linalg.norm(emb))
                semantic_scores[i] = ((cosine_sim+1)/2)**1.5

    scores = []
    for i, (paper, features) in enumerate(zip(papers, precomputed_features)):
        factors = {
            "semantic": np.clip(semantic_scores[i],0,1),
            "bm25": np.clip(bm25_scores[i],0,1),
            "recency": features['recency'],
            "citation": features['citation_score']
        }

        # Keyword overlap
        if query_tokens_set and features['keywords']:
            kw_set = set(features['keywords'])
            exact = len(query_tokens_set & kw_set)
            partial = sum(0.5 for t in query_tokens_set for kw in kw_set if t in kw or kw in t)
            factors["keyword_overlap"] = min((exact*2+partial)/(len(query_tokens_set)*2),1.0)
        else:
            factors["keyword_overlap"]=0

        # Title match
        if query_tokens_set and features['title_lower']:
            if query_lower in features['title_lower']:
                factors["title_match"]=1.0
            else:
                matches=sum(1 for t in query_tokens_set if t in features['title_lower'])
                factors["title_match"]=min(matches/len(query_tokens_set),1.0)
        else: factors["title_match"]=0

        # Abstract match
        if query_tokens_set and features['abstract_lower']:
            if len(query_tokens)>1 and query_lower in features['abstract_lower']:
                factors["abstract_match"]=0.8
            else:
                matches=sum(1 for t in query_tokens_set if t in features['abstract_lower'])
                factors["abstract_match"]=min(matches/len(query_tokens_set)*0.5,1.0)
        else: factors["abstract_match"]=0

        # Author match
        factors["author_overlap"]=0
        if query_tokens_set and features['authors']:
            for a in features['authors']:
                if any(t in a for t in query_tokens_set):
                    factors["author_overlap"]=1.0
                    break

        # Final score
        weights = [0.35,0.20,0.20,0.08,0.03,0.02,0.02,0.10] if factors["semantic"]>0 else [0,0.35,0.30,0.10,0.04,0.03,0.03,0.15]
        factor_vals = [
            factors["semantic"],factors["bm25"],factors["title_match"],factors["keyword_overlap"],
            factors["abstract_match"],factors["author_overlap"],factors["recency"],factors["citation"]
        ]
        final_score = np.dot(weights,factor_vals)

        strong_signals=sum([factors["semantic"]>0.7,factors["bm25"]>0.7,factors["title_match"]>0.5,
                            factors["keyword_overlap"]>0.5,factors["abstract_match"]>0.3])
        if strong_signals>=3: final_score*=1.2
        elif strong_signals>=2: final_score*=1.1

        scores.append((np.clip(final_score,0,1),paper,factors))

    scores.sort(key=lambda x:x[0],reverse=True)
    return scores[:top_n]

# --- Paper similarity ---
def calculate_paper_similarity(p1_id,p2_id,use_semantic=True,use_citations=True,use_keywords=True,use_authors=True):
    if not papers_by_id or p1_id not in papers_by_id or p2_id not in papers_by_id:
        return {"overall":0,"error":"Papers not found"}
    p1 = papers_by_id[p1_id]
    p2 = papers_by_id[p2_id]
    sims={}
    # Semantic
    if use_semantic and embeddings_dict:
        if p1_id in embeddings_dict and p2_id in embeddings_dict:
            emb1 = embeddings_dict[p1_id]; emb2 = embeddings_dict[p2_id]
            sims["semantic"]=(np.dot(emb1,emb2)/(np.linalg.norm(emb1)*np.linalg.norm(emb2))+1)/2
        else: sims["semantic"]=0
    # Citation
    if use_citations:
        try:
            refs1=set(json.loads(p1.get("refers","[]")))
            refs2=set(json.loads(p2.get("refers","[]")))
            if refs1 or refs2:
                sims["citation"]=len(refs1&refs2)/len(refs1|refs2)
            else:
                sims["citation"]=0
        except: sims["citation"]=0
    # Keyword
    if use_keywords:
        try:
            kw1=set(kw.lower() for kw in json.loads(p1.get("keywords","[]")))
            kw2=set(kw.lower() for kw in json.loads(p2.get("keywords","[]")))
            sims["keyword"]=len(kw1&kw2)/len(kw1|kw2) if kw1|kw2 else 0
        except: sims["keyword"]=0
    # Authors
    if use_authors:
        try:
            auth1=set(a.lower() for a in json.loads(p1.get("authors","[]")))
            auth2=set(a.lower() for a in json.loads(p2.get("authors","[]")))
            sims["author"]=1.0 if auth1&auth2 else 0
        except: sims["author"]=0
    # Temporal
    y1=p1.get("year") or 2000; y2=p2.get("year") or 2000
    sims["temporal"]=max(0,1-abs(y1-y2)/10)
    weights={"semantic":0.4,"citation":0.25,"keyword":0.2,"author":0.1,"temporal":0.05}
    sims["overall"]=np.clip(sum(sims.get(k,0)*w for k,w in weights.items()),0,1)
    return sims

# --- Cached similar papers ---
@lru_cache(maxsize=1000)
def get_similar_papers(paper_id,top_n=10,min_similarity=0.3):
    if not papers_by_id or paper_id not in papers_by_id: return []
    sims=[]
    for other_id in papers_by_id:
        if other_id!=paper_id:
            s=calculate_paper_similarity(paper_id,other_id)
            if s["overall"]>=min_similarity: sims.append((other_id,s["overall"],s))
    sims.sort(key=lambda x:x[1],reverse=True)
    return sims[:top_n]

# --- Knowledge graph ---
def build_knowledge_graph(similarity_threshold=0.3):
    if not papers_by_id: initialize_search_engine()
    graph={pid:[] for pid in papers_by_id}
    paper_ids=list(papers_by_id.keys())
    for i,p1 in enumerate(paper_ids):
        for p2 in paper_ids[i+1:]:
            s=calculate_paper_similarity(p1,p2)
            if s["overall"]>=similarity_threshold:
                graph[p1].append({"paper_id":p2,"similarity":s["overall"],"details":s})
                graph[p2].append({"paper_id":p1,"similarity":s["overall"],"details":s})
    return graph

# --- Flask routes ---
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", results=None, query="", chart_data={})




@app.route("/search", methods=["GET"])
@app.route("/search", methods=["GET"])
@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    results = []
    chart_data = {}
    
    if query:
        try:
            top_results = score_papers_optimized(query, top_n=20)
            results = []
            for r in top_results:
                paper = r[1]
                authors = []
                try:
                    authors = json.loads(paper.get("authors") or "[]")
                except:
                    authors = []
                
                # Keep at most 2 authors
                authors_preview = authors[:2]
                
                # Abstract preview (first 200 chars)
                abstract = paper.get("abstract", "")
                abstract_preview = (abstract[:200] + "...") if len(abstract) > 200 else abstract
                
                results.append({
                    "title": paper.get("title", "Untitled"),
                    "paper_id": paper.get("paper_id"),
                    "score": round(r[0], 3),
                    "year": paper.get("year"),
                    "authors_preview": authors_preview,
                    "abstract_preview": abstract_preview
                })

            # ✅ Count publications per year (last 7 years)
            current_year = datetime.datetime.now().year
            years = [res["year"] for res in results if res.get("year")]
            counter = Counter(y for y in years if current_year - 7 <= y <= current_year)
            chart_data = {year: counter.get(year, 0) for year in range(current_year - 7, current_year + 1)}

        except Exception as e:
            return render_template("results.html", results=[], query=query, error=str(e))
    return render_template("results.html", results=results, query=query, chart_data=chart_data)

@app.route("/paper/<paper_id>", methods=["GET"])
def paper_detail(paper_id):
    if papers_by_id and paper_id in papers_by_id:
        paper=papers_by_id[paper_id].copy()
        paper["authors"]=json.loads(paper.get("authors","[]"))
        paper["keywords"]=json.loads(paper.get("keywords","[]"))
        paper["sections"]=json.loads(paper.get("sections","{}"))
        paper["refers"]=json.loads(paper.get("refers","[]"))
        # Structured fields
        for field in ["short_summary","key_findings","impacts","limitations_or_unknowns",
                      "knowledge_gaps","research_questions","suggested_experiments_or_methods","data_needed"]:
            try: paper[field]=json.loads(paper.get(field,""))
            except: paper[field]=paper.get(field,"")
        # Similar papers
        similar=get_similar_papers(paper_id,5)
        paper["similar_papers"]=[{"paper_id":sid,"title":papers_by_id[sid].get("title","Untitled"),
                                  "similarity":round(score,3),"details":details} for sid,score,details in similar]
        return render_template("paper.html", paper=paper)
    return "Paper not found",404

@app.route("/api/search", methods=["GET"])
def api_search():
    query=request.args.get("q","").strip()
    if not query: return jsonify({"error":"No query provided"}),400
    try:
        top_results=score_papers_optimized(query,20)
        results=[{"paper_id":r[1].get("paper_id"),
                  "title":r[1].get("title","Untitled"),
                  "year":r[1].get("year"),
                  "url":r[1].get("url"),
                  "score":round(r[0],3),
                  "abstract":r[1].get("abstract",""),
                  "authors":json.loads(r[1].get("authors","[]")),
                  "keywords":json.loads(r[1].get("keywords","[]")),
                  "factors":{k:round(v,3) for k,v in r[2].items()}} for r in top_results]
        return jsonify({"query":query,"results":results,"count":len(results)})
    except Exception as e:
        return jsonify({"error":str(e)}),500

@app.route("/api/similarity/<paper1_id>/<paper2_id>", methods=["GET"])
def api_paper_similarity(paper1_id,paper2_id):
    try: return jsonify(calculate_paper_similarity(paper1_id,paper2_id))
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/similar/<paper_id>", methods=["GET"])
def api_similar_papers(paper_id):
    top_n=request.args.get("top_n",10,type=int)
    min_sim=request.args.get("min_similarity",0.3,type=float)
    try:
        similar=get_similar_papers(paper_id,top_n,min_sim)
        results=[{"paper_id":sid,"title":papers_by_id[sid].get("title","Untitled"),
                  "year":papers_by_id[sid].get("year"),
                  "similarity":round(score,3),
                  "similarity_breakdown":{k:round(v,3) for k,v in details.items()}} for sid,score,details in similar]
        return jsonify({"paper_id":paper_id,"similar_papers":results})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/knowledge_graph", methods=["GET"])
def api_knowledge_graph():
    threshold=request.args.get("threshold",0.3,type=float)
    try:
        graph=build_knowledge_graph(threshold)
        edges=[]
        for source,targets in graph.items():
            for target in targets:
                if source<target["paper_id"]:
                    edges.append({"source":source,"target":target["paper_id"],
                                  "weight":round(target["similarity"],3)})
        return jsonify({"nodes":len(graph),"edges":len(edges),"graph":edges})
    except Exception as e:
        return jsonify({"error":str(e)}),500

if __name__=="__main__":
    print("Starting Flask app...")
    initialize_search_engine()
    app.run(debug=True, host="0.0.0.0", port=5000)
