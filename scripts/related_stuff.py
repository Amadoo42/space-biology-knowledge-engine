#!/usr/bin/env python3
"""
precompute_neighbors_from_dir.py

Load one JSON per paper from a directory, compute/load embeddings, compute exact top-k neighbors,
and write neighbors.json, metadata.json, embeddings.npy, paper_index.json.

Usage examples:
  # Compute embeddings from text (sentence-transformers required)
  python precompute_neighbors_from_dir.py --dir ./papers_json --k 10

  # Use an already-created embeddings.npy (must match file order or use --order-file)
  python precompute_neighbors_from_dir.py --dir ./papers_json --embeddings embeddings.npy --k 10

  # If each json already contains "embedding": [ ... ] vectors
  python precompute_neighbors_from_dir.py --dir ./papers_json --k 10

  # With MMR rerank for diversity
  python precompute_neighbors_from_dir.py --dir ./papers_json --k 10 --mmr --candidate 50 --lambda 0.7
"""
import argparse
import json
import os
from pathlib import Path
from typing import List, Dict
import numpy as np
from tqdm import tqdm

# optional imports
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

def load_json_files(dirpath: str) -> List[Dict]:
    p = Path(dirpath)
    files = sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() == '.json'])
    if not files:
        raise RuntimeError(f"No .json files found in {dirpath}")
    records = []
    for f in files:
        with open(f, 'r', encoding='utf8') as fh:
            rec = json.load(fh)
            # keep filename so we have deterministic ordering reference
            rec['_source_file'] = f.name
            records.append(rec)
    return records

def ensure_paper_ids(records: List[Dict]):
    for i, r in enumerate(records):
        if 'paper_id' not in r or r.get('paper_id') is None or str(r.get('paper_id')).strip()=="":
            r['paper_id'] = f'paper_{i}'
    return records

def extract_per_file_embeddings(records: List[Dict]):
    vecs = []
    for r in records:
        emb = r.get('embedding', None)
        if emb is None:
            return None
        vecs.append(np.asarray(emb, dtype=np.float32))
    # stack and check consistent shape
    arr = np.vstack(vecs)
    return arr

def load_embeddings_npy(path: str):
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError("embeddings.npy must be 2D (N,D)")
    return arr.astype(np.float32)

def compute_section_weighted_embeddings(records: List[Dict],
                                        model_name: str,
                                        sections: List[str],
                                        weights: Dict[str, float],
                                        batch_size: int = 64):
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers not installed. Install with `pip install sentence-transformers`")
    model = SentenceTransformer(model_name)
    N = len(records)
    # detect output dim by encoding a short sample
    sample_text = (records[0].get(sections[0], "") if sections else "")
    sample_vec = model.encode(sample_text[:8192])
    D = len(sample_vec)
    vectors = np.zeros((N, D), dtype=np.float32)

    def encode_texts(texts):
        return model.encode(texts, batch_size=min(32, len(texts)), show_progress_bar=False)

    for start in tqdm(range(0, N, batch_size), desc="embedding"):
        end = min(N, start + batch_size)
        chunk = records[start:end]
        combined = np.zeros((end-start, D), dtype=np.float32)
        for sec in sections:
            texts = [(r.get(sec, "") or "")[:10000] for r in chunk]
            if all(t == "" for t in texts):  # skip if empty
                continue
            sec_vecs = encode_texts(texts)
            sec_vecs = np.asarray(sec_vecs, dtype=np.float32)
            combined += float(weights.get(sec, 1.0)) * sec_vecs
        # normalize chunk
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms==0] = 1.0
        combined = combined / norms
        vectors[start:end] = combined
    return vectors

def normalize_rows(X, eps=1e-12):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms==0] = 1.0
    return X / (norms + eps)

def exact_topk(E: np.ndarray, k: int):
    # E assumed normalized
    S = E.dot(E.T)
    N = S.shape[0]
    neigh_idx = []
    neigh_scores = []
    for i in range(N):
        row = S[i].copy()
        row[i] = -np.inf
        if k < N-1:
            topk = np.argpartition(-row, range(k))[:k]
            topk_sorted = topk[np.argsort(-row[topk])]
        else:
            topk_sorted = np.argsort(-row)
        neigh_idx.append(topk_sorted.tolist())
        neigh_scores.append(row[topk_sorted].tolist())
    return neigh_idx, neigh_scores

def mmr(query_vec, candidate_vecs, candidate_ids, top_k=10, lambda_param=0.7):
    selected = []
    selected_ids = []
    sims_to_query = candidate_vecs.dot(query_vec)
    available = list(range(candidate_vecs.shape[0]))
    while len(selected) < top_k and available:
        scores = []
        for i in available:
            sim_q = sims_to_query[i]
            sim_sel = 0.0
            if selected:
                sim_sel = max([candidate_vecs[i].dot(candidate_vecs[j]) for j in selected])
            scores.append(lambda_param * sim_q - (1 - lambda_param) * sim_sel)
        best_rel = int(np.argmax(scores))
        best = available[best_rel]
        selected.append(best)
        selected_ids.append(candidate_ids[best])
        available.remove(best)
    return selected_ids

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True, help='directory containing one .json per paper')
    p.add_argument('--embeddings', required=False, help='optional precomputed embeddings.npy (N,D)')
    p.add_argument('--k', type=int, default=10, help='top-k neighbors to output')
    p.add_argument('--model', default='all-mpnet-base-v2', help='sentence-transformers model (if computing embeddings)')
    p.add_argument('--sections', default='abstract,introduction,methods,results,conclusion,discussion', help='comma-separated sections to use')
    p.add_argument('--weights', default='results:2,abstract:1', help="comma-separated weights like 'results:2,methods:0.5'")
    p.add_argument('--mmr', action='store_true', help='apply MMR reranking for diversity (runs on candidate set)')
    p.add_argument('--candidate', type=int, default=50, help='candidate size before MMR (only used with --mmr)')
    p.add_argument('--out', default='neighbors.json', help='output neighbors JSON file')
    args = p.parse_args()

    records = load_json_files(args.dir)
    records = ensure_paper_ids(records)
    N = len(records)
    print(f"Loaded {N} JSON files from {args.dir}")

    # Try three embedding sources, in order:
    # 1) per-file "embedding" field inside each json
    # 2) user-supplied embeddings.npy via --embeddings
    # 3) compute embeddings via sentence-transformers
    emb = extract_per_file_embeddings(records)
    if emb is not None:
        print("Using embeddings found inside JSON files (field 'embedding').")
        embeddings = emb
    elif args.embeddings and os.path.exists(args.embeddings):
        print("Loading embeddings from", args.embeddings)
        embeddings = load_embeddings_npy(args.embeddings)
        if embeddings.shape[0] != N:
            raise RuntimeError(f"embeddings rows ({embeddings.shape[0]}) != number of json files ({N}). Ensure order matches.")
    else:
        # compute embeddings from text sections
        if SentenceTransformer is None:
            raise RuntimeError("No embeddings found and sentence-transformers not installed. Install it or provide --embeddings.")
        sections = [s.strip() for s in args.sections.split(',') if s.strip()]
        weights = {}
        for kv in args.weights.split(','):
            if ':' in kv:
                ksec, v = kv.split(':',1)
                try:
                    weights[ksec.strip()] = float(v)
                except:
                    pass
        # ensure sections exist as keys in records — if not, compute on `abstract` fallback
        any_section_present = any(sections[0] in r and r.get(sections[0],'') for r in records)
        if not any_section_present and 'abstract' not in sections:
            print("Warning: configured section keys not found; falling back to 'abstract' for embedding.")
            sections = ['abstract']
        print("Computing section-weighted embeddings with model", args.model)
        embeddings = compute_section_weighted_embeddings(records, args.model, sections, weights, batch_size=64)

    # Save embeddings.npy and metadata and paper_index
    embeddings = embeddings.astype(np.float32)
    np.save('embeddings.npy', embeddings)
    metadata = []
    paper_ids = []
    for r in records:
        # minimal metadata; store filename too for traceability
        metadata.append({
            'paper_id': r.get('paper_id',''),
            'title': r.get('title',''),
            'authors': r.get('authors',''),
            'year': r.get('year',''),
            'URL': r.get('URL',''),
            'source_file': r.get('_source_file','')
        })
        paper_ids.append(r.get('paper_id',''))
    with open('metadata.json','w',encoding='utf8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    paper_index = {pid: idx for idx, pid in enumerate(paper_ids)}
    with open('paper_index.json','w',encoding='utf8') as f:
        json.dump(paper_index, f, ensure_ascii=False, indent=2)
    print("Wrote embeddings.npy, metadata.json, paper_index.json")

    # compute exact similarities
    embeddings = normalize_rows(embeddings)
    if args.mmr:
        # compute candidate_count neighbors first
        cand = max(args.candidate, args.k)
        neigh_idx, neigh_scores = exact_topk(embeddings, k=cand)
        neighbors = {}
        for i in range(N):
            cand_ids = [paper_ids[j] for j in neigh_idx[i]]
            cand_vecs = embeddings[neigh_idx[i], :]
            selected_ids = mmr(embeddings[i], cand_vecs, cand_ids, top_k=args.k, lambda_param=0.7)
            # gather scores
            out = []
            for sid in selected_ids:
                j = paper_ids.index(sid)
                out.append({'paper_id': sid, 'score': float(embeddings[i].dot(embeddings[j]))})
            neighbors[paper_ids[i]] = out
    else:
        neigh_idx, neigh_scores = exact_topk(embeddings, k=args.k)
        neighbors = {}
        for i in range(N):
            ids = [paper_ids[j] for j in neigh_idx[i]]
            scores = [float(s) for s in neigh_scores[i]]
            neighbors[paper_ids[i]] = [{'paper_id': pid, 'score': sc} for pid, sc in zip(ids, scores)]

    with open(args.out, 'w', encoding='utf8') as f:
        json.dump(neighbors, f, ensure_ascii=False, indent=2)
    print(f"Wrote neighbors to {args.out} (top-{args.k} per paper).")

if __name__ == '__main__':
    main()
