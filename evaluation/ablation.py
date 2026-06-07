# ablation.py — Systematic ablation study runner
from typing import Dict, List
import pandas as pd
from evaluator import evaluate, build_run, load_qrels, summarize_results

ABLATION_CONFIGS = [
    {"name": "Sparse only (BM25)",    "sparse": True,  "dense": False, "rerank": False},
    {"name": "Dense only (ESM-2)",     "sparse": False, "dense": True,  "rerank": False},
    {"name": "Sparse + Dense (RRF)",   "sparse": True,  "dense": True,  "rerank": False},
    {"name": "Sparse + Dense + Rerank","sparse": True,  "dense": True,  "rerank": True},
    {"name": "Multi-vector (ColBERT)",  "sparse": False, "dense": True,
     "multi_vec": True, "rerank": False},
    {"name": "Full System",             "sparse": True,  "dense": True,
     "multi_vec": True, "rerank": True},
]

def run_ablation(queries: pd.DataFrame, corpus: pd.DataFrame,
                   qrels_path: str, retrievers: dict) -> pd.DataFrame:
    """
    Run all ablation configurations and return a summary DataFrame.
    retrievers: dict with keys 'sparse', 'dense', 'multivec', 'reranker'
    """
    qrels = load_qrels(qrels_path)
    results = []
    for cfg in ABLATION_CONFIGS:
        print(f"Running: {cfg['name']}...")
        run_results = {}
        for _, q in queries.iterrows():
            seq = q["seq"]
            if cfg.get("multi_vec"):
                hits = retrievers["multivec"].query(seq, top_k=100)
            elif cfg["sparse"] and cfg["dense"]:
                from hybrid_retriever import HybridRetriever
                hr = HybridRetriever(retrievers["sparse"], retrievers["dense"])
                hits = hr.query(seq)
            elif cfg["sparse"]:
                hits = retrievers["sparse"].query(seq)
            else:
                hits = retrievers["dense"].query(seq)
            if cfg.get("rerank"):
                corpus_map = corpus.set_index("acc").to_dict("index")
                hits = retrievers["reranker"].rerank(seq, hits[:100], corpus_map)
            run_results[q["acc"]] = hits
        run = build_run(run_results)
        metrics = summarize_results(evaluate(qrels, run))
        results.append({"System": cfg["name"], **metrics.to_dict()})
    return pd.DataFrame(results).set_index("System")