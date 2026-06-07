# evaluator.py — IR evaluation with evolutionary distance stratification
import pytrec_eval
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple

METRICS = {"map", "recip_rank", "ndcg_cut_10",
           "ndcg_cut_100", "recall_100", "recall_1000", "P_10"}

def load_qrels(path: str) -> Dict[str, Dict[str, int]]:
    """Load TREC-format qrels into pytrec_eval dict."""
    qrels = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4:
                qid, _, did, rel = parts
                qrels.setdefault(qid, {})[did] = int(rel)
    return qrels

def build_run(ranked_results: Dict[str, List[Tuple[str, float]]]) -> Dict[str, Dict[str, float]]:
    """Convert retriever output to pytrec_eval run format."""
    return {qid: {doc_id: score for doc_id, score in results}
            for qid, results in ranked_results.items()}

def evaluate(qrels: Dict, run: Dict,
              metrics: set = METRICS) -> pd.DataFrame:
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, metrics)
    results   = evaluator.evaluate(run)
    rows = [{"qid": qid, **scores} for qid, scores in results.items()]
    return pd.DataFrame(rows)

def evaluate_by_distance(qrels: Dict, run: Dict,
                           pident_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Stratify evaluation by evolutionary distance bins.
    pident_df: DataFrame with columns ['query', 'target', 'pident']
    Returns: dict of {distance_bin: metrics_df}
    """
    bins = {
        "close":  lambda p: p >= 40,
        "medium": lambda p: 20 <= p < 40,
        "remote": lambda p: p < 20,
    }
    results = {}
    for bin_name, condition in bins.items():
        # Filter qrels to only pairs in this distance bin
        filtered_qrels = {}
        for qid, docs in qrels.items():
            q_pident = pident_df[pident_df.query == qid]
            filtered_docs = {}
            for did, rel in docs.items():
                row = q_pident[q_pident.target == did]
                if not row.empty and condition(row.iloc[0].pident):
                    filtered_docs[did] = rel
            if filtered_docs:
                filtered_qrels[qid] = filtered_docs
        if filtered_qrels:
            results[bin_name] = evaluate(filtered_qrels, run)
    return results

def summarize_results(metrics_df: pd.DataFrame) -> pd.Series:
    return metrics_df.drop(columns=["qid"]).mean().round(4)

def print_results_table(all_runs: Dict[str, Dict], qrels: Dict,
                          pident_df: pd.DataFrame = None):
    """Print LaTeX-ready results table."""
    rows = []
    dist_bins = ["close", "medium", "remote"] if pident_df is not None else ["overall"]
    for run_name, run in all_runs.items():
        row = {"System": run_name}
        metrics_df = evaluate(qrels, run)
        row.update({f"overall_{k}": v
                    for k, v in summarize_results(metrics_df).items()})
        if pident_df is not None:
            dist_results = evaluate_by_distance(qrels, run, pident_df)
            for bin_name, bin_df in dist_results.items():
                row.update({f"{bin_name}_{k}": v
                            for k, v in summarize_results(bin_df).items()})
        rows.append(row)
    df = pd.DataFrame(rows).set_index("System")
    print(df.to_latex(float_format="%.4f"))
    return df