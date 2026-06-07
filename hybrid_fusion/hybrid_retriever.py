# hybrid_retriever.py — Hybrid sparse+dense retrieval with tunable fusion
from typing import List, Tuple, Dict
import numpy as np

def min_max_normalize(scores: List[Tuple[str, float]]) -> Dict[str, float]:
    if not scores: return {}
    vals = np.array([s for _, s in scores])
    lo, hi = vals.min(), vals.max()
    if hi == lo: return {doc_id: 1.0 for doc_id, _ in scores}
    return {doc_id: float((s - lo) / (hi - lo)) for doc_id, s in scores}

def reciprocal_rank_fusion(
        sparse: List[Tuple[str, float]],
        dense:  List[Tuple[str, float]],
        k: int = 60) -> List[Tuple[str, float]]:
    """
    RRF: score(d) = Σ 1/(k + rank(d))
    Rank-based — robust to score scale mismatches.
    k=60 is the standard setting from Cormack et al. (2009).
    """
    rrf: Dict[str, float] = {}
    for rank, (doc_id, _) in enumerate(sparse, 1):
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (k + rank)
    for rank, (doc_id, _) in enumerate(dense, 1):
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(rrf.items(), key=lambda x: -x[1])

def linear_fusion(
        sparse: List[Tuple[str, float]],
        dense:  List[Tuple[str, float]],
        alpha: float = 0.5) -> List[Tuple[str, float]]:
    """
    Linear combination after min-max normalisation.
    score = alpha * sparse + (1-alpha) * dense
    """
    s_norm = min_max_normalize(sparse)
    d_norm = min_max_normalize(dense)
    all_ids = set(s_norm) | set(d_norm)
    combined = {doc_id: alpha * s_norm.get(doc_id, 0.0)
                          + (1 - alpha) * d_norm.get(doc_id, 0.0)
                for doc_id in all_ids}
    return sorted(combined.items(), key=lambda x: -x[1])

class HybridRetriever:
    def __init__(self, sparse, dense, alpha: float = 0.5,
                 method: str = "rrf"):
        self.sparse = sparse
        self.dense  = dense
        self.alpha  = alpha
        self.method = method

    def query(self, seq: str, domains=None,
               top_k: int = 1000) -> List[Tuple[str, float]]:
        s_res = self.sparse.query(seq, domains, top_k=top_k)
        d_res = self.dense.query(seq, top_k=top_k)
        if self.method == "rrf":
            fused = reciprocal_rank_fusion(s_res, d_res)
        elif self.method == "linear":
            fused = linear_fusion(s_res, d_res, self.alpha)
        else:
            raise ValueError(f"Unknown fusion method: {self.method}")
        return fused[:top_k]

def tune_alpha(hybrid: HybridRetriever, queries, qrels,
               eval_fn, alphas=np.arange(0.1, 1.0, 0.1)) -> float:
    """Grid search alpha on a validation set. eval_fn returns a scalar score."""
    best_alpha, best_score = 0.5, -1.0
    for a in alphas:
        hybrid.alpha = a; hybrid.method = "linear"
        score = eval_fn(hybrid, queries, qrels)
        print(f"alpha={a:.1f}  score={score:.4f}")
        if score > best_score:
            best_score, best_alpha = score, a
    hybrid.alpha = best_alpha
    return best_alpha