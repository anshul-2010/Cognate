# reranker.py — Learned pairwise re-ranker using evolutionary features
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Dict
from mem_features import compute_all_features

FEATURE_COLS = [
    "mem_count", "mem_total_len", "mem_max_len",
    "mem_coverage", "mem_mean_len", "domain_overlap",
    "sparse_score", "dense_score", "len_ratio"
]

class EvolutionReranker:
    def __init__(self):
        self.model  = GradientBoostingClassifier(n_estimators=200, max_depth=4)
        self.scaler = StandardScaler()
        self.fitted = False

    def _build_training_pairs(self, queries: pd.DataFrame,
                                corpus: pd.DataFrame,
                                qrels: pd.DataFrame) -> pd.DataFrame:
        """Build pairwise training data: (query, pos_doc, neg_doc) triples."""
        rows = []
        corpus_map = corpus.set_index("acc").to_dict("index")
        qrels_map  = qrels.groupby("qid")[["did", "rel"]].apply(
                         lambda g: dict(zip(g.did, g.rel))).to_dict()
        rng = np.random.default_rng(42)
        for _, q in queries.iterrows():
            qid = q["acc"]
            rels = qrels_map.get(qid, {})
            positives = [d for d, r in rels.items() if r >= 2]
            negatives  = [d for d, r in rels.items() if r == 0]
            for pos in positives[:5]:
                for neg in rng.choice(negatives, size=min(3, len(negatives)), replace=False):
                    pos_doc = corpus_map.get(pos, {})
                    neg_doc = corpus_map.get(neg, {})
                    if not pos_doc or not neg_doc: continue
                    pf = compute_all_features(q["seq"], pos_doc.get("seq",""),
                                              q.get("domains",[]), pos_doc.get("domains",[]))
                    nf = compute_all_features(q["seq"], neg_doc.get("seq",""),
                                              q.get("domains",[]), neg_doc.get("domains",[]))
                    rows.append({**{f"pos_{k}": v for k, v in pf.items()},
                                  **{f"neg_{k}": v for k, v in nf.items()}, "label": 1})
        return pd.DataFrame(rows)

    def fit(self, queries, corpus, qrels):
        pairs = self._build_training_pairs(queries, corpus, qrels)
        X = np.array([[row[f"pos_{c}"] - row[f"neg_{c}"] for c in FEATURE_COLS]
                       for _, row in pairs.iterrows()])
        y = pairs["label"].values
        X = self.scaler.fit_transform(X)
        self.model.fit(X, y)
        self.fitted = True

    def rerank(self, query_seq: str, candidates: List[Tuple[str, float]],
                corpus_map: Dict, q_domains=None) -> List[Tuple[str, float]]:
        if not self.fitted:
            raise RuntimeError("Call fit() before rerank()")
        rows = []
        for doc_id, init_score in candidates:
            doc = corpus_map.get(doc_id, {})
            f   = compute_all_features(query_seq, doc.get("seq",""),
                                       q_domains or [], doc.get("domains",[]),
                                       sparse_score=init_score, dense_score=init_score)
            rows.append((doc_id, [f[c] for c in FEATURE_COLS]))
        X = self.scaler.transform(np.array([r[1] for r in rows]))
        scores = self.model.predict_proba(X)[:, 1]
        return sorted(zip([r[0] for r in rows], scores), key=lambda x: -x[1])