# late_interaction.py — ColBERT-style MaxSim scoring for proteins
import torch, numpy as np, faiss
from typing import List, Tuple, Dict
from embedder import ProteinEmbedder
from segment_extractor import extract_segments

def maxsim_score(query_vecs: np.ndarray,
                  doc_vecs:   np.ndarray) -> float:
    """
    MaxSim: for each query segment vector, find the maximum cosine
    similarity to any document segment vector, then sum.
    Score(Q,P) = Σ_i  max_j  q_i ⊤ p_j
    Both inputs should be L2-normalised.
    """
    sim = query_vecs @ doc_vecs.T  # (nq, np)
    return float(sim.max(axis=1).sum())

class MultiVectorRetriever:
    """
    Each protein is indexed as a SET of segment vectors.
    Retrieval: candidate generation via segment-level ANN search,
    then exact MaxSim re-scoring of top candidates.
    """
    def __init__(self, embedder: ProteinEmbedder):
        self.embedder = embedder
        self.doc_ids: List[str] = []
        self.doc_vecs: List[np.ndarray] = []  # per-doc list of segment embs
        self._flat_index = None             # for candidate ANN search
        self._flat_to_doc: List[int] = []

    def index(self, records: List[Dict]):
        """records: list of {'acc': str, 'seq': str, 'domain_hits': list}"""
        flat_vecs = []
        for rec in records:
            segments = extract_segments(rec["seq"], rec.get("domain_hits", []))
            seqs = [seg.seq for seg in segments]
            embs = self.embedder.embed(seqs).astype(np.float32)
            faiss.normalize_L2(embs)
            doc_idx = len(self.doc_ids)
            self.doc_ids.append(rec["acc"])
            self.doc_vecs.append(embs)
            for _ in embs:
                self._flat_to_doc.append(doc_idx)
                flat_vecs.append(embs)
        all_vecs = np.concatenate(flat_vecs, axis=0)
        dim = all_vecs.shape[1]
        self._flat_index = faiss.IndexFlatIP(dim)
        self._flat_index.add(all_vecs)

    def query(self, seq: str, domain_hits=None,
               n_candidates: int = 200,
               top_k: int = 100) -> List[Tuple[str, float]]:
        # Step 1: embed query segments
        segments = extract_segments(seq, domain_hits or [])
        q_embs = self.embedder.embed([s.seq for s in segments]).astype(np.float32)
        faiss.normalize_L2(q_embs)
        # Step 2: ANN candidate generation
        _, idxs = self._flat_index.search(q_embs, n_candidates)
        candidate_docs = set(self._flat_to_doc[i] for row in idxs for i in row if i >= 0)
        # Step 3: exact MaxSim re-scoring
        scored = [(self.doc_ids[d], maxsim_score(q_embs, self.doc_vecs[d]))
                  for d in candidate_docs]
        return sorted(scored, key=lambda x: -x[1])[:top_k]