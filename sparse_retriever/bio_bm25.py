# bio_bm25.py — Evolution-aware BM25 with biological IDF weighting
import math, pickle
from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from kmer_tokenizer import ProteinTokenizer

class BioAwareBM25:
    """
    BM25 variant where IDF is weighted by family/superfamily frequency
    rather than raw document frequency. Rare biological features
    (e.g., kinase motifs present in only a few families) receive
    higher weight than generic k-mers shared across all proteins.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 motif_boost: float = 3.0, domain_boost: float = 5.0):
        self.k1 = k1
        self.b  = b
        self.motif_boost  = motif_boost   # extra weight for motif tokens
        self.domain_boost = domain_boost  # extra weight for domain tokens
        self.tokenizer = ProteinTokenizer()
        self._index: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        self._doc_len: List[int] = []
        self._doc_ids: List[str] = []
        self._family_freq: Dict[str, int] = defaultdict(int)  # token → num families
        self._n_docs = 0
        self._avgdl = 0.0

    def _bio_idf(self, term: str) -> float:
        """
        Evolution-aware IDF.
        For domain/motif tokens: penalise by family frequency (not doc freq).
        For k-mers: standard BM25 IDF.
        """
        df = self._family_freq.get(term, 0)
        if df == 0: return 0.0
        idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1)
        if term.startswith("motif_"):  return idf * self.motif_boost
        if term.startswith("domain_"): return idf * self.domain_boost
        return idf

    def index(self, df: pd.DataFrame):
        """Build index from a DataFrame with 'acc', 'seq', 'family_id', 'clan_id' columns."""
        domains_col = df.get("domains", [None]*len(df))
        token_docs = self.tokenizer.batch_tokenize(df["seq"].tolist(), domains_col)
        self._doc_ids = df["acc"].tolist()
        self._n_docs  = len(df)
        # Compute per-family term presence for bio-IDF
        family_term_sets: Dict[str, set] = defaultdict(set)
        for i, (tokens, fam) in enumerate(zip(token_docs, df["family_id"])):
            self._doc_len.append(len(tokens))
            for t in set(tokens):
                family_term_sets[fam].add(t)
        for fam, terms in family_term_sets.items():
            for t in terms:
                self._family_freq[t] += 1
        self._avgdl = np.mean(self._doc_len)
        # Build postings
        for doc_i, tokens in enumerate(token_docs):
            tf_map: Dict[str, int] = defaultdict(int)
            for t in tokens: tf_map[t] += 1
            for t, tf in tf_map.items():
                self._index[t].append((doc_i, tf))

    def query(self, seq: str, domains: List[str] = None,
               top_k: int = 500) -> List[Tuple[str, float]]:
        tokens = self.tokenizer.tokenize(seq, domains)
        scores = np.zeros(self._n_docs)
        for term in set(tokens):
            idf = self._bio_idf(term)
            if idf == 0: continue
            for doc_i, tf in self._index.get(term, []):
                dl = self._doc_len[doc_i]
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                scores[doc_i] += idf * num / den
        top_ids = np.argsort(scores)[::-1][:top_k]
        return [(self._doc_ids[i], float(scores[i])) for i in top_ids if scores[i] > 0]

    def save(self, path: str):
        with open(path, "wb") as f: pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: str) -> "BioAwareBM25":
        obj = cls()
        with open(path, "rb") as f: obj.__dict__.update(pickle.load(f))
        return obj

if __name__ == "__main__":
    df = pd.read_parquet("data/splits/train.parquet")
    bm25 = BioAwareBM25()
    bm25.index(df)
    bm25.save("models/bio_bm25.pkl")
    print("BM25 index saved.")