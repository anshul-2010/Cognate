# bio_bm25.py — disk-backed version, no MemoryError
import math, pickle, sqlite3, os
from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from kmer_tokenizer import ProteinTokenizer
from tqdm import tqdm

class BioAwareBM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 motif_boost: float = 3.0, domain_boost: float = 5.0,
                 index_dir: str = "models/bm25_index"):
        self.k1           = k1
        self.b            = b
        self.motif_boost  = motif_boost
        self.domain_boost = domain_boost
        self.index_dir    = index_dir
        self.tokenizer    = ProteinTokenizer()
        self._doc_len:    List[int] = []
        self._doc_ids:    List[str] = []
        self._family_freq: Dict[str, int] = defaultdict(int)
        self._n_docs  = 0
        self._avgdl   = 0.0
        self._db_path = os.path.join(index_dir, "postings.db")
        self._conn    = None   # opened on demand

    # ── SQLite helpers ────────────────────────────────────────────────────

    def _open_db(self, write: bool = False):
        os.makedirs(self.index_dir, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        if write:
            # Large cache + temp store in memory speeds up bulk inserts
            self._conn.execute("PRAGMA cache_size=-512000")   # 512 MB
            self._conn.execute("PRAGMA temp_store=MEMORY")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS postings (
                    term     TEXT NOT NULL,
                    doc_i    INTEGER NOT NULL,
                    tf       INTEGER NOT NULL
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_term ON postings(term)")
            self._conn.commit()

    def _flush_postings(self, postings: List[Tuple[str, int, int]]):
        """Bulk-insert a list of (term, doc_i, tf) into SQLite."""
        self._conn.executemany(
            "INSERT INTO postings VALUES (?,?,?)", postings)
        self._conn.commit()

    # ── Indexing ──────────────────────────────────────────────────────────

    def index(self, df: pd.DataFrame, chunk_size: int = 5000):
        print(f"Indexing {len(df):,} sequences → {self._db_path}")
        self._n_docs = len(df)
        self._open_db(write=True)

        for chunk_start in tqdm(range(0, len(df), chunk_size),
                                desc="Indexing chunks"):
            chunk = df.iloc[chunk_start : chunk_start + chunk_size]
            domains_col = [None] * len(chunk)

            token_docs = self.tokenizer.batch_tokenize(
                chunk["seq"].tolist(), domains_col)

            self._doc_ids.extend(chunk["acc"].tolist())
            self._doc_len.extend(len(t) for t in token_docs)

            postings_batch: List[Tuple[str, int, int]] = []
            chunk_family_terms: Dict[str, set] = defaultdict(set)

            for local_i, (tokens, fam) in enumerate(
                    zip(token_docs, chunk["family_id"])):
                global_i = chunk_start + local_i

                # family-level term presence (for bio-IDF)
                for t in set(tokens):
                    chunk_family_terms[fam].add(t)

                # term frequency per document
                tf_map: Dict[str, int] = defaultdict(int)
                for t in tokens:
                    tf_map[t] += 1

                for t, tf in tf_map.items():
                    postings_batch.append((t, global_i, tf))

            # update family frequency counter
            for fam, terms in chunk_family_terms.items():
                for t in terms:
                    self._family_freq[t] += 1

            # write postings to disk — frees RAM immediately
            self._flush_postings(postings_batch)
            del postings_batch, chunk_family_terms

        self._avgdl = float(np.mean(self._doc_len))
        print(f"Indexing complete. avgdl={self._avgdl:.1f}, "
              f"unique terms={len(self._family_freq):,}")

    # ── IDF ───────────────────────────────────────────────────────────────

    def _bio_idf(self, term: str) -> float:
        df = self._family_freq.get(term, 0)
        if df == 0:
            return 0.0
        idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1)
        if term.startswith("motif_"):   return idf * self.motif_boost
        if term.startswith("domain_"):  return idf * self.domain_boost
        return idf

    # ── Querying ──────────────────────────────────────────────────────────

    def query(self, seq: str, domains: List[str] = None,
              top_k: int = 500) -> List[Tuple[str, float]]:
        if self._conn is None:
            self._open_db(write=False)

        tokens = list(set(self.tokenizer.tokenize(seq, domains)))
        scores = np.zeros(self._n_docs, dtype=np.float32)

        # Fetch postings for all query terms in one SQL call
        placeholders = ",".join("?" * len(tokens))
        rows = self._conn.execute(
            f"SELECT term, doc_i, tf FROM postings WHERE term IN ({placeholders})",
            tokens).fetchall()

        for term, doc_i, tf in rows:
            idf = self._bio_idf(term)
            if idf == 0:
                continue
            dl  = self._doc_len[doc_i]
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
            scores[doc_i] += idf * num / den

        top_ids = np.argsort(scores)[::-1][:top_k]
        return [(self._doc_ids[i], float(scores[i]))
                for i in top_ids if scores[i] > 0]

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str):
        """Save everything except the SQLite DB (it's already on disk)."""
        meta = {
            "k1": self.k1, "b": self.b,
            "motif_boost": self.motif_boost,
            "domain_boost": self.domain_boost,
            "index_dir": self.index_dir,
            "_doc_len": self._doc_len,
            "_doc_ids": self._doc_ids,
            "_family_freq": dict(self._family_freq),
            "_n_docs": self._n_docs,
            "_avgdl": self._avgdl,
            "_db_path": self._db_path,
        }
        with open(path, "wb") as f:
            pickle.dump(meta, f)
        print(f"Saved metadata → {path}")
        print(f"Postings DB    → {self._db_path}")

    @classmethod
    def load(cls, path: str) -> "BioAwareBM25":
        with open(path, "rb") as f:
            meta = pickle.load(f)
        obj = cls(
            k1=meta["k1"], b=meta["b"],
            motif_boost=meta["motif_boost"],
            domain_boost=meta["domain_boost"],
            index_dir=meta["index_dir"],
        )
        obj._doc_len     = meta["_doc_len"]
        obj._doc_ids     = meta["_doc_ids"]
        obj._family_freq = defaultdict(int, meta["_family_freq"])
        obj._n_docs      = meta["_n_docs"]
        obj._avgdl       = meta["_avgdl"]
        obj._db_path     = meta["_db_path"]
        return obj


if __name__ == "__main__":
    TRAIN = ("C:/Users/Dell/Desktop/Studies/Active_Research/"
             "Evolution-Aware-Hybrid-Protein-Retrieval/data/splits/train.parquet")
    df = pd.read_parquet(TRAIN)
    print(f"Loaded {len(df):,} training sequences")

    bm25 = BioAwareBM25(index_dir="models/bm25_index")
    bm25.index(df, chunk_size=50000)
    bm25.save("models/bm25_index/bm25_meta.pkl")
    print("Done.")