# bio_bm25_sequential.py — Memory-safe for 827K sequences
import math, pickle
from collections import defaultdict
from typing import List, Dict, Tuple, Set
import numpy as np
import pandas as pd
from kmer_tokenizer import ProteinTokenizer
from tqdm import tqdm


class BioAwareBM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 motif_boost: float = 3.0, domain_boost: float = 5.0,
                 k_sizes: List[int] = [3, 4, 5],
                 use_motifs: bool = False,
                 use_domains: bool = True):
        self.k1 = k1
        self.b = b
        self.motif_boost = motif_boost
        self.domain_boost = domain_boost
        self.k_sizes = k_sizes
        self.use_motifs = use_motifs
        self.use_domains = use_domains
        self.tokenizer = ProteinTokenizer(k_sizes=k_sizes, use_motifs=use_motifs, use_domains=use_domains)
        
        self._index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._doc_len: List[int] = []
        self._doc_ids: List[str] = []
        self._family_freq: Dict[str, int] = defaultdict(int)
        self._n_docs = 0
        self._avgdl = 0.0
        
        self._idf_cache: Dict[str, float] = {}
        self._doc_len_arr: np.ndarray = None


    def _bio_idf(self, term: str) -> float:
        if term in self._idf_cache:
            return self._idf_cache[term]
        
        df = self._family_freq.get(term, 0)
        if df == 0:
            self._idf_cache[term] = 0.0
            return 0.0
        
        idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1)
        if term.startswith("motif_"):
            idf *= self.motif_boost
        if term.startswith("domain_"):
            idf *= self.domain_boost
        
        self._idf_cache[term] = idf
        return idf


    def _extract_kmers_direct(self, seq: str) -> List[str]:
        tokens = []
        seq_upper = seq.upper()
        for k in self.k_sizes:
            if len(seq_upper) < k:
                continue
            for i in range(len(seq_upper) - k + 1):
                tokens.append(f"kmer_{k}_{seq_upper[i:i+k]}")
        return tokens


    def index(self, df: pd.DataFrame, chunk_size: int = 50000, save_to_sqlite: bool = True):
        """Sequential indexing (Memory-safe for 827K sequences)."""
        print(f"Indexing {len(df):,} sequences (sequential, chunk_size={chunk_size})...")
        
        self._n_docs = len(df)
        seqs = df["seq"].tolist()
        family_ids = df["family_id"].tolist()
        accs = df["acc"].tolist()
        domains_col = list(df.get("domains", [None]*len(df)))
        
        num_chunks = (len(df) - 1) // chunk_size + 1
        
        # Sequential processing (NO parallel = NO pickling MemoryError)
        for chunk_start in tqdm(range(0, len(df), chunk_size), total=num_chunks,
                                desc="Processing chunks", unit="chunk"):
            chunk_end = chunk_start + chunk_size
            seq_chunk = seqs[chunk_start:chunk_end]
            fam_chunk = family_ids[chunk_start:chunk_end]
            dom_chunk = domains_col[chunk_start:chunk_end]
            
            # Tokenize chunk
            token_docs = []
            chunk_family_terms: Dict[str, Set[str]] = defaultdict(set)
            
            for seq, fam, domains in zip(seq_chunk, fam_chunk, dom_chunk):
                tokens = self._extract_kmers_direct(seq)
                
                if self.use_domains and domains:
                    tokens.extend([f"domain_{d.replace(' ','_')}" for d in domains])
                
                token_docs.append(tokens)
                chunk_family_terms[fam].update(set(tokens))
            
            # Store doc info
            self._doc_ids.extend(accs[chunk_start:chunk_end])
            self._doc_len.extend([len(t) for t in token_docs])
            
            # Build index in single-pass
            for doc_i_local, tokens in enumerate(token_docs):
                doc_i_global = chunk_start + doc_i_local
                
                tf_map: Dict[str, int] = defaultdict(int)
                for t in tokens:
                    tf_map[t] += 1
                
                for t, tf in tf_map.items():
                    self._index[t].append((doc_i_global, tf))
            
            # Update family_freq
            for fam, terms in chunk_family_terms.items():
                for t in terms:
                    self._family_freq[t] += 1
            
            # Clear chunk memory immediately
            del seq_chunk, fam_chunk, dom_chunk, token_docs, chunk_family_terms
        
        # Convert to NumPy
        self._doc_len_arr = np.array(self._doc_len, dtype=np.float32)
        self._avgdl = np.mean(self._doc_len)
        
        # Optional: save to SQLite for persistence
        if save_to_sqlite:
            self._save_to_sqlite()
        
        print(f"Index complete. avgdl={self._avgdl:.1f}, unique terms={len(self._family_freq):,}")


    def _save_to_sqlite(self, db_path: str = "models/bm25_index/postings.db"):
        """Save in-memory index to SQLite (ONE TIME)."""
        import sqlite3, os
        print("Saving to SQLite for persistence...")
        
        os.makedirs("models/bm25_index", exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA cache_size=-512000")  # 512 MB
        conn.execute("""
            CREATE TABLE IF NOT EXISTS postings (
                term TEXT NOT NULL,
                doc_i INTEGER NOT NULL,
                tf INTEGER NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_term ON postings(term)")
        
        # Bulk insert all postings
        postings = []
        for term, postings_list in self._index.items():
            for doc_i, tf in postings_list:
                postings.append((term, doc_i, tf))
        
        conn.executemany("INSERT INTO postings VALUES (?,?,?)", postings)
        conn.commit()
        conn.close()
        
        print(f"Postings DB saved → {db_path}")


    def query(self, seq: str, domains: List[str] = None,
              top_k: int = 500) -> List[Tuple[str, float]]:
        tokens = self.tokenizer.tokenize(seq, domains)
        
        dl_ratio = self._doc_len_arr / self._avgdl
        scores = np.zeros(self._n_docs, dtype=np.float32)
        
        tf_map: Dict[str, int] = defaultdict(int)
        for t in tokens:
            tf_map[t] += 1
        
        for term, tf in tf_map.items():
            idf = self._bio_idf(term)
            if idf == 0:
                continue
            
            num_base = tf * (self.k1 + 1)
            
            for doc_i, doc_tf in self._index.get(term, []):
                den = doc_tf + self.k1 * (1 - self.b + self.b * dl_ratio[doc_i])
                scores[doc_i] += idf * num_base / den
        
        top_ids = np.argsort(scores)[::-1][:top_k]
        return [(self._doc_ids[i], float(scores[i])) for i in top_ids if scores[i] > 0]


    def save(self, path: str):
        meta = {
            "k1": self.k1, "b": self.b,
            "motif_boost": self.motif_boost,
            "domain_boost": self.domain_boost,
            "_doc_len": self._doc_len,
            "_doc_ids": self._doc_ids,
            "_family_freq": dict(self._family_freq),
            "_n_docs": self._n_docs,
            "_avgdl": self._avgdl,
        }
        with open(path, "wb") as f:
            pickle.dump(meta, f)
        print(f"Saved metadata → {path}")


    @classmethod
    def load(cls, path: str) -> "BioAwareBM25":
        with open(path, "rb") as f:
            meta = pickle.load(f)
        
        obj = cls(
            k1=meta["k1"], b=meta["b"],
            motif_boost=meta["motif_boost"],
            domain_boost=meta["domain_boost"],
        )
        obj._doc_len = meta["_doc_len"]
        obj._doc_ids = meta["_doc_ids"]
        obj._family_freq = defaultdict(int, meta["_family_freq"])
        obj._n_docs = meta["_n_docs"]
        obj._avgdl = meta["_avgdl"]
        obj._doc_len_arr = np.array(obj._doc_len, dtype=np.float32)
        
        return obj


if __name__ == "__main__":
    TRAIN = "C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/splits/train.parquet"
    df = pd.read_parquet(TRAIN)
    print(f"Loaded {len(df):,} training sequences")
    
    # Sequential indexing (NO parallel = NO MemoryError)
    bm25 = BioAwareBM25(
        use_motifs=False,
        use_domains=True,
        k_sizes=[3, 4, 5]
    )
    
    # Use larger chunks (50K) = fewer iterations = faster
    bm25.index(df, chunk_size=50000, save_to_sqlite=True)
    bm25.save("models/bm25_index/bm25_meta.pkl")
    
    print("Done.")