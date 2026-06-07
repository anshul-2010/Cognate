# dense_retriever.py — FAISS-backed dense retrieval
import faiss, numpy as np, pickle
from typing import List, Tuple
import pandas as pd
from embedder import ProteinEmbedder

class DenseRetriever:
    def __init__(self, model_name: str = "esm2_t33_650M_UR50D",
                 index_type: str = "IVFFlat", nlist: int = 1024):
        self.embedder = ProteinEmbedder(model_name)
        self.index_type = index_type
        self.nlist = nlist
        self.index = None
        self.doc_ids: List[str] = []

    def _build_faiss_index(self, dim: int) -> faiss.Index:
        if self.index_type == "Flat":
            idx = faiss.IndexFlatIP(dim)  # exact cosine (after L2 norm)
        elif self.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFFlat(quantizer, dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        elif self.index_type == "IVFPQ":
            quantizer = faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFPQ(quantizer, dim, self.nlist, 64, 8)
        return idx

    def build_index(self, df: pd.DataFrame, batch_size: int = 32):
        seqs = df["seq"].tolist()
        self.doc_ids = df["acc"].tolist()
        embs = self.embedder.embed(seqs, batch_size=batch_size)
        # L2-normalise for cosine similarity via inner product
        faiss.normalize_L2(embs)
        dim = embs.shape[1]
        self.index = self._build_faiss_index(dim)
        if hasattr(self.index, "train") and not self.index.is_trained:
            self.index.train(embs)
        self.index.add(embs)
        print(f"FAISS index built: {self.index.ntotal:,} vectors, dim={dim}")

    def query(self, seq: str, top_k: int = 500) -> List[Tuple[str, float]]:
        emb = self.embedder.embed([seq]).astype(np.float32)
        faiss.normalize_L2(emb)
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = 32  # search 32 cells for IVF
        scores, idxs = self.index.search(emb, top_k)
        return [(self.doc_ids[i], float(s))
                 for i, s in zip(idxs[0], scores[0]) if i >= 0]

    def save(self, dir_path: str):
        import os; os.makedirs(dir_path, exist_ok=True)
        faiss.write_index(self.index, f"{dir_path}/faiss.index")
        with open(f"{dir_path}/meta.pkl", "wb") as f:
            pickle.dump({"doc_ids": self.doc_ids, "model": self.embedder.model_name}, f)