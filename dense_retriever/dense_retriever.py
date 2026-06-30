# dense_retriever.py — FAISS-backed dense retrieval with progress bars
import faiss, numpy as np, pickle, os
from typing import List, Tuple
import pandas as pd
from tqdm import tqdm
from embedder import ProteinEmbedder

class DenseRetriever:
    def __init__(self, model_name: str = "esm2_t6_8M_UR50D",
                 index_type: str = "IVFFlat", nlist: int = 1024):
        self.embedder = ProteinEmbedder(model_name)
        self.index_type = index_type
        self.nlist = nlist
        self.index = None
        self.doc_ids: List[str] = []

    def _build_faiss_index(self, dim: int) -> faiss.Index:
        if self.index_type == "Flat":
            idx = faiss.IndexFlatIP(dim)
        elif self.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFFlat(quantizer, dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        elif self.index_type == "IVFPQ":
            quantizer = faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFPQ(quantizer, dim, self.nlist, 64, 8)
        return idx

    def _embed_with_progress(self, seqs: List[str], batch_size: int) -> np.ndarray:
        """Embed sequences batch-by-batch with a visible tqdm bar."""
        all_embs = []
        n = len(seqs)
        for i in tqdm(range(0, n, batch_size),
                     desc="Embedding sequences",
                     unit="batch",
                     total=(n + batch_size - 1) // batch_size,
                     dynamic_ncols=True):
            batch = seqs[i:i + batch_size]
            emb = self.embedder.embed(batch, batch_size=len(batch))
            all_embs.append(emb)
        return np.concatenate(all_embs, axis=0)

    def build_index(self, df: pd.DataFrame, batch_size: int = 32):
        seqs = df["seq"].tolist()
        self.doc_ids = df["acc"].tolist()

        print(f"Embedding {len(seqs):,} sequences (batch_size={batch_size})...")
        embs = self._embed_with_progress(seqs, batch_size)

        # guard against zero-norm vectors
        norms = np.linalg.norm(embs, axis=1)
        zero_mask = norms == 0
        if zero_mask.any():
            print(f"WARNING: {zero_mask.sum()} zero-norm embeddings, patching with noise")
            embs[zero_mask] = np.random.normal(0, 1e-6, size=(zero_mask.sum(), embs.shape[1]))

        print("Normalizing embeddings...")
        faiss.normalize_L2(embs)

        dim = embs.shape[1]
        self.index = self._build_faiss_index(dim)

        if hasattr(self.index, "train") and not self.index.is_trained:
            print(f"Training FAISS index (nlist={self.nlist})...")
            self.index.train(embs)

        print("Adding vectors to index...")
        self.index.add(embs)
        print(f"FAISS index built: {self.index.ntotal:,} vectors, dim={dim}")

    def query(self, seq: str, top_k: int = 500) -> List[Tuple[str, float]]:
        emb = self.embedder.embed([seq]).astype(np.float32)
        faiss.normalize_L2(emb)
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = 32
        scores, idxs = self.index.search(emb, top_k)
        return [(self.doc_ids[i], float(s))
                for i, s in zip(idxs[0], scores[0]) if i >= 0]

    def save(self, dir_path: str):
        os.makedirs(dir_path, exist_ok=True)
        faiss.write_index(self.index, f"{dir_path}/faiss.index")
        with open(f"{dir_path}/meta.pkl", "wb") as f:
            pickle.dump({"doc_ids": self.doc_ids, "model": self.embedder.model_name}, f)


if __name__ == "__main__":
    TRAIN = "data/splits/train.parquet"
    df = pd.read_parquet(TRAIN)
    print(f"Loaded {len(df):,} training sequences")

    n_docs = len(df)
    nlist  = min(256, max(16, int(n_docs ** 0.5)))
    print(f"Using nlist={nlist} for IVFFlat")

    retriever = DenseRetriever(
        model_name="esm2_t6_8M_UR50D",
        index_type="IVFFlat",
        nlist=nlist
    )
    retriever.build_index(df, batch_size=16)
    retriever.save("models/dense_index")
    print("Dense index saved to models/dense_index/")