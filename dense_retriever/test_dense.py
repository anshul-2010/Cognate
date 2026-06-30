# test_dense.py
import pandas as pd
import faiss, pickle
from dense_retriever import DenseRetriever

# load the saved index
retriever = DenseRetriever(model_name="esm2_t6_8M_UR50D", index_type="IVFFlat")
retriever.index = faiss.read_index("models/dense_index/faiss.index")
with open("models/dense_index/meta.pkl", "rb") as f:
    meta = pickle.load(f)
retriever.doc_ids = meta["doc_ids"]

queries = pd.read_parquet("data/splits/queries.parquet")
train   = pd.read_parquet("data/splits/train.parquet")
train_lookup = train.set_index("acc")["family_id"]

q = queries.iloc[0]
print(f"Query: {q['acc']}  family={q['family_id']}")

results = retriever.query(q["seq"], top_k=10)
print(f"\nTop 10 dense hits:")
for doc_id, score in results:
    fam = train_lookup.get(doc_id, "NOT_FOUND")
    same = "✓ SAME FAMILY" if fam == q["family_id"] else ""
    print(f"  {doc_id}  score={score:.4f}  family={fam}  {same}")