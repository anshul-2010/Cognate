# test_bm25.py — corrected lookup
import pandas as pd
from bio_bm25 import BioAwareBM25

bm25 = BioAwareBM25.load("models/bm25_index/bm25_meta.pkl")

queries = pd.read_parquet("data/splits/queries.parquet")
train   = pd.read_parquet("data/splits/train.parquet")   # ← was "test", should be "train"

q = queries.iloc[0]
print(f"Query: {q['acc']}  family={q['family_id']}  len={q['seq_len']}")

results = bm25.query(q["seq"], top_k=10)
print(f"\nTop 10 hits:")

train_lookup = train.set_index("acc")[["family_id"]]   # fast lookup

for doc_id, score in results:
    fam = train_lookup["family_id"].get(doc_id, "NOT_FOUND")
    same_family = "✓ SAME FAMILY" if fam == q["family_id"] else ""
    print(f"  {doc_id}  score={score:.3f}  family={fam}  {same_family}")