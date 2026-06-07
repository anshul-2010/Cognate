# qrels_builder.py — Build TREC-format relevance judgments
# Format: query_id  0  doc_id  relevance
# Relevance: 0=irrelevant, 1=same clan, 2=same family
import pandas as pd
from pathlib import Path

def build_qrels(queries: pd.DataFrame, corpus: pd.DataFrame,
                 out_path: str = "data/qrels.txt") -> pd.DataFrame:
    """
    Relevance levels follow SCOP/CATH convention:
    2 = same family (close homologs, strong evolutionary signal)
    1 = same clan / superfamily (remote homologs)
    0 = no known relationship
    """
    rows = []
    query_ids = queries["acc"].tolist()
    for _, q in queries.iterrows():
        qid = q["acc"]
        for _, doc in corpus.iterrows():
            did = doc["acc"]
            if qid == did: continue  # skip self
            if doc["family_id"] == q["family_id"]:
                rel = 2
            elif doc["clan_id"] and doc["clan_id"] == q["clan_id"]:
                rel = 1
            else:
                continue  # omit explicit 0s — pytrec_eval treats missing as 0
            rows.append({"qid": qid, "q0": "0", "did": did, "rel": rel})
    qrels_df = pd.DataFrame(rows)
    # Write TREC format
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    qrels_df.to_csv(out_path, sep=" ", index=False, header=False)
    print(f"Wrote {len(qrels_df):,} relevance judgments to {out_path}")
    return qrels_df

if __name__ == "__main__":
    queries = pd.read_parquet("data/splits/queries.parquet")
    corpus  = pd.read_parquet("data/splits/test.parquet")
    build_qrels(queries, corpus)