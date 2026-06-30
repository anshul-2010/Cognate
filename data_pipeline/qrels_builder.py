# qrels_builder.py — Build TREC-format relevance judgments (OPTIMIZED + tqdm)
# Format: query_id  0  doc_id  relevance
# Relevance: 0=irrelevant, 1=same clan, 2=same family
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def build_qrels(queries: pd.DataFrame, corpus: pd.DataFrame,
                out_path: str = "C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/qrels.txt") -> pd.DataFrame:
    """
    Relevance levels follow SCOP/CATH convention:
    2 = same family (close homologs, strong evolutionary signal)
    1 = same clan / superfamily (remote homologs)
    0 = no known relationship
    """
    rows = []
    
    # === OPTIMIZATION: Pre-index corpus for O(1) lookup ===
    print(f"Indexing corpus ({len(corpus):,} docs)...")
    corpus_family = corpus.groupby('family_id')['acc'].apply(set).to_dict()
    corpus_clan = corpus.groupby('clan_id')['acc'].apply(set).to_dict()
    
    print(f"Processing {len(queries):,} queries...")
    
    # === Main loop with tqdm progress ===
    for _, q in tqdm(queries.iterrows(), total=len(queries), desc="Building QRELS", unit="query"):
        qid = q["acc"]
        
        # Fast lookup: same family (rel=2)
        if q["family_id"] in corpus_family:
            for did in corpus_family[q["family_id"]]:
                if did != qid:  # skip self
                    rows.append({"qid": qid, "q0": "0", "did": did, "rel": 2})
        
        # Fast lookup: same clan but NOT same family (rel=1)
        if q["clan_id"] and q["clan_id"] in corpus_clan:
            family_set = corpus_family.get(q["family_id"], set())
            for did in corpus_clan[q["clan_id"]]:
                if did != qid and did not in family_set:  # skip self and family members
                    rows.append({"qid": qid, "q0": "0", "did": did, "rel": 1})
    
    qrels_df = pd.DataFrame(rows)
    
    # Write TREC format
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    qrels_df.to_csv(out_path, sep=" ", index=False, header=False)
    print(f"\n Wrote {len(qrels_df):,} relevance judgments to {out_path}")
    
    # Show distribution
    print(f"\nRelevance distribution:")
    print(qrels_df['rel'].value_counts().to_string())
    
    return qrels_df


if __name__ == "__main__":
    queries = pd.read_parquet("C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/splits/queries.parquet")
    corpus  = pd.read_parquet("C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/splits/test.parquet")
    build_qrels(queries, corpus)