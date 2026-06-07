# split_builder.py — Stratified train/test split by evolutionary distance
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import subprocess, os

def compute_sequence_identity(fasta: str, tmp_dir: str = "tmp/") -> pd.DataFrame:
    """Run MMseqs2 all-vs-all to get pairwise sequence identities."""
    os.makedirs(tmp_dir, exist_ok=True)
    db = os.path.join(tmp_dir, "seqdb")
    res = os.path.join(tmp_dir, "result")
    out = os.path.join(tmp_dir, "alnresult.tsv")
    subprocess.run(["mmseqs", "createdb", fasta, db], check=True)
    subprocess.run(["mmseqs", "search", db, db, res, tmp_dir,
                    "--min-seq-id", "0.0", "-e", "1e-3"], check=True)
    subprocess.run(["mmseqs", "convertalis", db, db, res, out,
                    "--format-output", "query,target,pident"], check=True)
    return pd.read_csv(out, sep="\t", names=["query", "target", "pident"])

def label_evolutionary_distance(pident: float) -> str:
    """Bin pairwise identity into evolutionary distance categories."""
    if pident >= 40: return "close"
    elif pident >= 20: return "medium"
    else: return "remote"

def build_family_split(df: pd.DataFrame, test_frac: float = 0.2,
                         seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split at FAMILY level so no family appears in both train and test.
    This prevents leakage — critical for remote homology evaluation.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    families = df["family_id"].values
    train_idx, test_idx = next(gss.split(df, groups=families))
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df  = df.iloc[test_idx].copy().reset_index(drop=True)
    # Sanity check: no family overlap
    overlap = set(train_df.family_id) & set(test_df.family_id)
    assert len(overlap) == 0, f"Family leakage! {len(overlap)} overlapping families"
    return train_df, test_df

def sample_query_set(test_df: pd.DataFrame, n_queries: int = 1000,
                       seed: int = 42) -> pd.DataFrame:
    """Sample one representative query per family from the test set."""
    rng = np.random.default_rng(seed)
    queries = (test_df.groupby("family_id")
                      .apply(lambda g: g.sample(1, random_state=seed))
                      .reset_index(drop=True))
    if len(queries) > n_queries:
        queries = queries.sample(n_queries, random_state=seed).reset_index(drop=True)
    return queries

if __name__ == "__main__":
    df = pd.read_parquet("data/pfam_sequences.parquet")
    train_df, test_df = build_family_split(df)
    queries = sample_query_set(test_df)
    os.makedirs("data/splits", exist_ok=True)
    train_df.to_parquet("data/splits/train.parquet")
    test_df.to_parquet("data/splits/test.parquet")
    queries.to_parquet("data/splits/queries.parquet")
    print(f"Train: {len(train_df):,} | Test: {len(test_df):,} | Queries: {len(queries):,}")