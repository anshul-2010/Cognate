import pandas as pd
df = pd.read_parquet("C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/splits/test.parquet")
with open("C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/test_sequences.fasta", "w") as f:
    for _, row in df.iterrows():
        f.write(f">{row['acc']}\n{row['seq']}\n")
print(f"Wrote {len(df):,} test sequences")