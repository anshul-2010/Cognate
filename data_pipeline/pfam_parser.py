# pfam_parser.py — Download and parse Pfam-A seed alignments
import os, gzip, requests
from Bio import SeqIO
import pandas as pd
from tqdm import tqdm

PFAM_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.fasta.gz"
CLANS_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz"

def download_pfam(out_dir: str = "data/raw") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, url in [("fasta", PFAM_URL), ("clans", CLANS_URL)]:
        dst = os.path.join(out_dir, os.path.basename(url))
        if not os.path.exists(dst):
            print(f"Downloading {name}...")
            r = requests.get(url, stream=True)
            with open(dst, "wb") as f:
                for chunk in tqdm(r.iter_content(1 << 20)):
                    f.write(chunk)
        paths[name] = dst
    return paths

def parse_pfam_fasta(fasta_gz: str) -> pd.DataFrame:
    """
    Parse Pfam-A FASTA. Header format:
    >{acc}/{start}-{end}  {family_id} ; {family_name} ; {clan_id} ; {clan_name}
    """
    records = []
    with gzip.open(fasta_gz, "rt") as f:
        for rec in SeqIO.parse(f, "fasta"):
            parts = rec.description.split(";")
            acc_range = rec.id  # e.g. P12345/10-200
            acc = acc_range.split("/")[0]
            family_id   = parts[0].strip().split()[-1] if len(parts) > 0 else ""
            family_name = parts[1].strip() if len(parts) > 1 else ""
            clan_id     = parts[2].strip() if len(parts) > 2 else ""
            clan_name   = parts[3].strip() if len(parts) > 3 else ""
            seq = str(rec.seq).replace("-", "")  # remove alignment gaps
            records.append({
                "acc": acc, "seq": seq,
                "family_id": family_id, "family_name": family_name,
                "clan_id": clan_id, "clan_name": clan_name,
                "seq_len": len(seq)
            })
    return pd.DataFrame(records)

def save_fasta(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for _, row in df.iterrows():
            f.write(f">{row['acc']}|{row['family_id']}|{row['clan_id']}\n{row['seq']}\n")

if __name__ == "__main__":
    paths = download_pfam()
    df = parse_pfam_fasta(paths["fasta"])
    print(f"Loaded {len(df):,} sequences across {df['family_id'].nunique():,} families")
    df.to_parquet("data/pfam_sequences.parquet", index=False)
    save_fasta(df, "data/sequences.fasta")
    print("Saved sequences.fasta and pfam_sequences.parquet")