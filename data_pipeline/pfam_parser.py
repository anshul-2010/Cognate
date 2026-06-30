# pfam_parser.py — Download and parse Pfam-A seed alignments
import os, gzip, requests
from Bio import SeqIO
import pandas as pd
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

FASTA_GZ = "C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/raw/Pfam-A.fasta.gz"
OUT_PARQUET = "C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/pfam_sequences.parquet"
OUT_FASTA = "C:/Users/Dell/Desktop/Studies/Active_Research/Evolution-Aware-Hybrid-Protein-Retrieval/data/sequences.fasta"
CHUNK_SIZE = 50_000   # write to parquet every N records

# === FILTER OPTIONS ===
# Option 1: Take first N sequences (e.g., 100k for ~1GB)
MAX_SEQUENCES = 250000  # Change this to control size (e.g., 50000, 200000)

# Option 2: Filter to specific family IDs only
# TARGET_FAMILIES = ["PF00001", "PF00002", "PF02171"]  # Add your families
# Option 3: Filter by sequence length (e.g., 50-300 amino acids)
MIN_SEQ_LEN = 50
MAX_SEQ_LEN = 300

def parse_header(description):
    parts = description.split(";")
    family_id   = parts[0].strip().split()[-1] if len(parts) > 0 else ""
    family_name = parts[1].strip()             if len(parts) > 1 else ""
    clan_id     = parts[2].strip()             if len(parts) > 2 else ""
    clan_name   = parts[3].strip()             if len(parts) > 3 else ""
    return family_id, family_name, clan_id, clan_name


def stream_parse(fasta_gz, out_parquet, out_fasta, chunk_size=CHUNK_SIZE):
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    writer = None
    schema = None
    chunk = []
    total = 0
    parsed = 0

    with gzip.open(fasta_gz, "rt", encoding="utf-8") as f_in, open(out_fasta, "w", encoding="utf-8") as f_fa:
        for rec in tqdm(SeqIO.parse(f_in, "fasta"), desc="Parsing", unit=" seqs"):
            parsed += 1
            acc = rec.id.split("/")[0]
            seq = str(rec.seq).replace("-", "")
            fam_id, fam_name, clan_id, clan_name = parse_header(rec.description)
            
            # Apply length filter
            seq_len = len(seq)
            if seq_len < MIN_SEQ_LEN or seq_len > MAX_SEQ_LEN:
                continue

            # write fasta in same pass
            f_fa.write(f">{acc}|{fam_id}|{clan_id}\n{seq}\n")

            chunk.append({
                "acc": acc, "seq": seq,
                "family_id": fam_id, "family_name": fam_name,
                "clan_id": clan_id, "clan_name": clan_name,
                "seq_len": len(seq)
            })
            
            # Stop if max sequences reached
            if MAX_SEQUENCES and total >= MAX_SEQUENCES:
                print(f"Reached MAX_SEQUENCES limit ({MAX_SEQUENCES})")
                break

            if len(chunk) >= chunk_size:
                table = pa.Table.from_pydict(
                    {k: [r[k] for r in chunk] for k in chunk[0]})
                if writer is None:
                    schema = table.schema
                    writer = pq.ParquetWriter(out_parquet, schema,
                                              compression="snappy")
                writer.write_table(table)
                total += len(chunk)
                chunk = []

        # flush remaining
        if chunk:
            table = pa.Table.from_pydict(
                {k: [r[k] for r in chunk] for k in chunk[0]})
            if writer is None:
                writer = pq.ParquetWriter(out_parquet, table.schema,
                                          compression="snappy")
            writer.write_table(table)
            total += len(chunk)

    if writer:
        writer.close()
    print(f"Done. {total:,} sequences written to {out_parquet}")
    print(f"Parsed {parsed:,} sequences, kept {total:,} sequences")
    print(f"Written to {out_parquet}")

if __name__ == "__main__":
    stream_parse(FASTA_GZ, OUT_PARQUET, OUT_FASTA)
    print("Saved sequences.fasta and pfam_sequences.parquet")