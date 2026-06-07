# baselines.py — Wrappers for BLAST, MMseqs2, and HMMER baselines
import subprocess, tempfile, os, math
from typing import List, Tuple

def _write_fasta(seqs: List[Tuple[str, str]], path: str):
    with open(path, "w") as f:
        for acc, seq in seqs: f.write(f">{acc}\n{seq}\n")

# ── BLAST wrapper ────────────────────────────────────────────────────────
class BLASTRetriever:
    def __init__(self, db_fasta: str, db_dir: str = "tmp/blast_db"):
        os.makedirs(db_dir, exist_ok=True)
        self.db = os.path.join(db_dir, "pfam_db")
        subprocess.run(["makeblastdb", "-in", db_fasta,
                         "-dbtype", "prot", "-out", self.db], check=True)

    def query(self, seq: str, top_k: int = 500) -> List[Tuple[str, float]]:
        with tempfile.TemporaryDirectory() as tmpd:
            qf = os.path.join(tmpd, "q.fa")
            of = os.path.join(tmpd, "out.tsv")
            _write_fasta([("query", seq)], qf)
            subprocess.run([
                "blastp", "-query", qf, "-db", self.db,
                "-outfmt", "6 sseqid evalue bitscore",
                "-out", of, "-num_threads", "8",
                "-max_target_seqs", str(top_k)], check=True)
            results = []
            with open(of) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 3:
                        acc, evalue, bitscore = parts
                        # Convert bitscore to similarity (higher = better)
                        results.append((acc, float(bitscore)))
            return sorted(results, key=lambda x: -x[1])[:top_k]

# ── MMseqs2 wrapper ───────────────────────────────────────────────────────
class MMseqs2Retriever:
    def __init__(self, db_fasta: str, db_dir: str = "tmp/mmseqs_db"):
        os.makedirs(db_dir, exist_ok=True)
        self.db = os.path.join(db_dir, "seqdb")
        subprocess.run(["mmseqs", "createdb", db_fasta, self.db], check=True)
        self.db_dir = db_dir

    def query(self, seq: str, top_k: int = 500) -> List[Tuple[str, float]]:
        with tempfile.TemporaryDirectory() as tmpd:
            qf  = os.path.join(tmpd, "q.fa")
            qdb = os.path.join(tmpd, "qdb")
            res = os.path.join(tmpd, "res")
            out = os.path.join(tmpd, "aln.tsv")
            _write_fasta([("query", seq)], qf)
            subprocess.run(["mmseqs", "createdb", qf, qdb], check=True)
            subprocess.run(["mmseqs", "search", qdb, self.db, res, tmpd,
                             "-s", "7.5"], check=True)
            subprocess.run(["mmseqs", "convertalis", qdb, self.db, res, out,
                             "--format-output", "target,bits"], check=True)
            results = []
            with open(out) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        results.append((parts[0], float(parts[1])))
            return sorted(results, key=lambda x: -x[1])[:top_k]

# ── HMMER wrapper ────────────────────────────────────────────────────────
class HMMERRetriever:
    def __init__(self, db_fasta: str):
        self.db_fasta = db_fasta  # phmmer searches directly against FASTA

    def query(self, seq: str, top_k: int = 500) -> List[Tuple[str, float]]:
        with tempfile.TemporaryDirectory() as tmpd:
            qf  = os.path.join(tmpd, "q.fa")
            out = os.path.join(tmpd, "result.tbl")
            _write_fasta([("query", seq)], qf)
            subprocess.run(["phmmer", "--tblout", out, "-E", "10",
                             "--cpu", "8", qf, self.db_fasta],
                            capture_output=True, check=True)
            results = []
            with open(out) as f:
                for line in f:
                    if line.startswith("#"): continue
                    parts = line.split()
                    if len(parts) < 5: continue
                    target, evalue = parts[0], float(parts[4])
                    # Negate log e-value → higher is more similar
                    score = -math.log10(evalue + 1e-300)
                    results.append((target, score))
            return sorted(results, key=lambda x: -x[1])[:top_k]