# mem_features.py — Maximal Exact Match features between protein pairs
import subprocess, tempfile, os, re
from typing import Dict, List
import numpy as np

def get_mem_features_mummer(query: str, target: str,
                              min_mem_len: int = 5) -> Dict[str, float]:
    """
    Compute MEM features using MUMmer's mummer tool.
    MEMs are substrings that appear exactly in both sequences and cannot
    be extended — they represent conserved evolutionary fragments.
    Requires: mummer installed and on PATH.
    """
    with tempfile.TemporaryDirectory() as tmpd:
        qf = os.path.join(tmpd, "query.fa")
        rf = os.path.join(tmpd, "ref.fa")
        with open(qf, "w") as f: f.write(f">q\n{query}\n")
        with open(rf, "w") as f: f.write(f">r\n{target}\n")
        result = subprocess.run(
            ["mummer", "-mum", "-b", "-c", "-l", str(min_mem_len), rf, qf],
            capture_output=True, text=True)
        lines = [l.strip() for l in result.stdout.splitlines()
                 if l.strip() and not l.startswith(">")]
    mem_lengths = []
    for line in lines:
        parts = line.split()
        if len(parts) == 3:
            mem_lengths.append(int(parts[2]))
    n = len(mem_lengths)
    total = sum(mem_lengths)
    max_l = max(mem_lengths) if mem_lengths else 0
    coverage = total / len(query) if query else 0
    return {
        "mem_count": float(n),
        "mem_total_len": float(total),
        "mem_max_len": float(max_l),
        "mem_coverage": coverage,
        "mem_mean_len": total / n if n > 0 else 0.0,
    }

def domain_overlap_score(query_domains: List[str],
                           target_domains: List[str]) -> float:
    """Jaccard overlap between Pfam domain sets of two proteins."""
    q = set(query_domains)
    t = set(target_domains)
    if not q and not t: return 0.0
    return len(q & t) / len(q | t)

def compute_all_features(query_seq: str, target_seq: str,
                           query_domains: List[str],
                           target_domains: List[str],
                           sparse_score: float = 0.0,
                           dense_score:  float = 0.0) -> Dict[str, float]:
    feats = get_mem_features_mummer(query_seq, target_seq)
    feats["domain_overlap"] = domain_overlap_score(query_domains, target_domains)
    feats["sparse_score"]   = sparse_score
    feats["dense_score"]    = dense_score
    feats["len_ratio"]      = min(len(query_seq), len(target_seq)) / \
                                 max(len(query_seq), len(target_seq))
    return feats