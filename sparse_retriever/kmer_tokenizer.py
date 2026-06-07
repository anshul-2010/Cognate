# kmer_tokenizer.py — Protein sequence to biological "term" tokens
from typing import List
import re

# Known biologically significant motifs (from PROSITE patterns)
MOTIF_PATTERNS = {
    "atp_binding":   r"[AG].{4}GK[ST]",
    "kinase_active": r"[LIVMF]G[^P][^P][^P]G[^P][^P]G",
    "sh3_domain":    r"[^P]P.{2}[^P]P",
    "zinc_finger":   r"C.{2,4}C.{3}[LIVMFYWC].{8}H.{3,5}H",
    "rnp_motif":     r"[RK].{1,3}[DE].{1,3}[FYW].{1,3}[FYW]",
    "helicase_atp":  r"GxxxxGK[ST]".replace("x", "."),
}

class ProteinTokenizer:
    def __init__(self, k_sizes: List[int] = [3, 4, 5],
                 use_motifs: bool = True,
                 use_domains: bool = True):
        self.k_sizes = k_sizes
        self.use_motifs = use_motifs
        self.use_domains = use_domains
        self._compiled = {name: re.compile(pat, re.IGNORECASE)
                          for name, pat in MOTIF_PATTERNS.items()}

    def tokenize(self, seq: str, domains: List[str] = None) -> List[str]:
        """
        Convert a protein sequence to a list of string tokens.
        Tokens include: k-mers, detected motifs, and domain annotations.
        """
        tokens = []
        seq_upper = seq.upper()
        # K-mer tokens
        for k in self.k_sizes:
            for i in range(len(seq_upper) - k + 1):
                tokens.append(f"kmer_{k}_{seq_upper[i:i+k]}")
        # Motif tokens (high-weight biological features)
        if self.use_motifs:
            for name, pattern in self._compiled.items():
                matches = pattern.findall(seq_upper)
                # Add motif token once per occurrence (frequency matters)
                tokens.extend([f"motif_{name}"] * len(matches))
        # Domain tokens (from Pfam/HMMER annotation)
        if self.use_domains and domains:
            tokens.extend([f"domain_{d.replace(' ','_')}" for d in domains])
        return tokens

    def batch_tokenize(self, seqs: List[str],
                        domain_lists: List[List[str]] = None) -> List[List[str]]:
        if domain_lists is None:
            domain_lists = [None] * len(seqs)
        return [self.tokenize(s, d) for s, d in zip(seqs, domain_lists)]