# segment_extractor.py — Split proteins into domain/motif segments
from dataclasses import dataclass
from typing import List, Optional
import pandas as pd

@dataclass
class Segment:
    seq: str
    label: str           # e.g. "PF00069", "linker_0", "Ntail"
    start: int
    end: int
    seg_type: str        # "domain" | "linker" | "tail"

def extract_segments(seq: str,
                      domain_hits: List[dict],
                      min_linker_len: int = 20) -> List[Segment]:
    """
    Split a protein sequence into segments based on Pfam domain boundaries.
    Between domains, extract linker regions if long enough.
    domain_hits: list of {'start': int, 'end': int, 'accession': str}
                 sorted by start position (0-indexed, end exclusive)
    """
    segments = []
    hits = sorted(domain_hits, key=lambda h: h["start"])
    prev_end = 0
    for hit in hits:
        s, e, acc = hit["start"], hit["end"], hit["accession"]
        # Linker before this domain
        if s - prev_end >= min_linker_len:
            segments.append(Segment(
                seq=seq[prev_end:s], label=f"linker_{prev_end}",
                start=prev_end, end=s, seg_type="linker"))
        # Domain itself
        segments.append(Segment(
            seq=seq[s:e], label=acc, start=s, end=e, seg_type="domain"))
        prev_end = e
    # C-terminal tail
    if len(seq) - prev_end >= min_linker_len:
        segments.append(Segment(
            seq=seq[prev_end:], label="Ctail",
            start=prev_end, end=len(seq), seg_type="tail"))
    # Fallback: if no domain hits, treat whole sequence as one segment
    if not segments:
        segments.append(Segment(seq=seq, label="full", start=0,
                                 end=len(seq), seg_type="domain"))
    return segments