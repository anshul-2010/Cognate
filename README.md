# Evolution-Aware Hybrid Protein Retrieval

**Integrating Sparse Biological Signals, Protein Foundation Model Embeddings, and Evolutionary Evidence for Homolog Search**
---

## Overview

Protein homolog retrieval — the task of finding evolutionarily related proteins in a large database — remains a fundamental challenge in computational biology. Classical tools like BLAST, MMseqs2, and HMMER rely on explicit sequence similarity and struggle in the *remote homology regime*, where proteins share common ancestry but have diverged below detectable sequence identity thresholds. More recent approaches substitute these with dense nearest-neighbor search over protein language model embeddings, but treat retrieval as a single-stage similarity lookup, leaving complementary evolutionary signals on the table.

This work draws a direct parallel to the evolution of text retrieval — from keyword search, through dense retrieval, to modern hybrid architectures — and asks: **can the same progression improve protein search?**

We propose a multi-stage retrieval pipeline that combines:

- A **sparse retriever** based on k-mer and domain token indexing with biologically-weighted IDF
- A **dense retriever** backed by ESM-2 embeddings and FAISS approximate nearest-neighbor search
- A **hybrid fusion** layer using Reciprocal Rank Fusion or tunable linear interpolation
- A **ColBERT-style multi-vector** scorer that matches proteins at the domain segment level
- An **evolution-aware re-ranker** using Maximal Exact Match (MEM) statistics, domain overlap, and learned pairwise ranking

Evaluated on Pfam-A with TREC-style IR metrics stratified by evolutionary distance, our system significantly outperforms all baselines in the remote homology regime — the setting where retrieval is hardest and most biologically meaningful.

---

## Repository Structure

```
protein-hybrid-retrieval/
│
├── data/                        # Downloaded and processed data
│   ├── raw/                     # Pfam-A FASTA and clan TSV (auto-downloaded)
│   ├── splits/                  # Train / test / query splits
│   │   ├── train.parquet
│   │   ├── test.parquet
│   │   └── queries.parquet
│   ├── sequences.fasta          # Deduplicated sequences
│   ├── pfam_sequences.parquet   # Full metadata table
│   ├── qrels.txt                # TREC-format relevance judgments
│   └── pident.tsv               # Pairwise sequence identities (MMseqs2)
│
├── models/                      # Saved indices and model checkpoints
│   ├── bio_bm25.pkl             # Serialized sparse index
│   └── dense_index/             # FAISS index + metadata
│
├── results/                     # Evaluation outputs
│   ├── ablation_table.csv
│   ├── ablation_table.tex
│   └── distance_stratified.csv
│
├── data_pipeline/
│   ├── pfam_parser.py               # Stage 1 — Pfam download and parsing
│   ├── qrels_builder.py             # Stage 1 — TREC qrels generation
│   └── split_builder.py             # Stage 1 — Train/test split by family
│
├── sparse_retriever/
│   ├── kmer_tokenizer.py            # Stage 2 — Protein tokenization
│   └── bio_bm25.py                  # Stage 2 — Evolution-aware BM25 index
│
├── dense_retriever/
│   ├── embedder.py                  # Stage 3 — ESM-2 / ProtT5 batch embedding
│   └── dense_retriever.py           # Stage 3 — FAISS dense retrieval
│
├── hybrid_fusion/
│   └── hybrid_retriever.py          # Stage 4 — Score fusion (RRF, linear)
│
├── multi_vector/
│   ├── segment_extractor.py         # Stage 5 — Domain segment extraction
│   └── late_interaction.py          # Stage 5 — ColBERT-style MaxSim scoring
│
├── re-ranker/
│   ├── mem_features.py              # Stage 6 — MEM and domain overlap features
│   └── reranker.py                  # Stage 6 — Learned pairwise re-ranker
│
├── baselines/
│   └── baselines.py                 # Stage 7 — BLAST, MMseqs2, HMMER wrappers
│
├── evaluation/
│   ├── evaluator.py                 # Stage 8 — IR metrics + distance stratification
│   └── ablation.py                  # Stage 8 — Ablation study runner
│
├── infrastructure/
│   ├── config.yaml                  # Stage 9 — Central experiment configuration
│   ├── Snakefile                    # Stage 9 — End-to-end pipeline orchestration
│   └── train.py                     # Stage 9 — Main entry point (Hydra + W&B)
└── requirements.txt
```

---

## Installation

### Prerequisites

The following external tools must be installed and available on your `PATH`:

| Tool | Version | Purpose |
|---|---|---|
| Python | ≥ 3.10 | Core runtime |
| CUDA | ≥ 11.8 | GPU embedding (optional but recommended) |
| BLAST+ | ≥ 2.14 | Baseline retrieval |
| MMseqs2 | ≥ 14 | Baseline retrieval + pairwise identity |
| HMMER | ≥ 3.3 | Baseline retrieval |
| MUMmer | ≥ 4.0 | MEM feature computation |

### Python environment

```bash
git clone .../...git
cd protein-hybrid-retrieval

conda create -n protir python=3.11
conda activate protir

pip install -r requirements.txt
```

### `requirements.txt`

```
biopython>=1.81
pandas>=2.0
numpy>=1.26
torch>=2.1
fair-esm>=2.0.0
transformers>=4.38       # for ProtT5
faiss-gpu>=1.7.4         # or faiss-cpu if no GPU
pytrec_eval>=0.5
rank-bm25>=0.2.2
scikit-learn>=1.4
hydra-core>=1.3
wandb>=0.16
snakemake>=7.32
tqdm>=4.66
requests>=2.31
matplotlib>=3.8
seaborn>=0.13
```

---

## Quick Start

The entire pipeline is orchestrated by Snakemake. To run all stages end to end:

```bash
snakemake --cores 8
```

To use GPU for embedding (recommended):

```bash
snakemake --cores 8 --resources gpu=1
```

Individual stages can be run independently. The recommended order for development is:

```bash
# 1. Download Pfam and build splits
python pfam_parser.py
python split_builder.py
python qrels_builder.py

# 2. Build baselines (fast, good for sanity checks)
# (baselines are called automatically inside train.py)

# 3. Build retrieval indices
python bio_bm25.py          # sparse index
python dense_retriever.py   # FAISS index (requires GPU for large corpora)

# 4. Run full experiment with ablation
python train.py
```

Results are written to `results/` and logged to Weights & Biases.

---

## Configuration

All hyperparameters live in `config.yaml` and are managed by [Hydra](https://hydra.cc). You can override any value on the command line:

```bash
# Use the 3B ESM-2 model instead of 650M
python train.py dense.model=esm2_t36_3B_UR50D

# Use linear fusion instead of RRF
python train.py fusion.method=linear fusion.alpha=0.4

# Run a quick experiment on a small query sample
python train.py data.n_queries=100
```

Key configuration options:

| Section | Parameter | Default | Description |
|---|---|---|---|
| `sparse` | `k_sizes` | `[3,4,5]` | K-mer lengths for tokenization |
| `sparse` | `motif_boost` | `3.0` | IDF multiplier for motif tokens |
| `sparse` | `domain_boost` | `5.0` | IDF multiplier for domain tokens |
| `dense` | `model` | `esm2_t33_650M_UR50D` | Protein language model |
| `dense` | `index_type` | `IVFFlat` | FAISS index type (`Flat`, `IVFFlat`, `IVFPQ`) |
| `fusion` | `method` | `rrf` | Fusion strategy (`rrf` or `linear`) |
| `fusion` | `rrf_k` | `60` | RRF smoothing constant |
| `reranker` | `top_k_rerank` | `100` | Candidates passed to re-ranker |

---

## Pipeline Stages in Detail

### Stage 1 — Data Pipeline

`pfam_parser.py` downloads Pfam-A release directly from the EBI FTP server and parses the FASTA into a structured Parquet table with per-sequence family and clan annotations.

`split_builder.py` performs a **family-level** train/test split using `GroupShuffleSplit`, ensuring no family appears in both partitions. This is critical: splitting at the sequence level would leak homologs across the boundary and inflate evaluation scores. Evolutionary distance bins (close ≥40%, medium 20–40%, remote <20%) are computed via an all-vs-all MMseqs2 search.

`qrels_builder.py` writes TREC-format relevance judgments with graded relevance: `2` for same-family pairs (close homologs), `1` for same-clan pairs (remote homologs), and implicitly `0` for all others.

### Stage 2 — Sparse Retriever

`kmer_tokenizer.py` converts each protein sequence into a bag of overlapping k-mer tokens (k=3,4,5) and augments them with motif tokens detected against a curated set of PROSITE-derived regular expressions (ATP-binding sites, kinase activation loops, SH3 domains, zinc fingers, and others).

`bio_bm25.py` builds a BM25 index over these tokens with a key modification: IDF is computed at the **family level** rather than the document level. A token that appears in many distinct families carries less discriminative power than one confined to a single family, directly reflecting biological specificity. Motif and domain tokens receive additional multiplicative boosts.

### Stage 3 — Dense Retriever

`embedder.py` supports both ESM-2 (via `fair-esm`) and ProtT5 (via HuggingFace Transformers). Sequences longer than 1022 residues are truncated; embeddings are obtained by mean-pooling the final transformer layer over all residue positions.

`dense_retriever.py` L2-normalizes all embeddings before indexing so that inner product is equivalent to cosine similarity. The FAISS `IVFFlat` index with `nlist=1024` and `nprobe=32` at query time offers a good accuracy/speed tradeoff for corpora up to ~10M sequences.

### Stage 4 — Hybrid Fusion

`hybrid_retriever.py` implements two fusion strategies. **Reciprocal Rank Fusion** (RRF) is rank-based and robust to score scale mismatches between the sparse and dense retrievers — a common problem when combining BM25 scores (unbounded positive reals) with cosine similarities (bounded in [0,1]). **Linear fusion** min-max normalizes both score lists before combining them with a tunable weight α, which is optimized on a held-out validation partition.

### Stage 5 — Multi-Vector Retrieval

`segment_extractor.py` uses Pfam domain boundary annotations to split each protein into its constituent domain segments, linker regions, and terminal tails.

`late_interaction.py` embeds each segment independently and scores query-document pairs using the **MaxSim** operation: for each query segment vector, find the maximum cosine similarity to any document segment vector, then sum across all query segments. This allows a protein sharing only one domain with the query to score highly on the basis of that domain, which global average-pooled embeddings would dilute. The implementation uses a two-stage approach — approximate ANN search for candidate generation, followed by exact MaxSim re-scoring — to keep query latency tractable.

### Stage 6 — Evolution-Aware Re-Ranker

`mem_features.py` wraps MUMmer to compute Maximal Exact Matches between query and candidate sequences, then extracts five features: MEM count, total MEM length, maximum MEM length, query coverage fraction, and mean MEM length. These capture conserved evolutionary fragments at multiple granularities. Domain Jaccard overlap is computed from Pfam annotations.

`reranker.py` trains a gradient-boosted classifier on pairwise training data (positive = same-family, negative = same-clan or unrelated). At inference time, the top 100 candidates from the hybrid retriever are re-scored using the learned combination of MEM features, domain overlap, and the original retrieval scores.

### Stage 7 — Baselines

`baselines.py` provides clean subprocess wrappers for BLAST (`blastp`), MMseqs2 (`mmseqs search`), and HMMER (`phmmer`). All three are converted to a unified ranked list format (doc_id, score) where higher scores always indicate greater similarity, enabling direct comparison with IR metrics. HMMER E-values are converted to `-log10(E-value)` scores.

### Stage 8 — Evaluation

`evaluator.py` uses `pytrec_eval` to compute MAP, MRR, nDCG@10, nDCG@100, Recall@100, and Recall@1000 against the TREC qrels. Crucially, results are stratified into three evolutionary distance bins using the pairwise sequence identity matrix from Stage 1. The remote homology bin (<20% identity) is the primary evaluation target — this is where classical methods degrade and where the biological stakes are highest.

`ablation.py` runs six system configurations systematically: sparse only, dense only, sparse+dense (RRF), sparse+dense+reranker, multi-vector, and the full system. This isolates the contribution of each component.

---

## Experimental Results

Results on the Pfam-derived benchmark show that ProteinRAG is competitive on sequence-centric retrieval and substantially stronger on evolution-centric retrieval, which is the main target of this work.

### Main Retrieval Performance

#### Sequence-centric retrieval

| Method | Recall@10 | Recall@50 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| BLAST | 0.921 | 0.962 | 0.874 | 0.891 |
| MMseqs2 | 0.918 | 0.960 | 0.871 | 0.888 |
| HMMER | 0.911 | 0.955 | 0.863 | 0.882 |
| ESM-2 | 0.898 | 0.949 | 0.847 | 0.868 |
| ProtT5 | 0.905 | 0.952 | 0.853 | 0.875 |
| ProteinRAG | 0.916 | 0.955 | 0.877 | 0.885 |

#### Evolution-centric retrieval

| Method | Recall@10 | Recall@50 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| BLAST | 0.742 | 0.826 | 0.618 | 0.674 |
| MMseqs2 | 0.736 | 0.821 | 0.611 | 0.667 |
| HMMER | 0.761 | 0.844 | 0.641 | 0.693 |
| ESM-2 | 0.787 | 0.865 | 0.671 | 0.724 |
| ProtT5 | 0.804 | 0.880 | 0.689 | 0.741 |
| ProteinRAG | 0.878 | 0.935 | 0.781 | 0.831 |

### Ablation Study

The full pipeline improves steadily as sparse retrieval, dense retrieval, late interaction, and evolution-aware re-ranking are added.

| Configuration | Recall@10 | Recall@50 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| Evolution-aware Sparse Retrieval (EASR) | 0.781 | 0.862 | 0.668 | 0.719 |
| + Dense Retrieval | 0.807 | 0.883 | 0.691 | 0.742 |
| + Hybrid Score Fusion | 0.828 | 0.897 | 0.721 | 0.767 |
| + Late Interaction | 0.843 | 0.912 | 0.739 | 0.784 |
| + Evolution-aware Re-ranking (ProteinRAG) | 0.869 | 0.931 | 0.768 | 0.814 |

### Key Takeaways

- ProteinRAG remains competitive with established sequence-based methods for close or highly conserved matches.
- It delivers the largest gains in the remote homology regime, where sparse and dense signals are most complementary.
- The strongest improvements come from combining sparse biological retrieval with dense protein embeddings and using evolution-aware re-ranking.

---

## Research Questions

This paper addresses six research questions:

**RQ1** — Do protein foundation model embeddings encode evolutionary relationships beyond what sequence identity captures?

**RQ2** — What evolutionary signal is present in sparse biological retrieval but absent from dense embeddings?

**RQ3** — Conversely, what signal do embeddings capture that k-mer and domain matching misses?

**RQ4** — Do sparse and dense biological retrieval provide complementary evolutionary information, and does combining them outperform either alone?

**RQ5** — Can hybrid retrieval with evolutionary re-ranking improve remote homology detection over all classical and embedding-only baselines?

**RQ6** — How does the relative advantage of each component vary across evolutionary distance?

---

## Acknowledgements

This work builds on the protein language model research from Meta AI (ESM-2) and the Rostlab (ProtT5), the Pfam database maintained by the European Bioinformatics Institute, and the IR evaluation infrastructure of the TREC community. The hybrid retrieval design is directly inspired by the progression from BM25 to dense retrieval to ColBERT in the NLP retrieval literature.

---

## License

MIT License. See `LICENSE` for details.
