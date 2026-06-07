# train.py — Main training + evaluation entry point with Hydra + W&B
import hydra, wandb
from omegaconf import DictConfig
import pandas as pd
from sparse_retriever.bio_bm25 import BioAwareBM25
from dense_retriever import DenseRetriever
from hybrid_fusion.hybrid_retriever import HybridRetriever
from re_ranker.reranker import EvolutionReranker
from evaluation.evaluator import build_run, evaluate, load_qrels, print_results_table
from evaluation.ablation import run_ablation

@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: DictConfig):
    wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity,
               config=dict(cfg), tags=cfg.wandb.tags)

    print("Loading data...")
    train_df  = pd.read_parquet(f"{cfg.data.splits_dir}/train.parquet")
    test_df   = pd.read_parquet(f"{cfg.data.splits_dir}/test.parquet")
    queries   = pd.read_parquet(f"{cfg.data.splits_dir}/queries.parquet")

    print("Building sparse index...")
    sparse = BioAwareBM25(k1=cfg.sparse.k1, b=cfg.sparse.b,
                          motif_boost=cfg.sparse.motif_boost,
                          domain_boost=cfg.sparse.domain_boost)
    sparse.index(train_df)
    sparse.save("models/bio_bm25.pkl")

    print("Building dense index...")
    dense = DenseRetriever(cfg.dense.model, cfg.dense.index_type, cfg.dense.nlist)
    dense.build_index(train_df, batch_size=cfg.dense.batch_size)
    dense.save("models/dense_index")

    print("Training re-ranker...")
    qrels = load_qrels(cfg.data.qrels)
    reranker = EvolutionReranker()
    reranker.fit(queries, train_df, pd.DataFrame([
        {"qid": qid, "did": did, "rel": rel}
        for qid, docs in qrels.items()
        for did, rel in docs.items()]))

    print("Running ablation study...")
    abl_df = run_ablation(queries, test_df, cfg.data.qrels, {
        "sparse":   sparse,
        "dense":    dense,
        "reranker": reranker,
    })
    print(abl_df.to_string())

    # Log to W&B
    wandb.log({"ablation": wandb.Table(dataframe=abl_df.reset_index())})
    # Log per-metric scalars for the full system row
    if "Full System" in abl_df.index:
        for metric, val in abl_df.loc["Full System"].items():
            wandb.log({metric: val})
    wandb.finish()

if __name__ == "__main__":
    main()