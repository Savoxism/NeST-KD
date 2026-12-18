"""NeST-KD / NeST-Lite setup: anchor deduplication, the teacher graph, the pool, the criterion."""

import numpy as np
import pandas as pd
import torch

from src.criterions.nest_distillation import NeSTDistillation
from src.data_utils.nest_dataset import NeSTAnchorDataset, NeSTCollate
from src.nest.graph_builder import build_or_load_nest_artifact


def dedup_anchor_texts(df: pd.DataFrame, column: str) -> list[str]:
    """The corpus texts with exact duplicates dropped (first occurrence kept).

    Two identical texts have cosine 1 under every parameter setting, so a duplicate
    is a column with no gradient that still takes a pool slot. Graph node i is
    dataset row i of the returned list.
    """
    if column not in df.columns:
        raise ValueError(f"training data has no {column!r} column (have {list(df.columns)})")
    texts = df[column].astype(str)
    duplicated = texts.duplicated(keep="first").to_numpy()
    keep = np.flatnonzero(~duplicated)
    if duplicated.any():
        print(
            f"Corpus dedup on {column!r}: {len(df)} -> {keep.size} rows "
            f"({int(duplicated.sum())} exact duplicates removed)"
        )
    return texts.iloc[keep].tolist()


def build_data(ctx, anchor_texts: list[str], teacher_cls: torch.Tensor):
    """Build or load the graph, then the anchor dataset and the pool collate."""
    cfg = ctx.config
    ctx.nest_artifact = build_or_load_nest_artifact(
        teacher_embeddings=teacher_cls,
        cache_path=cfg.nest_cache_path,
        graph_k=cfg.graph_k,
    )
    neighbors = ctx.nest_artifact["transition_neighbors"].numpy()
    dataset = NeSTAnchorDataset(len(anchor_texts))
    collate_fn = NeSTCollate(
        ctx.tok_student,
        cfg.max_length,
        corpus_texts=anchor_texts,
        neighbors=neighbors,
        pool_cap=cfg.pool_cap,
        # The capped draw moves with the training seed.
        pool_seed=int(cfg.seed),
    )
    degree = (neighbors >= 0).sum(axis=1)
    print(
        f"NeST-KD pool: {cfg.batch_size} anchors plus their graph rows "
        f"(row width mean={degree.mean():.1f} min={int(degree.min())})"
    )
    if cfg.pool_cap > 0:
        print(f"NeST-Lite: at most {cfg.pool_cap} texts per update, every anchor kept")
    return dataset, collate_fn


def build_criterion(ctx, config) -> NeSTDistillation:
    artifact = ctx.nest_artifact
    row_temps = artifact["row_temps"]
    # The calibration temperature is the graph's median row bandwidth.
    config.cal_temp = float(row_temps.median())
    criterion = NeSTDistillation(
        teacher_embeddings=ctx.teacher_cls_all,
        transition_neighbors=artifact["transition_neighbors"],
        transition_probs=artifact["transition_probs"],
        row_temps=row_temps,
        cal_temp=config.cal_temp,
        cal_weight=config.cal_weight,
        row_weight=config.row_weight,
        min_support=config.min_support,
    ).to(ctx.device_s)
    print(
        f"NeST-KD criterion: cal_weight={config.cal_weight} row_weight={config.row_weight} "
        f"cal_temp={config.cal_temp:.4f} min_support={config.min_support}"
    )
    return criterion
