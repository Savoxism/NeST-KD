"""NeST-KD's dataset and collate: a step's anchors and the pool they expand to.

The dataset yields corpus positions only. The collate turns a batch of anchors
into the step's pool -- the anchors plus their graph neighbours, deduplicated --
and encodes each pool text once, grouped by length so a chunk pads to its own
longest member.

NeST-Lite caps the pool at `pool_cap` texts: every anchor is kept, plus a uniform
draw of the remaining neighbours.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from src.nest.policy import ENCODE_CHUNK_SIZE, PAD_TO_MULTIPLE_OF


class NeSTAnchorDataset(Dataset):
    """Corpus positions of the deduplicated anchor texts."""

    def __init__(self, n_items: int):
        self.n_items = int(n_items)

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, idx: int) -> dict:
        return {"idx": int(idx)}


class NeSTCollate:
    """Pool construction and length-bucketed encoding for one step.

    Output, with P the pool size and B the number of anchors:

        idx           [B]    corpus indices of the anchors
        pool_idx      [P]    sorted corpus indices of the pool
        anchor_pos    [B]    position of each anchor in pool_idx
        pool_chunks          tokenized pool texts in encode order
        pool_inverse  [P]    encode row of each pool position
    """

    def __init__(
        self,
        tok_student,
        max_len: int,
        corpus_texts: list[str],
        neighbors: np.ndarray,
        pool_cap: int = 0,
        pool_seed: int = 0,
        encode_chunk_size: int = ENCODE_CHUNK_SIZE,
        pad_to_multiple_of: int = PAD_TO_MULTIPLE_OF,
    ):
        self.neighbors = np.ascontiguousarray(neighbors, dtype=np.int64)
        self.pool_cap = int(pool_cap)
        self.pool_seed = int(pool_seed)
        self.encode_chunk_size = int(encode_chunk_size)
        self.pad_to_multiple_of = int(pad_to_multiple_of)
        self.pad_id = tok_student.pad_token_id
        if self.pad_id is None:
            raise ValueError("student tokenizer has no pad_token_id")
        # Every corpus text is tokenized once, up front.
        encoded = tok_student(
            [str(text) for text in corpus_texts], max_length=max_len, truncation=True
        )["input_ids"]
        self.corpus_ids = [np.asarray(ids, dtype=np.int64) for ids in encoded]
        self.corpus_len = np.asarray([ids.size for ids in self.corpus_ids], dtype=np.int64)
        if self.neighbors.shape[0] != len(self.corpus_ids):
            raise ValueError(
                f"graph has {self.neighbors.shape[0]} rows but the corpus has "
                f"{len(self.corpus_ids)} texts"
            )

    def _pad(self, nodes: np.ndarray) -> dict[str, torch.Tensor]:
        rows = [self.corpus_ids[int(node)] for node in nodes]
        width = max(ids.size for ids in rows)
        if self.pad_to_multiple_of > 1:
            multiple = self.pad_to_multiple_of
            width = ((width + multiple - 1) // multiple) * multiple
        input_ids = np.full((len(rows), width), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(rows), width), dtype=np.int64)
        for row, ids in enumerate(rows):
            input_ids[row, : ids.size] = ids
            attention_mask[row, : ids.size] = 1
        return {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attention_mask),
        }

    def _cap_pool(self, idx: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        """NeST-Lite: at most `pool_cap` texts, every anchor plus a uniform draw of the rest.

        Seeded from (pool_seed, the batch), so the capped pool is a pure function of
        the anchors and identical in every dataloader worker.
        """
        pool = np.unique(nodes)
        if pool.size <= self.pool_cap:
            return pool
        extra = np.setdiff1d(pool, idx, assume_unique=False)
        rng = np.random.default_rng([self.pool_seed, 2, *(int(i) for i in idx)])
        keep = rng.choice(extra, size=self.pool_cap - np.unique(idx).size, replace=False)
        return np.concatenate([idx, keep])

    def __call__(self, batch: list[dict]) -> dict:
        idx = np.asarray([item["idx"] for item in batch], dtype=np.int64)
        rows = self.neighbors[idx]
        nodes = np.concatenate([idx, rows[rows >= 0]])
        if self.pool_cap > 0:
            nodes = self._cap_pool(idx, nodes)
        pool_idx = np.unique(nodes)
        anchor_pos = np.searchsorted(pool_idx, idx)

        # Encode in length order; pool_inverse maps back to pool order.
        order = np.argsort(self.corpus_len[pool_idx], kind="stable")
        pool_inverse = np.empty(order.size, dtype=np.int64)
        pool_inverse[order] = np.arange(order.size, dtype=np.int64)
        ordered = pool_idx[order]
        pool_chunks = [
            self._pad(ordered[start : start + self.encode_chunk_size])
            for start in range(0, ordered.size, self.encode_chunk_size)
        ]
        return {
            "idx": torch.from_numpy(idx),
            "pool_idx": torch.from_numpy(pool_idx),
            "anchor_pos": torch.from_numpy(anchor_pos),
            "pool_chunks": pool_chunks,
            "pool_inverse": torch.from_numpy(pool_inverse),
        }
