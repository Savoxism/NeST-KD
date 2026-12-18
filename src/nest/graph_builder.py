"""The teacher kNN graph NeST-KD distils from.

Built once per (teacher, corpus, graph_k) and cached. For every text j it stores
the neighbour list N(j) (directed teacher top-k, self excluded), the teacher
transition row

    P^T_j(u) = softmax_{u in N(j)}( s^T_ju / tau_j ),   tau_j = (s_j(1) - s_j(k)) / log k,

and tau_j. A step's pool and its supervised rows are derived from these arrays at
training time.
"""

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ARTIFACT_VERSION = 12

# A row whose k neighbours all tie in cosine is uniform at every temperature; the
# floor only keeps the division finite.
MIN_BANDWIDTH = 1e-6


def _knn_bandwidths(top_scores: np.ndarray, graph_k: int) -> np.ndarray:
    """tau_i = (s_i(1) - s_i(k)) / log k, read off the raw top-k.

    The k-th neighbour sits log k nats below the nearest, i.e. is k times less
    likely. Under s -> a*s + b the bandwidth scales by a and the softmax is
    shift-invariant, so every row is invariant to the teacher's cosine scale.
    """
    k_eff = min(int(graph_k), top_scores.shape[1])
    if k_eff < 2:
        raise ValueError(f"graph_k must retrieve at least 2 neighbours, got {k_eff}")
    span = top_scores[:, 0].astype(np.float64) - top_scores[:, k_eff - 1].astype(np.float64)
    return np.maximum(span / np.log(k_eff), MIN_BANDWIDTH)


def _fingerprint(embeddings: torch.Tensor) -> str:
    """Content hash, so a changed teacher, pooling or corpus never reuses a graph."""
    array = embeddings.detach().to(torch.float32).cpu().numpy()
    digest = hashlib.sha1(np.ascontiguousarray(array).tobytes())
    digest.update(str(array.shape).encode("utf-8"))
    return digest.hexdigest()


def _default_device(embeddings: torch.Tensor) -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else embeddings.device


def _without_tf32(run: Callable[[torch.device], object], device: torch.device, what: str):
    """Run on `device` with TF32 off, falling back to CPU on OOM.

    TF32 would drop the matmul to ~10 mantissa bits, and these cosines decide graph
    membership and bandwidths.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return run(device)
    except torch.cuda.OutOfMemoryError:
        print(f"NeST-KD {what}: out of memory on {device}, falling back to CPU")
        torch.cuda.empty_cache()
        return run(torch.device("cpu"))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _compute_topk_cosine(
    embeddings: torch.Tensor,
    k: int,
    chunk_size: int = 1024,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k cosine neighbours of every row, self excluded."""
    device = device or _default_device(embeddings)

    def _run(target: torch.device) -> tuple[np.ndarray, np.ndarray]:
        normalized = F.normalize(embeddings.float(), p=2, dim=-1).to(target)
        n_items = normalized.size(0)
        if n_items < 2:
            raise ValueError(f"top-k cosine needs at least two corpus items, got {n_items}")
        # At most n_items - 1, so the masked diagonal can never be selected.
        k_eff = min(int(k), n_items - 1)
        all_indices, all_scores = [], []
        for start in tqdm(range(0, n_items, chunk_size), desc="NeST-KD top-k cosine"):
            end = min(start + chunk_size, n_items)
            sims = normalized[start:end] @ normalized.T
            sims[
                torch.arange(end - start, device=target),
                torch.arange(start, end, device=target),
            ] = -float("inf")
            scores, indices = torch.topk(sims, k=k_eff, dim=-1)
            all_indices.append(indices.cpu().numpy().astype(np.int64))
            all_scores.append(scores.cpu().numpy().astype(np.float32))
        return np.concatenate(all_indices), np.concatenate(all_scores)

    return _without_tf32(_run, device, "top-k cosine")


def _build_transition(
    top_indices: np.ndarray,
    top_scores: np.ndarray,
    graph_k: int,
    row_temps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour table [N, k] and teacher transition rows [N, k] at tau_j."""
    neighbors = top_indices[:, :graph_k].astype(np.int64)
    scores = top_scores[:, :graph_k].astype(np.float64)
    temps = np.asarray(row_temps, dtype=np.float64)
    probs = np.empty(scores.shape, dtype=np.float32)
    for i in range(scores.shape[0]):
        centered = scores[i] - scores[i].max()
        weights = np.exp(centered / float(temps[i]))
        probs[i] = weights / max(float(weights.sum()), 1e-12)
    return neighbors, probs


def _graph_stats(neighbors: np.ndarray, probs: np.ndarray, row_temps: np.ndarray) -> dict:
    n_items = neighbors.shape[0]
    indegree = np.bincount(neighbors.reshape(-1), minlength=n_items)
    p = probs.astype(np.float64)
    entropy = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(axis=1)
    support = (p > 0).sum(axis=1)
    top1 = p.max(axis=1)
    return {
        "n_items": int(n_items),
        "graph_k": int(neighbors.shape[1]),
        "indegree_p50": float(np.percentile(indegree, 50)),
        "indegree_max": float(indegree.max()),
        "row_temp_p50": float(np.median(row_temps)),
        "row_temp_min": float(row_temps.min()),
        "row_temp_max": float(row_temps.max()),
        "target_kl_uniform": float((np.log(np.maximum(support, 1)) - entropy).mean()),
        "target_top1": float(top1.mean()),
    }


def _metadata_matches(artifact: dict, metadata: dict) -> tuple[bool, str]:
    cached = artifact.get("metadata", {})
    for key, value in metadata.items():
        if cached.get(key) != value:
            return False, f"{key}: cached={cached.get(key)!r} requested={value!r}"
    return True, ""


def build_or_load_nest_artifact(
    teacher_embeddings: torch.Tensor,
    cache_path: str,
    graph_k: int,
) -> dict:
    """Build the graph, or load it when its metadata matches this teacher and k."""
    n_items = int(teacher_embeddings.size(0))
    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "n_items": n_items,
        "graph_k": int(graph_k),
        "bandwidth": "knn",
        "knn_mode": "directed",
        "neighbor_source": "teacher",
        "teacher_fingerprint": _fingerprint(teacher_embeddings),
    }

    artifact_path = Path(cache_path)
    if artifact_path.exists():
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        matches, reason = _metadata_matches(artifact, metadata)
        if matches:
            print(f"Loaded NeST-KD graph from: {artifact_path}")
            _print_graph_summary(artifact.get("graph_stats", {}))
            return artifact
        print(f"NeST-KD graph config mismatch, rebuilding: {artifact_path} ({reason})")
    if str(artifact_path.parent):
        os.makedirs(artifact_path.parent, exist_ok=True)

    top_indices, top_scores = _compute_topk_cosine(
        teacher_embeddings, k=graph_k, device=_default_device(teacher_embeddings)
    )
    row_temps = _knn_bandwidths(top_scores, graph_k)
    neighbors, probs = _build_transition(top_indices, top_scores, graph_k, row_temps)
    graph_stats = _graph_stats(neighbors, probs, row_temps)
    artifact = {
        "transition_neighbors": torch.from_numpy(neighbors),
        "transition_probs": torch.from_numpy(probs),
        "row_temps": torch.from_numpy(row_temps.astype(np.float32)),
        "graph_stats": graph_stats,
        "metadata": metadata,
    }
    torch.save(artifact, artifact_path)
    print(f"Saved NeST-KD graph to: {artifact_path}")
    _print_graph_summary(graph_stats)
    return artifact


def _print_graph_summary(stats: dict) -> None:
    if not stats:
        return
    print(
        f"NeST-KD graph: n={stats.get('n_items')} k={stats.get('graph_k')} "
        f"tau_p50={float(stats.get('row_temp_p50', 0.0)):.4f} "
        f"KL(p||uniform)={float(stats.get('target_kl_uniform', 0.0)):.4f} "
        f"top1={float(stats.get('target_top1', 0.0)):.4f}"
    )
