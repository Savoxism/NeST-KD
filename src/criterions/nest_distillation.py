"""NeST-KD loss: row-conditional matching on a step's pool, plus pool calibration.

    L = row_weight * L_row + cal_weight * L_cal

L_row   For every pool text j with at least `min_support` of its graph
        neighbours in the pool,
            KL( P^T_j|Omega_j || P^S_j|Omega_j ),   Omega_j = N(j) ∩ pool,
        where P^T_j is the teacher transition row of the graph (softmax at the
        row's own tau_j over N(j)) renormalized on Omega_j, and P^S_j is the
        student's softmax at the same tau_j over Omega_j. An anchor's Omega_i is
        its whole row, since its neighbours are always in the pool.
L_cal   For every anchor i, KL between the teacher's and the student's softmax
        over the whole pool (self excluded) at one temperature, the median tau_j.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.nest.policy import EPS_NORM


def _kl_rows(target: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Row-wise KL(target || q); columns with zero target contribute nothing."""
    positive = target > 0
    log_p = torch.where(
        positive, target.clamp_min(1e-12).log(), torch.zeros_like(target)
    )
    return torch.where(
        positive, target * (log_p - log_q), torch.zeros_like(target)
    ).sum(-1)


def _entropy(p: torch.Tensor) -> torch.Tensor:
    positive = p > 0
    return -torch.where(
        positive, p * p.clamp_min(1e-12).log(), torch.zeros_like(p)
    ).sum(-1)


class NeSTDistillation(nn.Module):
    def __init__(
        self,
        teacher_embeddings: torch.Tensor,
        transition_neighbors: torch.Tensor,
        transition_probs: torch.Tensor,
        row_temps: torch.Tensor,
        cal_temp: float,
        cal_weight: float = 0.5,
        row_weight: float = 1.0,
        min_support: int = 2,
    ):
        super().__init__()
        for name, value in (("cal_weight", cal_weight), ("row_weight", row_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        if cal_weight == 0 and row_weight == 0:
            raise ValueError("at least one of cal_weight and row_weight must be positive")
        if not math.isfinite(cal_temp) or cal_temp <= 0:
            raise ValueError(f"cal_temp must be finite and positive, got {cal_temp}")
        if int(min_support) < 2:
            raise ValueError(f"min_support must be >= 2, got {min_support}")

        n_items = int(teacher_embeddings.size(0))
        temps = row_temps.detach().float().reshape(-1)
        if temps.numel() != n_items or int(transition_neighbors.size(0)) != n_items:
            raise ValueError("graph arrays and teacher embeddings disagree on the corpus size")
        if not bool(torch.isfinite(temps).all()) or bool((temps <= 0).any()):
            raise ValueError("row_temps must be finite and positive")

        self.cal_weight = float(cal_weight)
        self.row_weight = float(row_weight)
        self.cal_temp = float(cal_temp)
        self.min_support = int(min_support)
        # Normalized once, in half precision: it only feeds cosines, and at corpus
        # scale it is the largest buffer the criterion owns.
        self.register_buffer(
            "teacher_bank",
            F.normalize(teacher_embeddings.float(), p=2, dim=-1, eps=EPS_NORM).half(),
            persistent=False,
        )
        self.register_buffer("row_neighbors", transition_neighbors.long(), persistent=False)
        self.register_buffer("row_probs", transition_probs.float(), persistent=False)
        self.register_buffer("row_temps", temps, persistent=False)

    def forward(
        self,
        pool_embeddings: torch.Tensor,
        pool_idx: torch.Tensor,
        anchor_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """pool_embeddings [P, d] student vectors of the pool texts, in pool order;
        pool_idx [P] sorted corpus indices; anchor_pos [B] anchor positions in pool_idx."""
        pool_norm = F.normalize(pool_embeddings.float(), p=2, dim=-1, eps=EPS_NORM)
        zero = pool_norm.new_zeros(())
        entries: list[tuple[str, torch.Tensor]] = [("pool_size", zero + pool_idx.numel())]

        loss_cal = zero
        if self.cal_weight > 0:
            loss_cal, cal_entries = self._calibration_loss(pool_norm, pool_idx, anchor_pos)
            entries += cal_entries
        loss_row = zero
        if self.row_weight > 0:
            loss_row, row_entries = self._row_loss(pool_norm, pool_idx, anchor_pos)
            entries += row_entries

        cal_term = self.cal_weight * loss_cal
        row_term = self.row_weight * loss_row
        total = cal_term + row_term
        for name, tensor in (("loss_cal", loss_cal), ("loss_row", loss_row)):
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(
                    f"NeST-KD non-finite {name}; encoder output finite="
                    f"{bool(torch.isfinite(pool_embeddings).all())}"
                )

        entries = [
            ("loss_total", total),
            ("loss_cal", loss_cal),
            ("loss_row", loss_row),
            ("loss_cal_weighted", cal_term),
            ("loss_row_weighted", row_term),
            ("row_share", row_term / total.clamp_min(1e-12)),
            *entries,
        ]
        # One device sync for every logged scalar.
        values = torch.stack([value.detach().float().reshape(()) for _, value in entries])
        return total, dict(zip((name for name, _ in entries), values.tolist()))

    def _calibration_loss(
        self,
        pool_norm: torch.Tensor,
        pool_idx: torch.Tensor,
        anchor_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        """L_cal: anchor-vs-pool softmax at the median bandwidth, self excluded."""
        student = pool_norm.index_select(0, anchor_pos) @ pool_norm.t() / self.cal_temp
        with torch.no_grad():
            teacher_pool = self.teacher_bank.index_select(0, pool_idx).float()
            teacher = (
                teacher_pool.index_select(0, anchor_pos) @ teacher_pool.t() / self.cal_temp
            )
            self_mask = torch.zeros_like(teacher, dtype=torch.bool)
            self_mask[torch.arange(anchor_pos.numel(), device=self_mask.device), anchor_pos] = True
            target = F.softmax(teacher.masked_fill(self_mask, float("-inf")), dim=-1)
        log_q = F.log_softmax(student.masked_fill(self_mask, float("-inf")), dim=-1)
        loss = _kl_rows(target, log_q).mean()
        return loss, [("cal_teacher_entropy", _entropy(target).mean())]

    def _row_loss(
        self,
        pool_norm: torch.Tensor,
        pool_idx: torch.Tensor,
        anchor_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        """L_row: every pool text whose observed neighbourhood Omega_j is large enough."""
        zero = pool_norm.new_zeros(())
        pool_size = pool_idx.numel()
        device = pool_idx.device
        # Every pool text is a candidate row centre.
        positions = torch.arange(pool_size, device=device)
        nodes = pool_idx

        with torch.no_grad():
            neighbors = self.row_neighbors.index_select(0, nodes)
            probs = self.row_probs.index_select(0, nodes)
            # Column of each graph neighbour in the pool (pool_idx is sorted).
            column = torch.searchsorted(pool_idx, neighbors.clamp_min(0)).clamp_max(
                pool_size - 1
            )
            present = (
                (neighbors >= 0)
                & (pool_idx[column] == neighbors)
                & (probs > 0)
                & (column != positions.unsqueeze(1))
            )
            target = torch.zeros(nodes.numel(), pool_size, device=device)
            target.scatter_add_(1, column, torch.where(present, probs, torch.zeros_like(probs)))
            exposed = target.sum(-1)  # teacher mass of row j that the pool observes
            allowed = target > 0
            usable = allowed.sum(-1) >= self.min_support

        if not bool(usable.any()):
            return zero, [(name, zero) for name in ("row_count", "row_eff_denom", "row_exposed_mass")]
        positions, nodes = positions[usable], nodes[usable]
        target, allowed, exposed = target[usable], allowed[usable], exposed[usable]
        tau = self.row_temps.index_select(0, nodes).unsqueeze(1)

        with torch.no_grad():
            # Renormalize the teacher row on Omega_j.
            target = target / target.sum(-1, keepdim=True).clamp_min(1e-12)

        student_cos = pool_norm.index_select(0, positions) @ pool_norm.t()
        log_q = F.log_softmax((student_cos / tau).masked_fill(~allowed, float("-inf")), dim=-1)
        loss = _kl_rows(target, log_q).mean()
        return loss, [
            ("row_count", zero + positions.numel()),
            ("row_eff_denom", allowed.sum(-1).float().mean()),
            ("row_exposed_mass", exposed.mean()),
        ]
