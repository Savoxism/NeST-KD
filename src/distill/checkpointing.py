"""Final student weights (`<weights_dir or save_dir>/student_epoch_<E>.pt`). Idempotent per epoch.

Reads from the distiller context: config, model_student, `_saved_student_weight_epochs`.
"""

import os
import shutil
import tempfile
from pathlib import Path

import torch


def save_student_weights(ctx, epoch: int):
    weights_dir = ctx.config.weights_dir or ctx.config.save_dir
    if not weights_dir:
        print("No weights_dir or save_dir: the final student is not saved")
        return
    if epoch in ctx._saved_student_weight_epochs:
        print(
            f"Student weights for epoch {epoch + 1} already saved; "
            "skipping duplicate."
        )
        return

    destination_dir = Path(weights_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"student_epoch_{epoch + 1}.pt"
    destination_tmp = destination.with_suffix(".pt.tmp")
    payload = {
        "epoch": epoch + 1,
        "student_model_name": ctx.config.student_model_name,
        "teacher_model_name": ctx.config.teacher_model_name,
        "model_state_dict": ctx.model_student.state_dict(),
    }

    local_dir = Path(ctx.config.save_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    file_descriptor, local_tmp_name = tempfile.mkstemp(
        prefix=f".student_epoch_{epoch + 1}_",
        suffix=".pt",
        dir=local_dir,
    )
    os.close(file_descriptor)
    local_tmp = Path(local_tmp_name)

    try:
        torch.save(payload, local_tmp)
        shutil.copy2(local_tmp, destination_tmp)
        os.replace(destination_tmp, destination)
        if not destination.is_file() or destination.stat().st_size == 0:
            raise OSError(
                f"Saved student weights are missing or empty: {destination}"
            )
    finally:
        local_tmp.unlink(missing_ok=True)
        destination_tmp.unlink(missing_ok=True)

    print(f"Student weights saved: {destination}")
    ctx._saved_student_weight_epochs.add(epoch)
