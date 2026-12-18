import os
import warnings
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Inference batch. 64 was the training batch size carried over; with a p95 length
# of ~34 tokens it leaves the GPU idle on a forward-only pass.
EVAL_BATCH_SIZE = 256

# Iterations for the linear probe. The probe is a measuring instrument, not part
# of the method, so the ceiling is fixed: a fit that has not converged by here is
# reported and used as it stands. Refitting a hard case at a higher ceiling would
# make the instrument depend on the student being measured, which is exactly what
# a probe must not do.
CLASSIFIER_MAX_ITER = 200

# Pre-tokenized, length-sorted batches, keyed by (file, tokenizer, max_len, batch).
# Evaluation runs the same files every epoch against a changing student, so the
# tokenization is identical every time and was being redone on the main thread --
# where, with no DataLoader workers, it blocked the GPU.
_BATCH_CACHE: dict[tuple, list[dict]] = {}


def _tokenizer_key(tokenizer) -> tuple:
    # No `id()`: CPython reuses the id of a collected object, so a second
    # tokenizer could land on a freed entry's key and read another tokenizer's
    # token ids. The remaining fields identify the vocabulary, which is the only
    # thing the cached encoding depends on.
    return (
        type(tokenizer).__name__,
        getattr(tokenizer, "name_or_path", None),
        getattr(tokenizer, "vocab_size", None),
    )


def _pad(rows: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(row) for row in rows)
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for position, row in enumerate(rows):
        ids[position, : len(row)] = row
        mask[position, : len(row)] = 1
    return torch.from_numpy(ids), torch.from_numpy(mask)


def _sorted_batches(
    file_path: str,
    text_columns: tuple[str, ...],
    label_column: str,
    label_dtype: torch.dtype,
    tokenizer,
    max_len: int,
    batch_size: int = EVAL_BATCH_SIZE,
) -> list[dict]:
    """Tokenize once, sort by length, and batch.

    Sorting cuts padding waste from ~2.8x to ~1.0x at these length distributions.
    The order is never restored, and it does not need to be: every metric
    downstream (Spearman, average precision, accuracy, F1, and the logistic probe)
    is invariant to the order of examples, and labels travel inside the same
    batches as the texts they belong to. With a correct attention mask the padding
    width does not enter the encoder's output either, so this is a speed change
    and not a numerical one.
    """
    key = (str(file_path), text_columns, _tokenizer_key(tokenizer), max_len, batch_size)
    cached = _BATCH_CACHE.get(key)
    if cached is not None:
        return cached

    full_path = BASE_DIR / file_path if not os.path.isabs(file_path) else file_path
    frame = pd.read_csv(full_path)
    pad_id = getattr(tokenizer, "pad_token_id", None) or 0

    # One batched call per column: fast tokenizers parallelize this in Rust, which
    # per-batch calls from a collate function never get to use.
    encoded = [
        tokenizer(
            frame[column].astype(str).tolist(), truncation=True, max_length=max_len
        )["input_ids"]
        for column in text_columns
    ]
    labels = torch.tensor(frame[label_column].tolist(), dtype=label_dtype)

    lengths = np.max([[len(row) for row in column] for column in encoded], axis=0)
    order = np.argsort(lengths, kind="stable")

    batches = []
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        batch = {"labels": labels[index]}
        for position, column in enumerate(encoded):
            ids, mask = _pad([column[int(i)] for i in index], pad_id)
            batch[f"input_ids{position + 1}"] = ids
            batch[f"attention_mask{position + 1}"] = mask
        batches.append(batch)

    _BATCH_CACHE[key] = batches
    return batches


@contextmanager
def _evaluating(model):
    """Put the model in eval mode and put it back the way it was found.

    The three task functions used to end with an unconditional `model.train()`,
    which is wrong for the final test evaluation -- the model is already in eval
    mode there and has no business being switched back.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        if was_training:
            model.train()


def eval_sts(model, eval_loader):
    preds, labels = [], []
    device = model.device

    with (
        torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=torch.cuda.is_available()
        ),
        torch.no_grad(),
    ):
        for batch in tqdm(eval_loader):
            input_ids1 = batch["input_ids1"].to(device)
            attn1 = batch["attention_mask1"].to(device)
            input_ids2 = batch["input_ids2"].to(device)
            attn2 = batch["attention_mask2"].to(device)
            label = batch["labels"]

            out1 = model(input_ids=input_ids1, attention_mask=attn1)
            out2 = model(input_ids=input_ids2, attention_mask=attn2)

            # The student is read at its first token.
            emb1 = out1.last_hidden_state[:, 0, :]
            emb2 = out2.last_hidden_state[:, 0, :]

            # cosine similarity
            sim = F.cosine_similarity(emb1, emb2)
            score = (sim + 1) * 2.5  # scale [-1,1] -> [0,5]

            preds.extend(score.cpu().numpy())
            labels.extend(label.numpy())

    spearman_corr, _ = spearmanr(preds, labels)
    print(f"Spearman: {spearman_corr:.4f}")

    return spearman_corr


def eval_sts_task(model, path_list, tokenizer):
    print(" eval_sts_task")
    results = {}
    # Restore whatever mode the caller had, rather than assuming training. The
    # final test evaluation runs with the model already in eval mode, and putting
    # it back into train mode there was silently wrong.
    with _evaluating(model):
        for path in path_list:
            print(path)
            results[path] = eval_sts(
                model,
                _sorted_batches(
                    path,
                    ("sentence1", "sentence2"),
                    "score",
                    torch.float,
                    tokenizer,
                    max_len=128,
                ),
            )
    return results


def eval_cls(model, eval_loader):
    preds, labels = [], []
    device = model.device

    with torch.amp.autocast(
        "cuda", dtype=torch.float16, enabled=torch.cuda.is_available()
    ):
        with torch.no_grad():
            for batch in tqdm(eval_loader):
                input_ids1 = batch["input_ids1"].to(device)
                attn1 = batch["attention_mask1"].to(device)
                label = batch["labels"]

                out1 = model(input_ids=input_ids1, attention_mask=attn1)

                # The student is read at its first token.
                emb1 = out1.last_hidden_state[:, 0, :]

                preds.append(emb1.float().cpu().numpy())
                labels.append(label.numpy())

    # Concatenated blocks, not a list of N single-row arrays. The probe below
    # converts whatever it is given into one 2-D array anyway, and doing that
    # from ~10k separate arrays is the slow way to reach the same matrix.
    if not preds:
        return np.empty((0, 0), dtype=np.float32), np.empty(0)
    return np.concatenate(preds, axis=0), np.concatenate(labels, axis=0)


def _normalized_text_keys(dataset):
    return {" ".join(str(text).strip().casefold().split()) for text in dataset["text"]}


@cache
def _validate_classification_pair(train_path, eval_path):
    """Warn (once per pair) if the probe's train split shares texts with the test split."""
    train_frame = pd.read_csv(BASE_DIR / train_path)
    eval_frame = pd.read_csv(BASE_DIR / eval_path)
    overlap = _normalized_text_keys(train_frame) & _normalized_text_keys(eval_frame)
    if overlap:
        warnings.warn(
            f"Published test split {Path(eval_path).stem} has normalized-text "
            f"overlap with its train split: {len(overlap)} texts.",
            RuntimeWarning,
            stacklevel=2,
        )


def eval_classification_task(model, path_list, tokenizer):
    print(" eval classifier")

    results = {}
    with _evaluating(model):
        for train_path, dev_path in path_list:
            print(dev_path)
            _validate_classification_pair(train_path, dev_path)
            train_batches = _sorted_batches(
                train_path, ("text",), "label", torch.long, tokenizer, max_len=512
            )
            eval_batches = _sorted_batches(
                dev_path, ("text",), "label", torch.long, tokenizer, max_len=512
            )

            X_train, y_train = eval_cls(model, train_batches)
            X_test, y_test = eval_cls(model, eval_batches)

            # lbfgs on 77 classes was taking ~7 s per epoch at max_iter=200, on
            # the CPU, in series with the GPU work -- more than a third of the
            # whole evaluation. Most probes converge well inside that ceiling, but
            # not all of them do (banking77 can miss it), so the
            # non-convergence is printed rather than swallowed: a silently
            # under-fit probe must not be mistaken for a weaker student.
            clf = LogisticRegression(
                random_state=42,
                max_iter=CLASSIFIER_MAX_ITER,
                verbose=0,
            )
            # Record the warning instead of escalating it. `simplefilter("error")`
            # raises from inside the solver loop, before `coef_` is assigned, so the
            # estimator caught there is unfitted -- and the retry it triggered ran at
            # the same ceiling and inside the same escalating context, so a probe
            # that missed 200 iters raised a second time with nothing to catch it and
            # took the whole final evaluation down after training had completed.
            # Letting the fit finish keeps the probe usable and identical across runs.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(X_train, y_train)
            if any(issubclass(entry.category, ConvergenceWarning) for entry in caught):
                print(
                    f"  probe did not converge in {CLASSIFIER_MAX_ITER} iters for "
                    f"{Path(dev_path).stem}; scoring with the fit as it stands"
                )
            y_pred = clf.predict(X_test)

            scores = {}
            accuracy = accuracy_score(y_test, y_pred)
            scores["accuracy"] = accuracy
            f1 = f1_score(y_test, y_pred, average="macro")
            scores["f1"] = f1
            print(scores)
            results[dev_path] = scores

    return results


def eval_pair(model, eval_loader):
    preds, labels = [], []
    device = model.device

    with torch.amp.autocast(
        "cuda", dtype=torch.float16, enabled=torch.cuda.is_available()
    ):
        with torch.no_grad():
            for batch in tqdm(eval_loader):
                input_ids1 = batch["input_ids1"].to(device)
                attn1 = batch["attention_mask1"].to(device)
                input_ids2 = batch["input_ids2"].to(device)
                attn2 = batch["attention_mask2"].to(device)
                label = batch["labels"]

                out1 = model(input_ids=input_ids1, attention_mask=attn1)
                out2 = model(input_ids=input_ids2, attention_mask=attn2)

                # The student is read at its first token.
                emb1 = out1.last_hidden_state[:, 0, :]
                emb2 = out2.last_hidden_state[:, 0, :]

                # cosine similarity
                sim = F.cosine_similarity(emb1, emb2)
                score = (sim + 1) / 2

                preds.extend(score.cpu().numpy())
                labels.extend(label.numpy())

    # Average precision needs no classification threshold (paper App. C.3).
    metric = {"average_precision": average_precision_score(np.asarray(labels), np.asarray(preds))}
    print(metric)

    return metric


def eval_pair_task(model, path_list, tokenizer):
    print(" eval_pair_task")
    results = {}
    with _evaluating(model):
        for path in path_list:
            print(path)
            batches = _sorted_batches(
                path,
                ("sentence1", "sentence2"),
                "label",
                torch.float,
                tokenizer,
                max_len=128,
            )
            results[path] = eval_pair(model, batches)
    return results


# Test sets of the nine benchmarks (paper App. C.3).
test_cls_tasks = [
    (
        "data/main_clf_train/banking77_train.csv",
        "data/main_test/banking77_test.csv",
    ),
    (
        "data/main_clf_train/emotion_train.csv",
        "data/main_test/emotion_test.csv",
    ),
    (
        "data/main_clf_train/tweet_train.csv",
        "data/main_test/tweet_test.csv",
    ),
]

test_sts_tasks = [
    "data/main_test/sick_test.csv",
    "data/main_test/sts12_test.csv",
    "data/main_test/stsb_test.csv",
]

test_pair_tasks = [
    "data/main_test/mrpc_test.csv",
    "data/main_test/scitail_test.csv",
    "data/main_test/wic_test.csv",
]
