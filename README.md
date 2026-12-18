# NeST-KD

Code for **Neighbor Co-Occurrence Alone Should Not Define Supervision in Embedding
Distillation** (ICLR 2027).

NeST-KD distills a teacher embedding model into a small student. Each update merges the
teacher neighbourhoods of the sampled anchors into one shared pool, encodes every distinct
text once, and matches the teacher's graded similarities within it. NeST-Lite caps the pool
at 512 texts.

This repository reproduces the NeST-KD and NeST-Lite rows of Tables 1, 3 and 4.

## Setup

```bash
uv sync                      # creates .venv with the versions pinned in uv.lock
```

`data/` holds the 15K training corpus and the nine evaluation sets. Models are
downloaded from the Hugging Face Hub on first use.

## Reproduce

```bash
# NeST-KD and NeST-Lite, all three pairs, seeds 42, 43, 44
bash scripts/run_main_tables.sh

# One method only
METHODS=nest bash scripts/run_main_tables.sh
METHODS=nest_lite bash scripts/run_main_tables.sh

# One run
SEED=42 bash scripts/train_nest.sh qwen3_0_6b_to_minilmv2_h384        # NeST-KD
SEED=42 bash scripts/train_nest_lite.sh qwen3_0_6b_to_minilmv2_h384   # NeST-Lite
```

The scripts use `.venv/bin/python` when it exists and `python3` otherwise; set
`PYTHON_BIN` to use another interpreter (for example after
`pip install -r requirements.txt` in your own environment). They fix
`OMP_NUM_THREADS=3`, since the Banking77 probe depends slightly on the thread count.

| Pair | Teacher → Student | Table |
|---|---|---|
| `qwen3_0_6b_to_minilmv2_h384` | Qwen3-Embedding-0.6B → MiniLMv2-L6-H384 | 1 |
| `bge_m3_to_minilmv2_h768` | BGE-M3 → MiniLMv2-L6-H768 | 3 |
| `qwen3_4b_to_bert_base` | Qwen3-Embedding-4B → BERT-base-uncased | 4 |

Scores are written to `outputs/<nest|nest_lite>/<pair>/seed<seed>/metrics.jsonl`, whose last
line holds `avg_in`, `avg_out`, `avg` and each task's score. Report the mean ± sample
standard deviation over the three seeds.

On one NVIDIA H200, a NeST-KD run takes 5–9 minutes and a NeST-Lite run 1–2 minutes;
the full sweep of 18 runs takes about 70 minutes.

## Hyperparameters

| | Value |
|---|---|
| Optimizer, LR / min LR | AdamW, $3 \times 10^{-5}$ / $3 \times 10^{-6}$; cosine decay, 6% warmup |
| Epochs, anchor batch size | 5, 64 (1,055 updates) |
| Max sequence length | 256 |
| Teacher neighbourhood $k$ | 100 (directed, self excluded) |
| Pool per update | NeST-KD: every anchor and its neighbours; NeST-Lite: at most 512 texts, all anchors kept |
| Loss weights | neighbourhood 1.0, $\lambda_{\text{aux}} = 0.5$ |
| Seeds | 42, 43, 44 |

## License

The code is released under the [MIT License](LICENSE). The datasets in `data/` come from
their original sources and remain under their own licenses.
