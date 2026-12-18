# NeST-KD

Code for **Neighbor Co-Occurrence Alone Should Not Define Supervision in Embedding
Distillation** (ICLR 2027).

**Neighborhood Similarity Transfer Knowledge Distillation (NeST-KD)** distills a teacher
text-embedding model into a compact student. Random mini-batches rarely contain several close
teacher neighbors of the same text, and putting neighbors in one batch does not tell the
student which of them is closer, or by how much. NeST-KD turns each mini-batch into a shared
pool of teacher neighborhoods and transfers the teacher's *graded* similarities within it.

![Overview of NeST-KD](img/overview.png)

*(a) A random mini-batch contains few teacher neighbors of each text. (b) NeST-KD merges the
sampled anchors and their teacher neighbors into one shared pool and encodes each distinct
text once. (c) The neighborhood loss supervises every eligible text in the pool; the auxiliary
loss compares each anchor with the whole pool.*

## Method

**Before training.** Embed the corpus once with the frozen teacher and cache the normalized
vectors. Let $s^T_{ju}$ and $s^S_{ju}$ be the teacher and student cosine similarities of texts
$j$ and $u$. For every text $j$, store its $k$ nearest teacher neighbors $N(j)$, excluding $j$
itself, and a temperature set by the spread of their similarities, where $s^T_{j,(r)}$ is the
$r$-th largest:

$$
\tau_j = \max \left( \frac{s^T_{j,(1)} - s^T_{j,(k)}}{\log k}, 10^{-6} \right)
$$

**1. Build the shared pool.** Sample a batch $B$ of anchors and take the union of the anchors
and their neighbors. The student encodes each distinct text in the pool once.

$$
P_B = B \cup \bigcup_{i \in B} N(i)
$$

**2. Match neighborhoods.** For each pooled text $j$, keep its teacher neighbors that are in the
pool, $C_j = N(j) \cap P_B$. Every text with at least two of them is supervised, whether or not
it was sampled as an anchor; call this set $R_B$. The teacher ($\alpha = T$) and the student
($\alpha = S$) share the temperature $\tau_j$:

$$
P^{\alpha}_j(u) = \frac{\exp(s^{\alpha}_{ju} / \tau_j)}{\sum_{v \in C_j} \exp(s^{\alpha}_{jv} / \tau_j)}, \quad u \in C_j
$$

$$
\mathcal{L}_{\mathrm{NeST}} = \frac{1}{\lvert R_B \rvert} \sum_{j \in R_B} D_{\mathrm{KL}} \left( P^T_j \parallel P^S_j \right)
$$

**3. Compare anchors with the whole pool.** The neighborhood loss never compares an anchor's
neighbors with the texts outside its neighborhood. The auxiliary loss does: $Q^T_i$ and $Q^S_i$
are the same softmax for anchor $i$, taken over all other pooled texts at a single temperature,
the median of $\tau_j$ over the corpus.

$$
\mathcal{L}_{\mathrm{aux}} = \frac{1}{\lvert B \rvert} \sum_{i \in B} D_{\mathrm{KL}} \left( Q^T_i \parallel Q^S_i \right)
$$

**4. Update the student** with the sum of the two losses. Gradients flow only through the
student embeddings, and inference needs only the student.

$$
\mathcal{L} = \mathcal{L}_{\mathrm{NeST}} + \lambda_{\mathrm{aux}} \mathcal{L}_{\mathrm{aux}}
$$

**NeST-Lite** caps the pool at 512 texts per update: it keeps every anchor and fills the rest
with a uniform random subset of their neighbors. The losses are unchanged.

| Step | Code |
|---|---|
| Teacher embeddings | [`src/cache_teacher.py`](src/cache_teacher.py) |
| Neighborhoods $N(j)$ and temperatures $\tau_j$ | [`src/nest/graph_builder.py`](src/nest/graph_builder.py) |
| Shared pool and the NeST-Lite cap | [`src/data_utils/nest_dataset.py`](src/data_utils/nest_dataset.py) |
| Both losses (`loss_row` and `loss_cal` in the logs) | [`src/criterions/nest_distillation.py`](src/criterions/nest_distillation.py) |
| Training step | [`src/distill/steps/nest.py`](src/distill/steps/nest.py) |

## Setup

```bash
uv sync                      # creates .venv with the versions pinned in uv.lock
```

`data/` holds the 15K training corpus and the nine evaluation sets. Models are
downloaded from the Hugging Face Hub on first use.

## Reproduce

This repository reproduces the NeST-KD and NeST-Lite rows of Tables 1, 3 and 4 of the paper.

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
| Teacher neighborhood $k$ | 100 (directed, self excluded) |
| Pool per update | NeST-KD: every anchor and its neighbors; NeST-Lite: at most 512 texts, all anchors kept |
| Loss weights | neighborhood 1.0, $\lambda_{\text{aux}} = 0.5$ |
| Seeds | 42, 43, 44 |

## License

The code is released under the [MIT License](LICENSE). The datasets in `data/` come from
their original sources and remain under their own licenses.
