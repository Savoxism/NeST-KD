import math


class NeSTConfig:
    """NeST-KD training configuration (paper App. C, Table 11).

    Defaults are the Qwen3-Embedding-0.6B -> MiniLMv2-L6-H384 pair (Table 1).
    `scripts/train_nest.sh` sets the models and cache paths of the other pairs.
    `pool_cap > 0` is NeST-Lite: the pool keeps every anchor plus a uniform draw of
    their neighbours, at most `pool_cap` texts per update (NeST-Lite uses 512).
    """

    student_model_name = "nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base"
    student_dtype = "float32"
    teacher_model_name = "Qwen/Qwen3-Embedding-0.6B"
    # "auto": the dtype stored in the teacher checkpoint (bfloat16 for Qwen3-Embedding,
    # float32 for BGE-M3), whatever the transformers version defaults to.
    teacher_dtype = "auto"

    # ---- Graph ---------------------------------------------------------------
    # N(j) is the directed teacher top-graph_k of j (self excluded). graph_k sets
    # both the neighbourhood and, through tau_j = (s(1) - s(k)) / log k, how sharp
    # each row target is.
    graph_k = 100

    # ---- Objective: L = row_weight * L_row + cal_weight * L_cal ---------------
    # cal_weight is lambda_aux. A row of L_row needs at least `min_support`
    # of its graph neighbours in the step's pool.
    cal_weight = 0.5
    row_weight = 1.0
    min_support = 2

    # ---- Pool ----------------------------------------------------------------
    pool_cap = 0  # 0: full pool (NeST-KD); 512: NeST-Lite

    # ---- Training setup ------------------------------------------------------
    batch_size = 64  # anchors per update
    epochs = 5
    max_length = 256
    learning_rate = 3e-5
    min_lr = 3e-6
    warmup_ratio = 0.06
    seed = 42
    num_workers = 4
    eval_every = 0  # 0: evaluate the final model only (paper protocol)

    train_data_path = "data/training_set/15k_train.csv"
    text_column = "text"
    cache_path = "cache/nest/qwen3_0_6b_to_minilmv2_h384/teacher_train.pt"
    nest_cache_path = "cache/nest/qwen3_0_6b_to_minilmv2_h384/graph.pt"
    pooling_method = "last_token"  # teacher pooling: last_token | cls
    normalize_cache = True
    cache_dtype = "float32"

    save_dir = "models/nest/qwen3_0_6b_to_minilmv2_h384/default"
    weights_dir = None

    def __init__(self, **kwargs):
        """Apply overrides onto the class defaults, then check the invariants.

        An unknown key is a typo, not a no-op, so it raises.
        """
        unknown = sorted(key for key in kwargs if not hasattr(self, key))
        if unknown:
            raise AttributeError(
                f"{type(self).__name__} got unknown option(s): {', '.join(unknown)}"
            )
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.validate()

    def validate(self):
        """Re-checkable invariants; `main.py` calls it again after CLI overrides."""
        if int(self.epochs) < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")
        if not math.isfinite(float(self.learning_rate)) or self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if int(self.graph_k) < 2:
            raise ValueError(f"graph_k must be at least 2, got {self.graph_k}")
        for name in ("cal_weight", "row_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        if self.cal_weight == 0 and self.row_weight == 0:
            raise ValueError("at least one of cal_weight and row_weight must be positive")
        if not 2 <= int(self.min_support) <= int(self.graph_k):
            raise ValueError(
                f"min_support must lie in [2, graph_k={self.graph_k}], got {self.min_support}"
            )
        if self.pooling_method not in ("last_token", "cls"):
            raise ValueError(f"unknown pooling_method {self.pooling_method!r}")
        if int(self.batch_size) < 2:
            raise ValueError("NeST-KD needs at least two anchors per batch")
        if int(self.pool_cap) < 0:
            raise ValueError(f"pool_cap must be >= 0, got {self.pool_cap}")
        if self.pool_cap and int(self.pool_cap) < int(self.batch_size):
            raise ValueError(
                f"pool_cap={self.pool_cap} is below the anchor batch ({self.batch_size}); "
                "every anchor must stay in the pool"
            )

    def __repr__(self):
        attrs = [f"{k}={v}" for k, v in self.to_dict().items()]
        return f"{self.__class__.__name__}({', '.join(attrs)})"

    def to_dict(self):
        values = {
            key: value
            for key, value in vars(type(self)).items()
            if not key.startswith("_") and not callable(value)
        }
        values.update(self.__dict__)
        return values
