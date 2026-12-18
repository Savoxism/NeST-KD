"""NeST-KD / NeST-Lite entry point: `python main.py [flags]` (see `scripts/train_nest.sh`)."""

import argparse
import sys

from config import NeSTConfig


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="NeST-KD")
    parser.add_argument("--train_data", type=str, default=None)
    parser.add_argument("--student_model", type=str, default=None)
    parser.add_argument("--teacher_model", type=str, default=None)
    parser.add_argument("--pooling_method", choices=["last_token", "cls"], default=None,
                        help="Teacher pooling (last_token for Qwen3, cls for BGE-M3)")
    parser.add_argument("--batch_size", type=int, default=None, help="Anchors per update")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None,
                        help="Evaluate every N epochs; 0 evaluates the final model only")

    parser.add_argument("--graph_k", type=int, default=None, help="Teacher neighbourhood width k")
    parser.add_argument("--cal_weight", type=float, default=None, help="lambda_aux")
    parser.add_argument("--row_weight", type=float, default=None,
                        help="Weight of the neighbourhood loss")
    parser.add_argument("--pool_cap", type=int, default=None,
                        help="Max texts per update; 0 = full pool (NeST-KD), 512 = NeST-Lite")

    parser.add_argument("--cache_path", type=str, default=None, help="Teacher embedding cache")
    parser.add_argument("--nest_cache_path", type=str, default=None, help="Teacher graph cache")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--weights_dir", type=str, default=None,
                        help="Directory for the final student weights (default: save_dir)")
    parser.add_argument("--prepare_cache_only", action="store_true",
                        help="Build the teacher cache and graph, then exit")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


# CLI flag -> config attribute, applied only when given.
_OVERRIDES = {
    "train_data": "train_data_path",
    "student_model": "student_model_name",
    "teacher_model": "teacher_model_name",
    "pooling_method": "pooling_method",
    "batch_size": "batch_size",
    "epochs": "epochs",
    "lr": "learning_rate",
    "max_length": "max_length",
    "eval_every": "eval_every",
    "graph_k": "graph_k",
    "cal_weight": "cal_weight",
    "row_weight": "row_weight",
    "pool_cap": "pool_cap",
    "cache_path": "cache_path",
    "nest_cache_path": "nest_cache_path",
    "save_dir": "save_dir",
    "weights_dir": "weights_dir",
    "seed": "seed",
}


def get_config(args) -> NeSTConfig:
    config = NeSTConfig()
    for arg, attr in _OVERRIDES.items():
        value = getattr(args, arg)
        if value is not None:
            setattr(config, attr, value)
    if config.eval_every < 0:
        raise ValueError("--eval_every must be non-negative")
    config.validate()
    return config


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else list(argv))
    config = get_config(args)

    print("\n" + "=" * 70)
    print("NeST-KD configuration:")
    print("=" * 70)
    for k, v in config.to_dict().items():
        print(f"  {k:25s} : {v}")
    print("=" * 70 + "\n")

    from distiller import KnowledgeDistiller

    distiller = KnowledgeDistiller(config)
    if args.prepare_cache_only:
        print(f"Teacher cache and graph ready: {config.cache_path}, {config.nest_cache_path}")
        return
    distiller.train()


if __name__ == "__main__":
    main()
