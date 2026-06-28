#!/usr/bin/env python3
"""
Evaluate UnoGrasp predictions on UnoBench test set.

Usage:
    python benchmarks/unobench/run_eval.py \
        --pred_path benchmarks/unobench/results/predictions.jsonl \
        --gt_path benchmarks/unobench/data/test_GT_small.json \
        --npz_root benchmarks/unobench/data/annotations

Reports SR-P, SR-R, SR-F1 per difficulty level and overall.
"""

import sys
import os

# Add UnoGrasp evaluation code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../UnoGrasp/unograsp/evaluation'))

from evaluate_nlp import main as eval_main, parse_args

if __name__ == "__main__":
    args = parse_args()
    eval_main(args.pred_path, args.gt_path, args.npz_root, args.dataset_type)
