#!/usr/bin/env python3
"""Solve Game of 24 puzzles using Forest-of-Thought BFS search.

This is the main entry point for running the Game24 Forest-of-Thought solver.
It loads a local HuggingFace model, iterates over puzzles from the dataset,
and uses multi-tree BFS search to find arithmetic expressions that equal 24.

Usage:
    # Run with default settings (2 trees, greedy selection)
    python scripts/solve.py --model_path meta-llama/Meta-Llama-3-8B-Instruct

    # Run with more trees and self-correction
    python scripts/solve.py \\
        --model_path meta-llama/Meta-Llama-3-8B-Instruct \\
        --tree_num 4 --correction

    # Run CoT baseline
    python scripts/solve.py \\
        --model_path meta-llama/Meta-Llama-3-8B-Instruct \\
        --naive_run

    # Show all options
    python scripts/solve.py --help
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.pipeline import Pipeline
from src.search.bfs import forest_solve, naive_solve
from src.tasks import get_task

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Model
    parser.add_argument(
        "--backend",
        type=str,
        default="llama3_8b",
        help="Model backend identifier for log filenames (default: llama3_8b)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path or HuggingFace ID of the model checkpoint",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="game24",
        help="Task name (default: game24)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )

    # Task range
    parser.add_argument(
        "--task_start_index",
        type=int,
        default=0,
        help="Start puzzle index, inclusive (default: 0)",
    )
    parser.add_argument(
        "--task_end_index",
        type=int,
        default=96,
        help="End puzzle index, exclusive (default: 96)",
    )

    # Search
    parser.add_argument(
        "--naive_run",
        action="store_true",
        help="Use single-pass CoT baseline instead of BFS forest search",
    )
    parser.add_argument(
        "--correction",
        action="store_true",
        help="Enable post-hoc self-correction of LLM proposals",
    )
    parser.add_argument(
        "--prompt_sample",
        type=str,
        choices=["standard", "cot"],
        default="standard",
        help="Prompt style for naive_run mode (default: standard)",
    )
    parser.add_argument(
        "--method_select",
        type=str,
        choices=["sample", "greedy"],
        default="greedy",
        help="BFS candidate selection method (default: greedy)",
    )
    parser.add_argument(
        "--n_evaluate_sample",
        type=int,
        default=5,
        help="Number of evaluation samples per candidate (default: 5)",
    )
    parser.add_argument(
        "--n_select_sample",
        type=int,
        default=5,
        help="Number of candidates to keep after selection (default: 5)",
    )
    parser.add_argument(
        "--tree_num",
        type=int,
        default=2,
        help="Number of trees in the forest (default: 2)",
    )

    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    """Run the Game24 solver over the specified puzzle range."""
    logger.info("Loading model from %s ...", args.model_path)
    model = Pipeline(args.model_path, task=args.task)

    task = get_task(args.task)
    correct_num = 0
    logs: list[dict] = []

    log_file = (
        f"./logs/game24/{args.backend}_{args.temperature}_"
        f"naive_{args.prompt_sample}_sample_"
        f"start{args.task_start_index}_end{args.task_end_index}_"
        f"tree{args.tree_num}.json"
    )
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger.info("Results will be saved to %s", log_file)

    start_time = time.time()
    for i in range(args.task_start_index, args.task_end_index):
        logger.info("--- Puzzle %d ---", i + 1)

        if args.naive_run:
            ys, info, decode_counts = naive_solve(args, task, i, model, to_print=True)
        else:
            ys, info, decode_counts = forest_solve(args, task, i, model)

        if ys:
            correct_num += 1
            logger.info("Solution found: %s", ys)

        total_problems = args.task_end_index - args.task_start_index
        accuracy = correct_num / total_problems * 100
        logger.info(
            "Puzzle %d | correct: %d | accuracy: %.2f%%",
            i + 1,
            correct_num,
            accuracy,
        )

        total_time = time.time() - start_time
        info.update(
            {
                "idx": i,
                "correct_num": correct_num,
                "decode_counts": decode_counts,
                "total_time": total_time,
            }
        )
        logs.append(info)

        with open(log_file, "w") as f:
            json.dump(logs, f, indent=4)

    logger.info(
        "Finished. Total correct: %d / %d (%.2f%%)",
        correct_num,
        args.task_end_index - args.task_start_index,
        correct_num / (args.task_end_index - args.task_start_index) * 100,
    )


if __name__ == "__main__":
    args = parse_args()
    logger.info("Configuration: %s", args)
    run(args)
