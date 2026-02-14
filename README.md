# Game24 Forest-of-Thought Solver

> Solve Game of 24 puzzles using multi-tree BFS search with LLM-guided proposal generation, value-based pruning, and optional self-correction.

## Overview

### What is this?

This project uses a **Forest-of-Thought** approach to solve the classic "Game of 24" — a mathematical puzzle where you must combine four numbers using basic arithmetic (+, −, ×, ÷) to make exactly 24. Instead of relying on a single chain of reasoning, it runs multiple search trees in parallel, each exploring different solution paths by shuffling the input number order.

### Why use this?

A single LLM call often fails at combinatorial reasoning tasks like Game of 24. This workflow addresses that by:

- **Multi-tree search**: Running multiple BFS trees with different input orderings increases the chance of finding a valid solution.
- **Structured decomposition**: Breaking the 4-number problem into three stages (4→3→2→result) constrains the search space.
- **Value-guided pruning**: An LLM evaluator scores partial solutions as "sure", "likely", or "impossible", allowing the search to focus on promising branches.
- **Self-correction**: Optionally validates and fixes LLM-generated arithmetic proposals before continuing the search.

### When to use this?

Use this workflow when you want to:

- Evaluate an LLM's combinatorial reasoning ability on the Game of 24 benchmark
- Compare Forest-of-Thought (multi-tree BFS) against single-pass Chain-of-Thought baselines
- Run ablation studies on tree count, selection method, or self-correction
- Reproduce the Game24 experimental results from the Forest-of-Thought paper

**Example use cases:**

- Benchmark a newly fine-tuned model on structured arithmetic reasoning
- Study how input diversity (number shuffling) affects solution discovery rates
- Compare greedy vs. sampling-based candidate selection strategies

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with sufficient VRAM for your chosen model (e.g., ~16 GB for Llama-3-8B in float16)
- A HuggingFace model checkpoint (e.g., `meta-llama/Meta-Llama-3-8B-Instruct`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-iamhankai-forest-of-thought-game24-forest-solving.git
cd workflow-iamhankai-forest-of-thought-game24-forest-solving
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the solver with 2 trees and self-correction (default)
python scripts/solve.py --model_path meta-llama/Meta-Llama-3-8B-Instruct

# Run CoT baseline for comparison
python scripts/solve.py --model_path meta-llama/Meta-Llama-3-8B-Instruct --naive_run

# Or use the convenience shell script
bash scripts/run.sh
```

---

## Project Structure

```
workflow-iamhankai-forest-of-thought-game24-forest-solving/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default hyperparameters
├── data/
│   └── 24/
│       └── 24_test.csv         # Game24 puzzle dataset (96 puzzles)
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── pipeline.py         # LLM inference pipeline with self-correction
│   ├── search/
│   │   ├── __init__.py
│   │   └── bfs.py              # BFS forest solver, validation, proposals
│   ├── tasks/
│   │   ├── __init__.py         # Task factory
│   │   ├── base.py             # Abstract task base class
│   │   ├── game24.py           # Game24 task: prompts, correction, evaluation
│   │   └── prompts.py          # Few-shot prompt templates
│   └── utils/
│       └── __init__.py
├── scripts/
│   ├── solve.py                # Main entry point
│   └── run.sh                  # Convenience launch script
└── tests/
    └── test_validation.py      # Tests for expression validation
```

**Why this structure?** The workflow is an LLM-based inference/evaluation pipeline, so the code is organized by responsibility: `models/` handles LLM loading and generation, `search/` contains the BFS algorithm, `tasks/` defines the problem domain (prompts, validation, data), and `scripts/` provides entry points. This separation makes it straightforward to swap models, modify search strategies, or adapt the task definition independently.

---

## Configuration

### Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--model_path` | HuggingFace model path or checkpoint directory | *required* |
| `--backend` | Model identifier for log filenames | `llama3_8b` |
| `--temperature` | Sampling temperature | `0.7` |
| `--tree_num` | Number of trees in the forest | `2` |
| `--method_select` | Candidate selection: `greedy` or `sample` | `greedy` |
| `--n_select_sample` | Number of candidates kept per BFS step | `5` |
| `--n_evaluate_sample` | Evaluation samples per candidate | `5` |
| `--correction` | Enable self-correction of LLM proposals | `false` |
| `--naive_run` | Use single-pass CoT baseline | `false` |
| `--prompt_sample` | Prompt style for naive mode: `standard` or `cot` | `standard` |
| `--task_start_index` | First puzzle index (inclusive) | `0` |
| `--task_end_index` | Last puzzle index (exclusive) | `96` |

### YAML Configuration

A reference configuration is provided at `config/default.yaml` documenting all parameters with their defaults.

---

## Detailed Usage

### Step-by-Step Guide

1. **Model Loading**: The solver loads a HuggingFace model via `transformers.pipeline` (text-generation mode for Game24).

2. **Problem Initialization**: For each puzzle, the four input numbers are shuffled into `tree_num` different orderings to provide input diversity.

3. **BFS Tree Search**: Each tree runs a three-stage BFS:
   - **Stage 1 (4→3)**: The LLM proposes ways to combine two of the four numbers. A value function scores each proposal ("sure"=20, "likely"=1, "impossible"=0.001). The top-k candidates are selected.
   - **Stage 2 (3→2)**: The LLM proposes ways to combine two of the three remaining numbers. Optional self-correction validates the arithmetic.
   - **Stage 3 (2→1)**: Deterministic — checks all four operations on the last two numbers to see if any yields 24.

4. **Solution Validation**: `check_expression` verifies that the final expression uses exactly the four original numbers and evaluates to 24.

5. **Result Logging**: After each puzzle, results are written to a JSON log file with running accuracy, decode counts, and timing.

### Advanced Options

```bash
# 8-tree forest with sampling-based selection
python scripts/solve.py \
    --model_path meta-llama/Meta-Llama-3-8B-Instruct \
    --tree_num 8 \
    --method_select sample \
    --correction

# Solve a subset of puzzles
python scripts/solve.py \
    --model_path meta-llama/Meta-Llama-3-8B-Instruct \
    --task_start_index 0 \
    --task_end_index 10
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints and docstrings.

---

## References

- [Forest-of-Thought: Scaling Test-Time Compute for LLM Reasoning](https://arxiv.org/abs/2412.09078) — the paper introducing the Forest-of-Thought framework
- [iamhankai/Forest-of-Thought](https://github.com/iamhankai/Forest-of-Thought) — original reference implementation
- [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm) — Tree-of-Thought LLM framework

---

## License

This project is provided for research and educational purposes. Please refer to the original repositories for their respective licenses.
