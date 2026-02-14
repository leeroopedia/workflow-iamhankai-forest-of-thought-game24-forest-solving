"""BFS-based Forest-of-Thought solver for Game of 24.

This module implements:
- ``forest_solve``: Multi-tree BFS search with input diversity.
- ``naive_solve``: Single-pass CoT baseline.
- Validation utilities (``check_expression``, ``check_numbers``).
- Proposal generation and value evaluation helpers.
"""

import itertools
import logging
import random
import re
from argparse import Namespace
from collections import Counter
from typing import Optional

import numpy as np

from src.models.pipeline import Pipeline
from src.tasks.game24 import Game24Task

logger = logging.getLogger(__name__)

# Module-level reference to the model, set by solve functions.
_llm: Optional[Pipeline] = None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def check_numbers(num_list_str: list[str], x: str) -> tuple[bool, str]:
    """Check whether a proposal's operand numbers match the input.

    Validates that the numbers used on the left side of the equation and the
    numbers listed after "left:" are consistent with the original input ``x``.

    Args:
        num_list_str: List of proposal strings, e.g.
            ``["6 + 1 = 7 (left: 3 7)"]``.
        x: The original number string, e.g. ``"1 3 6 10"``.

    Returns:
        Tuple of (is_valid, matching_proposal_string).
    """
    for input_str in num_list_str:
        equation_part = input_str.split("(")[0].strip()
        left_side = equation_part.split("=")[0].strip()
        left_numbers = [
            int(num)
            for num in left_side.replace("+", " ").replace("-", " -").split()
            if num.lstrip("-").isdigit()
        ]

        left_info = input_str.split("left:")[1].split(")")[0].strip()
        for num in left_info.split():
            try:
                left_numbers.extend([int(num) * -1])
            except ValueError:
                break

        num_list = [int(num) for num in x.split()]

        left_counter = Counter(left_numbers)
        num_list_counter = Counter(num_list)

        if left_counter == num_list_counter:
            return True, input_str
    return False, ""


def check_expression(
    input_string: str, expression: str, target_result: int = 24
) -> bool:
    """Validate that *expression* uses exactly the 4 input numbers and equals 24.

    Args:
        input_string: Space-separated input numbers, e.g. "4 5 6 10".
        expression: Candidate expression, e.g. "(4+5+6)*10=240" would fail.
        target_result: Target value (default 24).

    Returns:
        True if the expression is valid.
    """
    input_numbers = set(map(int, input_string.split()))

    expression_left_side = "".join(expression.split())[: -len(f"={target_result}")]
    expr_numbers = re.findall(r"\d+", expression_left_side)
    if len(expr_numbers) != 4:
        return False

    all_digits_from_input = all(number in input_numbers for number in expr_numbers)

    try:
        expr_result = eval(expression_left_side)  # noqa: S307  — evaluating math only
    except Exception as e:
        logger.debug("Error evaluating expression: %s", e)
        return False

    is_correct = expr_result == target_result
    return all_digits_from_input and is_correct


# ---------------------------------------------------------------------------
# Value estimation
# ---------------------------------------------------------------------------

def get_value(
    task: Game24Task,
    x: str,
    y: str,
    n_evaluate_sample: int,
    cache_value: bool = True,
) -> float:
    """Estimate the value of a partial trajectory *y* via LLM evaluation.

    Args:
        task: The Game24Task instance (holds the value cache).
        x: Original input numbers string.
        y: Current partial trajectory.
        n_evaluate_sample: Number of evaluation samples (unused; single-call).
        cache_value: Whether to cache results.

    Returns:
        Float value score (20=sure, 1=likely, 0.001=impossible).
    """
    value_prompt = task.value_prompt_wrap(x, y)

    if cache_value and value_prompt in task.value_cache:
        return task.value_cache[value_prompt]

    value_outputs = _llm.generate(value_prompt)
    value_outputs = value_outputs.split("\n")[-1]
    logger.debug("y=%s, value_outputs=%s", y.strip(), value_outputs)
    value = task.value_outputs_unwrap(x, y, value_outputs)
    if cache_value:
        task.value_cache[value_prompt] = value
    return value


def get_values(
    task: Game24Task,
    x: str,
    ys: list[str],
    n_evaluate_sample: int,
    cache_value: bool = True,
) -> list[float]:
    """Evaluate a batch of candidate trajectories.

    Deduplicates candidates: if a trajectory appears more than once in *ys*,
    the duplicate gets a value of 0 to avoid wasting selection slots.

    Args:
        task: The Game24Task instance.
        x: Original input numbers string.
        ys: List of candidate partial trajectories.
        n_evaluate_sample: Passed through to ``get_value``.
        cache_value: Whether to cache results.

    Returns:
        List of float values, one per candidate.
    """
    values: list[float] = []
    local_value_cache: dict[str, float] = {}
    for y in ys:
        if y in local_value_cache:
            value = 0
        else:
            value = get_value(task, x, y, n_evaluate_sample, cache_value=cache_value)
            local_value_cache[y] = value
        values.append(value)
    return values


# ---------------------------------------------------------------------------
# Proposal generation
# ---------------------------------------------------------------------------

def get_proposals_task1(
    args: Namespace, task: Game24Task, x: str, y: str
) -> list[str]:
    """Generate 4-to-3 number reduction proposals.

    Uses the proposal prompt and optionally applies self-correction to fix
    inconsistent "left:" annotations in LLM outputs.

    Args:
        args: Run configuration namespace.
        task: The Game24Task instance.
        x: Original input numbers string.
        y: Current trajectory (empty on first call).

    Returns:
        List of proposal strings, each ending with a newline.
    """
    propose_prompt = task.propose_prompt_wrap(x, y)
    response = _llm.generate(propose_prompt)
    if not args.correction:
        proposals = response.split("\n")
    else:
        proposals = task.result_correction_3num(x, response)
        logger.debug("After correction: %s", proposals)
    return [y.strip() + _.strip() + "\n" for _ in proposals]


def get_proposals_task2(
    args: Namespace, task: Game24Task, x: str, y: str
) -> list[str]:
    """Generate 3-to-2 number reduction proposals.

    Args:
        args: Run configuration namespace.
        task: The Game24Task instance.
        x: Original input numbers string.
        y: Current trajectory from stage 1.

    Returns:
        List of proposal strings, or empty list if correction fails.
    """
    propose_prompt = task.propose_prompt_wrap_3_num(x, y)
    response = _llm.generate(propose_prompt)
    if not args.correction:
        proposals = response.split("\n")
        flag = True
    else:
        proposals, flag = task.result_correction_2num(y, response)
    if flag:
        return proposals
    return []


def get_proposals_task3(
    task: Game24Task, x: str, y: str
) -> tuple[str, float]:
    """Deterministically compute the final expression from 2 remaining numbers.

    Args:
        task: The Game24Task instance.
        x: Original input numbers string.
        y: Current trajectory after stage 2.

    Returns:
        Tuple of (completed trajectory, value score).
    """
    try:
        propose_prompt, value = task.propose_prompt_wrap_2_num(x, y)
    except Exception:
        propose_prompt, value = y, 0.001
    return propose_prompt, value


def get_samples(
    task: Game24Task, x: str, y: str, prompt_sample: str
) -> str:
    """Generate a single-pass answer (used by naive_solve).

    Args:
        task: The Game24Task instance.
        x: Input numbers string.
        y: Current trajectory (usually empty).
        prompt_sample: Prompt style, "standard" or "cot".

    Returns:
        The answer portion of the model's response.
    """
    if prompt_sample == "standard":
        prompt = task.standard_prompt_wrap(x, y)
    elif prompt_sample == "cot":
        prompt = task.cot_prompt_wrap(x, y)
    else:
        raise ValueError(f"prompt_sample '{prompt_sample}' not recognized")

    samples = _llm.generate(prompt)
    results = samples.split("Answer:")[-1]
    return results


# ---------------------------------------------------------------------------
# Input diversity
# ---------------------------------------------------------------------------

def init_numbers(x: str, count: int) -> list[str]:
    """Generate *count* shuffled orderings of the input numbers.

    The first ordering is always the original. Subsequent orderings are
    random permutations, providing input diversity across forest trees.

    Args:
        x: Space-separated input numbers, e.g. "4 5 6 10".
        count: Number of orderings to produce (equals the tree count).

    Returns:
        List of space-separated number strings.
    """
    number_list = [x]
    numbers = x.split()
    for _ in range(count - 1):
        random.shuffle(numbers)
        shuffled_string = " ".join(numbers)
        number_list.append(shuffled_string)
    return number_list


# ---------------------------------------------------------------------------
# Main solve functions
# ---------------------------------------------------------------------------

def naive_solve(
    args: Namespace,
    task: Game24Task,
    idx: int,
    model: Pipeline,
    to_print: bool = True,
) -> tuple[str, dict, int]:
    """Solve a Game24 puzzle using single-pass CoT baseline.

    Tries each tree (shuffled input ordering) with a single LLM call.

    Args:
        args: Run configuration namespace.
        task: The Game24Task instance.
        idx: Puzzle index in the dataset.
        model: The Pipeline model to use for generation.
        to_print: Whether to print progress to stdout.

    Returns:
        Tuple of (expression_or_empty, info_dict, inference_count).
    """
    global _llm
    _llm = model

    original_string = task.get_input(idx)
    number_list = init_numbers(original_string, args.tree_num)
    for t in range(args.tree_num):
        x = number_list[t]
        logger.info("Tree %d input: %s", t, x)

        ys = get_samples(task, x, "", args.prompt_sample)
        result = check_expression(x, ys)
        logger.info("Expression: %s, valid: %s", ys, result)
        if result:
            return ys, {}, _llm.infer_times

    return "", {}, _llm.infer_times


def forest_solve(
    args: Namespace,
    task: Game24Task,
    idx: int,
    model: Pipeline,
    to_print: bool = True,
) -> tuple[str, dict, int]:
    """Solve a Game24 puzzle using BFS Forest-of-Thought.

    Runs a multi-tree search where each tree performs a three-stage BFS
    decomposition:
    1. **Stage 0** — 4 numbers to 3 (proposal + value evaluation + selection)
    2. **Stage 1** — 3 numbers to 2 (proposal + optional correction)
    3. **Deterministic** — 2 numbers to result (arithmetic check)

    Input diversity is achieved by shuffling the 4 input numbers differently
    for each tree. If any tree finds a valid expression, the search stops
    early.

    Args:
        args: Run configuration namespace with fields:
            - ``tree_num``: Number of trees in the forest.
            - ``n_evaluate_sample``: Samples for value evaluation.
            - ``n_select_sample``: Candidates to keep after selection.
            - ``method_select``: ``"greedy"`` or ``"sample"``.
            - ``correction``: Whether to apply self-correction.
        task: The Game24Task instance.
        idx: Puzzle index in the dataset.
        model: The Pipeline model to use for generation.
        to_print: Whether to print progress to stdout.

    Returns:
        Tuple of (expression_or_empty, info_dict, inference_count).
        The info dict contains per-step search traces under the ``"steps"`` key.
    """
    global _llm
    _llm = model

    original_string = task.get_input(idx)
    number_list = init_numbers(original_string, args.tree_num)

    infos: list[dict] = []
    for t in range(args.tree_num):
        x = number_list[t]
        logger.info("Tree %d/%d, input: %s", t + 1, args.tree_num, x)
        ys: list[str] = [""]  # current output candidates

        for step in range(task.steps):  # step 0 and step 1
            # --- Generation ---
            if step == 0:
                new_ys = [get_proposals_task1(args, task, x, y) for y in ys]
            elif step == 1:
                new_ys = [get_proposals_task2(args, task, x, y) for y in ys]

            if step == 0:
                new_ys = list(itertools.chain(*new_ys))
                ids = list(range(len(new_ys)))

                # --- Evaluation ---
                values = get_values(task, x, new_ys, args.n_evaluate_sample)

                # --- Selection ---
                if args.method_select == "sample":
                    ps = np.array(values) / sum(values)
                    select_ids = np.random.choice(
                        ids, size=args.n_select_sample, p=ps
                    ).tolist()
                elif args.method_select == "greedy":
                    select_ids = sorted(
                        ids, key=lambda i: values[i], reverse=True
                    )[: args.n_select_sample]
                else:
                    raise ValueError(
                        f"Unknown method_select: {args.method_select}"
                    )

                select_new_ys = [new_ys[sid] for sid in select_ids]

                # --- Log ---
                try:
                    sorted_new_ys, sorted_values = zip(
                        *sorted(
                            zip(new_ys, values), key=lambda pair: pair[1], reverse=True
                        )
                    )
                    logger.info(
                        "new_ys: %s\nvalues: %s\nchosen: %s",
                        sorted_new_ys,
                        sorted_values,
                        select_new_ys,
                    )
                except Exception:
                    continue

                infos.append(
                    {
                        "step": step,
                        "x": x,
                        "ys": ys,
                        "new_ys": new_ys,
                        "values": values,
                        "select_new_ys": select_new_ys,
                    }
                )
                ys = select_new_ys
            else:
                # Step 1: check for final solutions
                for new_res in new_ys:
                    if len(new_res) > 0:
                        logger.info("Final candidate: %s", new_res)
                        infos.append(
                            {
                                "step": step,
                                "x": x,
                                "ys": ys,
                                "new_ys": new_ys,
                                "values": 20,
                                "select_new_ys": new_res,
                            }
                        )
                        return new_res, {"steps": infos}, _llm.infer_times

    return "", {"steps": infos}, _llm.infer_times
