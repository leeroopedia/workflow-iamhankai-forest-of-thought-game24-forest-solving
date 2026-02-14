"""Game of 24 task definition.

Handles dataset loading, prompt construction, value evaluation, and
self-correction for intermediate arithmetic steps.

Input (x):  a string of 4 numbers, e.g. "1 2 3 4"
Output (y): a trajectory of 3 steps to reach 24
Reward (r): 0 or 1 depending on whether the trajectory is correct

Example output trajectory::

    1 + 2 = 3 (left: 3 3 4)
    3 + 3 = 6 (left: 4 6)
    6 * 4 = 24 (left: 24)
    (1 + 2 + 3) * 4 = 24
"""

import os
import re
from collections import Counter
from typing import Optional

import pandas as pd
import sympy

from src.tasks.base import DATA_PATH, Task
from src.tasks.prompts import (
    cot_prompt,
    propose_prompt,
    propose_prompt_3_num,
    standard_prompt,
    value_last_step_prompt,
    value_prompt,
)


def get_current_numbers(y: str) -> str:
    """Extract the remaining numbers from the last line of a trajectory.

    Args:
        y: The current partial trajectory string.

    Returns:
        Space-separated string of remaining numbers, e.g. "3 4 12".
    """
    last_line = y.strip().split("\n")[-1]
    return last_line.split("left: ")[-1].split(")")[0]


class Game24Task(Task):
    """Game of 24 task: combine 4 numbers with +, -, *, / to make 24.

    Args:
        file: CSV filename inside ``data/24/``. Defaults to ``"24_test.csv"``.
    """

    def __init__(self, file: str = "24_test.csv") -> None:
        path = os.path.join(DATA_PATH, "24", file)
        self.data = list(pd.read_csv(path)["Puzzles"])
        self.value_cache: dict[str, float] = {}
        self.steps = 2  # BFS has step-0 (4->3) and step-1 (3->2); step-2 is deterministic
        self.stops = ["\n"] * 4

    def __len__(self) -> int:
        return len(self.data)

    def get_input(self, idx: int) -> str:
        """Return the puzzle string at index *idx* (e.g. ``"4 5 6 10"``)."""
        return self.data[idx]

    def test_output(self, idx: int, output: str) -> dict:
        """Evaluate *output* against the puzzle at *idx*.

        Returns:
            ``{"r": 1}`` if expression uses exactly the 4 input numbers and equals 24,
            ``{"r": 0}`` otherwise.
        """
        expression = (
            output.strip().split("\n")[-1].lower().replace("answer: ", "").split("=")[0]
        )
        numbers = re.findall(r"\d+", expression)
        problem_numbers = re.findall(r"\d+", self.data[idx])
        if sorted(numbers) != sorted(problem_numbers):
            return {"r": 0}
        try:
            return {"r": int(sympy.simplify(expression) == 24)}
        except Exception:
            return {"r": 0}

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    @staticmethod
    def standard_prompt_wrap(x: str, y: str = "") -> str:
        """Wrap input into the standard (direct-answer) prompt."""
        return standard_prompt.format(input=x) + y

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = "") -> str:
        """Wrap input into the chain-of-thought prompt."""
        return cot_prompt.format(input=x) + y

    @staticmethod
    def propose_prompt_wrap(x: str, y: str = "") -> str:
        """Build the 4-to-3-number proposal prompt.

        If the remaining number is already 24, returns a CoT completion
        prompt instead of a proposal prompt.
        """
        current_numbers = get_current_numbers(y if y else x)
        if current_numbers == "24":
            return cot_prompt.format(input=x) + "Steps:" + y
        return propose_prompt.format(input=current_numbers)

    @staticmethod
    def propose_prompt_wrap_3_num(x: str, y: str = "") -> str:
        """Build the 3-to-2-number proposal prompt."""
        current_numbers = get_current_numbers(y if y else x)
        if current_numbers == "24":
            return cot_prompt.format(input=x) + "Steps:" + y
        return propose_prompt_3_num.format(input=current_numbers)

    @staticmethod
    def propose_prompt_wrap_2_num(x: str, y: str = "") -> tuple[str, float]:
        """Deterministically compute the final expression from 2 remaining numbers.

        Args:
            x: Original 4-number input string.
            y: Current trajectory ending with ``(left: num1 num2)``.

        Returns:
            Tuple of (completed trajectory string, value score).
            A score of 20 indicates a valid solution; 0.001 means failure.
        """
        last_num = y.split("left:")[-1].strip()[:-1]
        parts = last_num.split(" ")
        if len(parts) == 2:
            num1, num2 = map(float, parts)
            if num1 + num2 == 24:
                return y.strip() + f"\n{num1} + {num2} = 24\n", 20
            elif abs(num1 - num2) == 24:
                if num1 > num2:
                    return y.strip() + f"\n{num1} - {num2} = 24\n", 20
                else:
                    return y.strip() + f"\n{num2} - {num1} = 24\n", 20
            elif num1 * num2 == 24:
                return y.strip() + f"\n{num1} * {num2} = 24\n", 20
            elif num2 != 0 and num1 / num2 == 24:
                return y.strip() + f"\n{num1} / {num2} = 24\n", 20
            elif num1 != 0 and num2 / num1 == 24:
                return y.strip() + f"\n{num2} / {num1} = 24\n", 20
            else:
                return y, 0.001
        elif len(parts) == 1:
            result = int(parts[0])
            if result == 24:
                return y, 20
            else:
                return y, 0.001
        else:
            return y, 0.001

    # ------------------------------------------------------------------
    # Value evaluation
    # ------------------------------------------------------------------
    @staticmethod
    def value_prompt_wrap(x: str, y: str) -> str:
        """Build the value-estimation prompt for a partial trajectory."""
        last_line = y.strip().split("\n")[-1]
        if "left: " not in last_line:
            ans = last_line.lower().replace("answer: ", "")
            return value_last_step_prompt.format(input=x, answer=ans)
        current_numbers = get_current_numbers(y)
        return value_prompt.format(input=current_numbers)

    @staticmethod
    def value_outputs_unwrap(x: str, y: str, value_outputs: str) -> float:
        """Convert LLM value output ("sure"/"likely"/"impossible") to a float.

        Returns:
            20 for "sure", 1 for "likely", 0.001 for "impossible".
        """
        if isinstance(value_outputs, str):
            value_names = [value_outputs]
        else:
            value_names = value_outputs
        value_map = {"impossible": 0.001, "likely": 1, "sure": 20}
        return sum(v * value_names.count(name) for name, v in value_map.items())

    # ------------------------------------------------------------------
    # Self-correction
    # ------------------------------------------------------------------
    @staticmethod
    def result_correction_3num(input_str: str, x: str) -> list[str]:
        """Correct LLM proposals for the 4-to-3 reduction step.

        Validates that the two operand numbers come from the input and that
        the remaining numbers are consistent. Fixes the "left:" annotation
        when the LLM gets it wrong.

        Args:
            input_str: The original 4-number input, e.g. "1 2 3 4".
            x: The raw LLM response containing multiple proposal lines.

        Returns:
            List of corrected proposal strings.
        """
        input_list = input_str.split(" ")
        multi_instance = x.split("\n")
        result: list[str] = []
        for ins in multi_instance:
            all_numbers = re.findall(r"-?\d+\.?\d*", ins)
            if len(all_numbers) < 6:
                continue
            first_two_numbers = all_numbers[:2]
            first_two_flag = True

            real_left_num = input_list.copy()
            for item in first_two_numbers:
                if item in real_left_num:
                    real_left_num.remove(item)
                else:
                    first_two_flag = False
                    break
            if not first_two_flag:
                continue

            model_input_left_three_numbers = all_numbers[3:]
            correct_left_three_numbers = [all_numbers[2]] + real_left_num
            has_decimal = any(
                isinstance(num, str) and "." in num
                for num in correct_left_three_numbers
            )
            if has_decimal:
                continue

            check_nums = re.findall(
                r"-?\d+\.?\d*", " ".join(map(str, correct_left_three_numbers))
            )
            if len(check_nums) != 3:
                continue

            if Counter(model_input_left_three_numbers) == Counter(
                correct_left_three_numbers
            ):
                result.append(ins)
            else:
                ori = " ".join(all_numbers[3:])
                tmp = " ".join(correct_left_three_numbers)
                new_express = ins.replace(ori, tmp)
                result.append(new_express)

        return result

    @staticmethod
    def result_correction_2num(
        input_str: str, x: str
    ) -> tuple[list[str], bool]:
        """Correct LLM proposals for the 3-to-2 reduction step.

        Args:
            input_str: Partial trajectory up to this point.
            x: Raw LLM response containing multiple proposal lines.

        Returns:
            Tuple of (corrected proposals list, success flag).
            If a final solution is found during correction the flag is True.
        """
        input_list = re.findall(r"-?\d+\.?\d*", input_str)[3:]
        multi_instance = x.split("\n")
        result: list[str] = []
        for ins in multi_instance:
            all_numbers = re.findall(r"-?\d+\.?\d*", ins)
            if len(all_numbers) < 5:
                continue
            first_two_numbers = all_numbers[:2]
            first_two_flag = True
            real_left_num = input_list.copy()
            for item in first_two_numbers:
                if item in real_left_num:
                    real_left_num.remove(item)
                else:
                    first_two_flag = False
                    break
            if not first_two_flag:
                continue

            correct_left_numbers = [all_numbers[2]] + real_left_num
            has_decimal = any(
                isinstance(num, str) and "." in num for num in correct_left_numbers
            )
            if has_decimal:
                continue
            check_nums = re.findall(
                r"-?\d+\.?\d*", " ".join(map(str, correct_left_numbers))
            )
            if len(check_nums) != 2:
                continue

            ori = " ".join(all_numbers[3:])
            tmp = " ".join(correct_left_numbers)
            new_express = ins.replace(",", " ").replace(ori, tmp).replace("...", "")
            result.append(new_express)
            try:
                y, value = Game24Task.propose_prompt_wrap_2_num(input_str, new_express)
                if value == 20:
                    return [input_str + y], True
            except Exception:
                continue
        return [], False
