"""Abstract base class for tasks."""

import os
from abc import ABC, abstractmethod

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data")


class Task(ABC):
    """Base class that all tasks must inherit from."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of problems in the dataset."""
        ...

    @abstractmethod
    def get_input(self, idx: int) -> str:
        """Return the input string for problem at index *idx*."""
        ...

    @abstractmethod
    def test_output(self, idx: int, output: str) -> dict:
        """Evaluate a candidate output for the problem at *idx*.

        Returns:
            A dict with at least key ``"r"`` (reward: 0 or 1).
        """
        ...
