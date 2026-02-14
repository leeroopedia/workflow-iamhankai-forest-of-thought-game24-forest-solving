"""Task definitions for the Game24 solver."""

from src.tasks.game24 import Game24Task


def get_task(name: str = "game24") -> Game24Task:
    """Factory function to create task instances.

    Args:
        name: Task name. Currently only "game24" is supported.

    Returns:
        A Game24Task instance.

    Raises:
        NotImplementedError: If the task name is not supported.
    """
    if name == "game24":
        return Game24Task()
    raise NotImplementedError(f"Task '{name}' is not implemented.")
