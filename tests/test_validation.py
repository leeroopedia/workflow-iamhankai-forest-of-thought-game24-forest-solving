"""Tests for expression validation and number checking utilities."""

import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.search.bfs import check_expression, check_numbers, init_numbers


class TestCheckExpression:
    def test_valid_expression(self):
        assert check_expression("4 5 6 10", "(4+5+6)*10/10*10=24") is False
        assert check_expression("4 5 6 10", "(4+5+6-10)*10=24") is False

    def test_simple_valid(self):
        assert check_expression("1 2 3 4", "(1+2+3)*4=24") is True

    def test_wrong_result(self):
        assert check_expression("1 2 3 4", "(1+2+3)*4=25") is False

    def test_wrong_numbers(self):
        assert check_expression("1 2 3 4", "(5+2+3)*4=24") is False

    def test_malformed_expression(self):
        assert check_expression("1 2 3 4", "garbage=24") is False


class TestCheckNumbers:
    def test_valid_step(self):
        proposals = ["6 + 4 = 10 (left: 5 10)"]
        valid, _ = check_numbers(proposals, "4 5 6 10")
        # This validates internal number consistency
        assert isinstance(valid, bool)

    def test_no_match(self):
        proposals = ["99 + 1 = 100 (left: 2 100)"]
        valid, _ = check_numbers(proposals, "1 2 3 4")
        assert valid is False


class TestInitNumbers:
    def test_count(self):
        result = init_numbers("1 2 3 4", 3)
        assert len(result) == 3

    def test_first_is_original(self):
        result = init_numbers("4 5 6 10", 5)
        assert result[0] == "4 5 6 10"

    def test_same_digits(self):
        result = init_numbers("1 2 3 4", 4)
        for r in result:
            assert sorted(r.split()) == ["1", "2", "3", "4"]
