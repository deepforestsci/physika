"""
Tests for the empty array literal ``[]``.

``[]`` is the base case of array literals and has type ``ℝ[0]``.
"""
import torch

from tests.conftest import run_phyk, type_errors
from tests.test_codegen import parse_source_to_ast


class TestEmptyArrayParse:

    def test_program_level_empty_array(self):
        ast = parse_source_to_ast("empty : ℝ[0] = []\n")
        assert ast["program"][0] == ("decl", "empty", ("tensor", [
            (0, "invariant")
        ]), ("array", []), 1)

    def test_function_level_empty_array(self):
        ast = parse_source_to_ast("def nothing() : ℝ[0]:\n"
                                  "    return []\n")
        assert ast["functions"]["nothing"]["body"] == ("array", [])


class TestEmptyArrayTypes:
    """Hindley-Milner type checker."""

    def test_empty_array_has_type_r0(self):
        assert type_errors("empty : ℝ[0] = []\n") == []

    def test_empty_array_function_return(self):
        assert type_errors("def nothing() : ℝ[0]:\n"
                           "    return []\n") == []

    def test_empty_array_wrong_size_rejected(self):
        errors = type_errors("empty : ℝ[3] = []\n")
        assert errors, "ℝ[0] literal should not check against ℝ[3]"

    def test_empty_array_nat_elements(self):
        assert type_errors("empty : ℕ[0] = []\n") == []

    def test_empty_array_nat_function_return(self):
        assert type_errors("def nothing() : ℕ[0]:\n"
                           "    return []\n") == []


class TestEmptyArrayRuntime:

    def test_empty_array_value(self):
        ns = run_phyk("empty : ℝ[0] = []\n")
        assert isinstance(ns["empty"], torch.Tensor)
        assert ns["empty"].shape == (0, )

    def test_empty_array_function_value(self):
        ns = run_phyk("def nothing() : ℝ[0]:\n"
                      "    return []\n"
                      "e : ℝ[0] = nothing()\n")
        assert ns["e"].shape == (0, )

    def test_empty_array_nat_value(self):
        ns = run_phyk("empty : ℕ[0] = []\n")
        assert isinstance(ns["empty"], torch.Tensor)
        assert ns["empty"].shape == (0, )
