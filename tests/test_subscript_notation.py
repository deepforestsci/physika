import pytest
from tests.conftest import exec_phyk


@pytest.fixture(scope="module")
def ns():
    """
    Execute subscript_notation.phyk, build unified AST,
    execute; return namespace.
    """
    return exec_phyk("subscript_notation")


class TestSubscript:
    """
    Tests for subscript notation.
    """

    def test_program_level(self, ns):
        # test program level code
        assert ns["x_0"] == 1.5
        assert ns["x_1"] == 4.0

        assert ns["x_1_2"] == 0.25

        assert ns["v_x"] == 2.0
        assert ns["v_i"] == 3.0

        assert ns["θ_1"] == 0.5

        assert ns["sum_0"] == 5.5
        assert ns["product_0"] == 6.0

    def test_function_level(self, ns):
        # test function level code
        assert ns["x_t"] == 6.0
        assert ns["e_k"] == 9.0

    def test_class_level(self, ns):
        # test class level code
        assert ns["pos_1"] == 7.0
        assert ns["e_k_1"] == 9.0

    def test_differentiability(self, ns):
        # Test differentiability
        assert ns["df_a"] == 6.0

    def test_subscript_with_superscript(self, ns):
        # Test for subscript + superscript
        assert ns["x_0_square"] == 2.25
