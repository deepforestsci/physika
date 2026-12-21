import pytest
from tests.conftest import exec_phyk, run_phyk


@pytest.fixture(scope="module")
def numeric_ns():
    """
    Execute example_numeric_types.phyk, build unified AST, execute; return
    namespace.
    """
    return exec_phyk("example_numeric_types")


class TestIntegerType:
    """Tests for integer type ℤ declarations and arithmetic."""

    def test_integer_value(self, numeric_ns):
        assert float(numeric_ns["a"]) == 10.0

    def test_integer_addition(self, numeric_ns):
        assert float(numeric_ns["z_add"]) == 13.0


class TestRealType:
    """Tests for integer type ℤ declarations and arithmetic."""

    def test_real_value(self, numeric_ns):
        assert float(numeric_ns["x"]) == 3.14

    def test_real_multiplication(self, numeric_ns):
        assert float(numeric_ns["r_mul"]) == 3.14 * 2


class TestMixedTypes:
    """Tests for expressions mixing ℤ and ℝ types."""

    def test_mixed_values(self, numeric_ns):
        assert float(numeric_ns["z_number"]) == 1.0
        assert float(numeric_ns["r_number"]) == 2.0

    def test_mixed_multiplication(self, numeric_ns):
        assert float(numeric_ns["result"]) == 2.0


class TestNegativeValues:
    """Tests for negative ℤ and ℝ value declarations."""

    def test_negative_integer(self, numeric_ns):
        assert float(numeric_ns["neg_int"]) == -7.0

    def test_negative_real(self, numeric_ns):
        assert abs(float(numeric_ns["neg_float"]) - (-3.14)) < 1e-5

    def test_negative_array(self, numeric_ns):
        import torch
        assert torch.allclose(numeric_ns["neg_array"],
                              torch.tensor([-1.0, -2.0, -3.0]))


class TestPrecedence:
    """
    Tests for correctness in precedence.
    """
    src = ("a, b, c: ℝ = 2.0, 3.0, 5.0\n"
           "x: ℝ[3] = [1.0, 2.0, 3.0]\n"
           "\n"
           "neg_sq: ℝ = -a**2\n"
           "neg_sq_brackets: ℝ = (-a)**2\n"
           "neg_sq_vec: ℝ[3] = -x**2\n"
           "gauss: ℝ[3] = exp(-x**2 / 2)\n"
           "q1: ℝ = a / (b * c**2)\n"
           "q2: ℝ = a / b * c**2\n"
           "q3: ℝ[3] = x / a**2\n"
           "\n"
           "\n"
           "# Testing differentiability\n"
           "def f(x: ℝ): ℝ:\n"
           "    return -x**2\n"
           "grad_results: ℝ = ∇(f, 2.0)\n")

    ns = run_phyk(src)
    assert ns["neg_sq"] == -4.0
    assert ns["neg_sq_brackets"] == 4.0
    assert ns["neg_sq_vec"].tolist() == [-1, -4, -9]
    assert ns["gauss"].tolist() == pytest.approx([0.6065, 0.1353, 0.0111],
                                                 abs=1e-4)
    assert ns["q1"] == pytest.approx(0.026666667, rel=1e-6)
    assert ns["q2"] == pytest.approx(16.666667, rel=1e-6)
    assert ns["q3"].tolist() == pytest.approx([0.25, 0.5, 0.75], rel=1e-6)
    assert ns["grad_results"] == -4.0
