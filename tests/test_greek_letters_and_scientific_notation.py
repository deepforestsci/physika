import pytest
from tests.conftest import exec_phyk, run_phyk
import torch


@pytest.fixture(scope="module")
def numeric_ns():
    """
    Execute greek_letter_and_scientific_notation.phyk, build unified AST,
    execute; return namespace.
    """
    return exec_phyk("greek_letter_and_scientific_notation")


class TestScientifiNotation:
    """Tests for scientific notation `e`"""

    def test_scientific_notation_values(self, numeric_ns):
        # Test scientific notation declarations
        assert float(numeric_ns["x"]) == 1e5
        assert float(numeric_ns["y"]) == 3e5
        assert float(numeric_ns["z"]) == 4e5


class TestGreekLetters:
    """Tests for Greek letter variables"""

    def test_basic_declarations(self, numeric_ns):
        # Test greek letters variable declarations
        assert float(numeric_ns["α"]) == float(1.0)
        assert float(numeric_ns["β"]) == float(2.0)
        assert float(numeric_ns["σ"]) == 5.6704e-8
        assert float(numeric_ns["ψ"]) == float(0.5)
        assert torch.equal(numeric_ns["greek_letters_array"],
                           torch.tensor([1.0, 2.0]))

    def test_numeric_operations(self, numeric_ns):
        # Test greek letters operations
        assert float(numeric_ns["results"]) == pytest.approx(3.0)

    def test_gradients(self, numeric_ns):
        # Test greek letters gradients correctness
        assert float(numeric_ns["grad_μ"]) == pytest.approx(4.0)

    def test_if_else(self, numeric_ns):
        # Test greek letters if-else
        assert float(numeric_ns["result_if"]) == pytest.approx(2.0)

    def test_for_loop(self, numeric_ns):
        # Test greek letters for loop
        assert float(numeric_ns["sum_Ω"]) == pytest.approx(1.5)


class ModifierLetters:
    """Tests for Modifier letter symbols."""

    def test_tranpose(self, numeric_ns):
        # Test matrix transpose correctness
        assert numeric_ns["x_T"].tolist() == [[1, 4], [2, 5], [3, 6]]


class MathematicalOperators:
    """Tests for mathematical operator symbols."""

    def test_summation(self, numeric_ns):
        # Test for summation ∑ symbol.
        assert numeric_ns["sum_p"] == 6
        assert numeric_ns["dot_p_q"] == 32

        # Test differentiability simple program.
        src = ("p: ℝ[3] = [1.0, 2.0, 3.0]\n"
               "q: ℝ[3] = [4.0, 5.0, 6.0]\n"
               "\n"
               "dot_p_q: ℝ = ∑(for i:ℕ(3) → p[i] * q[i])\n"
               "\n"
               "diff_p: ℝ[3] = ∇(dot_p_q, p))\n"
               "diff_q: ℝ[3] = ∇(dot_p_q, q))\n")

        ns = run_phyk(src)
        assert ns["diff_p"].tolist() == [4, 5, 6]
        assert ns["diff_q"].tolist() == [1, 2, 3]

        # Test differentiability nested loop.
        nested_src = (
            "A: ℝ[2, 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n"
            "total: ℝ = ∑(for i:ℕ(2) → for j:ℕ(3) → A[i, j] * A[i, j])\n"
            "diff_A: ℝ[2, 3] = ∇(total, A)")
        nested_ns = run_phyk(nested_src)
        assert nested_ns["diff_A"].tolist() == [[2, 4, 6], [8, 10, 12]]

        # Test differentiability class program.
        class_src = ("class DotProduct:\n"
                     "  p: ℝ[3]\n"
                     "  def dot(q: ℝ[3]): ℝ:\n"
                     "      return ∑(for i:ℕ(3) → this.p[i] * q[i])\n"
                     "  def grad_p(q: ℝ[3]): ℝ[3]:\n"
                     "      return ∇(this.dot(q), this.p)\n"
                     "p: ℝ[3] = [1.0, 2.0, 3.0]\n"
                     "q: ℝ[3] = [4.0, 5.0, 6.0]\n"
                     "obj: DotProduct = DotProduct(p)\n"
                     "diff_class_p: ℝ[3] = obj.grad_p(q)\n")
        class_ns = run_phyk(class_src)
        assert class_ns["diff_class_p"].tolist() == [4, 5, 6]

    def test_abs(self, numeric_ns):
        # Test for absolute value |..| symbol
        assert numeric_ns["abs_v"] == 1
        assert numeric_ns["abs_v_expr"] == 1

        # Test differentiability at program level.
        src = ("x: ℝ = -3.0\n"
               "y: ℝ = |x|\n"
               "diff_x: ℝ = ∇(y, x)\n")

        ns = run_phyk(src)
        assert ns["diff_x"].item() == -1

        # Test differentiability inside function.
        func_src = ("def f(x: ℝ): ℝ:\n"
                    "    return |x|\n"
                    "a: ℝ = -2.0\n"
                    "diff_a: ℝ = ∇(f(a), a)\n")

        func_ns = run_phyk(func_src)
        assert func_ns["diff_a"].item() == -1

        # Test differentiability inside class.
        class_src = ("class A:\n"
                     "    x: ℝ\n"
                     "    def grad_x(): ℝ:\n"
                     "        return ∇(|this.x|, this.x)\n"
                     "obj: A = A(-4.0)\n"
                     "diff_class_x: ℝ = obj.grad_x()\n")

        class_ns = run_phyk(class_src)
        assert class_ns["diff_class_x"].item() == -1

    def test_norm(self, numeric_ns):
        # Test for norm function ||..|| symbol
        assert numeric_ns["vector_norm"] == 3.7416574954986572
        assert numeric_ns["matrix_norm"] == 7.348468780517578

        # Test differentiability at program level.
        src = ("x: ℝ[2] = [3.0, 4.0]\n"
               "y: ℝ = ||x||\n"
               "diff_x: ℝ[2] = ∇(y, x)\n")

        ns = run_phyk(src)
        assert ns["y"].item() == pytest.approx(5.0, rel=1e-6)
        assert ns["diff_x"].tolist() == pytest.approx([0.6, 0.8], rel=1e-6)

        # Test differentiability inside function.
        func_src = ("def f(x: ℝ[2]): ℝ:\n"
                    "    return ||x||\n"
                    "a: ℝ[2] = [3.0, 4.0]\n"
                    "diff_a: ℝ[2] = ∇(f(a), a)\n")

        func_ns = run_phyk(func_src)
        assert func_ns["diff_a"].tolist() == pytest.approx([0.6, 0.8],
                                                           rel=1e-6)

        # Test differentiability inside class.
        class_src = ("class A:\n"
                     "    x: ℝ[2]\n"
                     "    def grad_x(): ℝ[2]:\n"
                     "        return ∇(||this.x||, this.x)\n"
                     "obj: A = A([3.0, 4.0])\n"
                     "diff_class_x: ℝ[2] = obj.grad_x()\n")

        class_ns = run_phyk(class_src)
        assert class_ns["diff_class_x"].tolist() == pytest.approx([0.6, 0.8],
                                                                  rel=1e-6)
