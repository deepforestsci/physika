import math
from pathlib import Path

import pytest
import torch

from physika.codegen import from_ast_to_torch
from gradient_checker import numerical_gradient
from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.runtime import compute_grad
from physika.utils.ast_utils import build_unified_ast
from tests.conftest import run_phyk

EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"
r_tol = 1e-02


# Helper
def compile(phyk_name: str) -> dict:
    """Parse a .phyk file and return the executed namespace."""
    src = (EXAMPLES_DIR / f"{phyk_name}.phyk").read_text()
    symbol_table.clear()
    lexer.lexer.lineno = 1
    program_ast = parser.parse(src, lexer=lexer)
    unified = build_unified_ast(program_ast, symbol_table)
    code = from_ast_to_torch(unified, print_code=False)
    name_space: dict = {}
    exec(code, name_space)
    return name_space


class TestDiffIfElse:

    @pytest.fixture()
    def name_space(self):
        """Call examples/diff_ifelse.phyk file"""
        return compile("diff_ifelse")

    @pytest.mark.parametrize(
        "x_val, expected_grad",
        [
            # x > 0: f(x) = x**2  -> f'(x) = 2x
            (3.0, 6.0),
            (1.0, 2.0),
            (0.5, 1.0),
            # x <=0: f(x) = −x  -> f'(x) = −1
            (-2.0, -1.0),
            (-1.0, -1.0),
            (-0.5, -1.0),
        ])
    def test_physika_matches_analytical(self, name_space, x_val,
                                        expected_grad):
        """Physika grad matches the analytical derivative"""
        f = name_space["f"]
        x = torch.tensor(x_val)
        physika_grad = compute_grad(f, x)
        assert abs(physika_grad - expected_grad) < r_tol

    @pytest.mark.parametrize("x_val", [3.0, 1.0, 0.5, -2.0, -1.0, -0.5])
    def test_physika_matches_numerical(self, name_space, x_val):
        """Physika grad matches numerical gradient"""
        f = name_space["f"]
        x = torch.tensor(x_val)

        physika_grad = compute_grad(f, x)
        num_grad = numerical_gradient(f, x)[0]
        assert abs(physika_grad - num_grad) < r_tol


class TestDiffIfCosSin:
    """Gradients of f(x) = cos(x) if x>0 else sin(x).

    f'(x):
        x > 0: f'(x) = -sin(x)
        x ≤ 0: f'(x) =  cos(x)
    """

    @pytest.fixture()
    def name_space(self):
        """Call examples/diff_functions.phyk file"""
        return compile("diff_functions")

    @pytest.mark.parametrize(
        "x_val, expected_grad",
        [
            # x <= 0: f'(x) = cos(x)
            (-1.5, math.cos(-1.5)),
            (-0.5, math.cos(-0.5)),
            # x > 0: f'(x) = -sin(x)
            (0.5, -math.sin(0.5)),
            (1.5, -math.sin(1.5)),
            (3.14, -math.sin(3.14)),
        ])
    def test_physika_matches_analytical(self, name_space, x_val,
                                        expected_grad):
        """physika grad matches the analytical derivative"""
        f = name_space["f"]
        x = torch.tensor(x_val)
        physika_grad = compute_grad(f, x)
        assert abs(physika_grad - expected_grad) < r_tol

    @pytest.mark.parametrize("x_val", [-0.5, 0.5, 1.5])
    def test_physika_matches_numerical(self, name_space, x_val):
        """Test for numerical and physika gradient solutions"""
        f = name_space["f"]
        x = torch.tensor(x_val)
        physika_grad = compute_grad(f, x)
        num_grad = numerical_gradient(f, x)[0]
        assert abs(physika_grad - num_grad) < r_tol


class TestDiffThreshold:
    """
    L(t) = 3*(t-0.75)**2+0.1 if t>0.5 else (t**2)+2.0.

    L'(t):
        t > 0.5 : L'(t) = 6*(t - 0.75)
        t ≤ 0.5: L'(t) = 2*t
    """

    @pytest.fixture()
    def name_space(self):
        """Call examples/diff_threshold.phyk file"""
        return compile("diff_threshold")

    @pytest.mark.parametrize(
        "t_val, expected_grad",
        [
            # t > 0.5: L'(t) = 6*(t - 0.75)
            (0.9, 6 * (0.9 - 0.75)),
            (0.6, 6 * (0.6 - 0.75)),
            (0.75, 0.0),
            # t ≤ 0.5: L'(t) = 2*t
            (0.3, 2 * 0.3),
            (0.1, 2 * 0.1),
            (-0.5, 2 * -0.5),
        ])
    def test_physika_matches_analytical(self, name_space, t_val,
                                        expected_grad):
        """Physika matches the analytical derivative."""
        f = name_space["L"]
        t = torch.tensor(t_val)
        physika_grad = compute_grad(f, t)
        assert abs(physika_grad - expected_grad) < r_tol

    @pytest.mark.parametrize("t_val", [0.9, 0.6, -0.5])
    def test_physika_matches_numerical(self, name_space, t_val):
        """Physika grads matches numerical gradients."""
        f = name_space["L"]
        t = torch.tensor(t_val)
        physika_grad = compute_grad(f, t)
        num_grad = numerical_gradient(f, t)[0]
        assert abs(physika_grad - num_grad) < r_tol


class TestDiffIfElseClasses:
    """Gradients of PiecewiseNet.

    PiecewiseNet implements
    forward(x) = x**2 if x > 0 else -x.
        x > 0:  forward'(x) = 2x
        x ≤ 0:  forward'(x) = -1
    """

    @pytest.fixture()
    def name_space(self):
        return compile("if_else_contexts")

    @pytest.mark.parametrize(
        "x_val, expected_grad",
        [
            # x > 0: forward'(x) = 2x
            (2.0, 4.0),
            (1.0, 2.0),
            (0.5, 1.0),
            # x ≤ 0: forward'(x) = -1
            (-1.5, -1.0),
            (-1.0, -1.0),
            (-0.5, -1.0),
        ])
    def test_class_matches_analytical(self, name_space, x_val, expected_grad):
        """Class ifelse gradient matches the analytical derivative."""
        net = name_space["net"]
        x = torch.tensor(x_val)
        physika_grad = compute_grad(net, x)
        assert abs(physika_grad - expected_grad) < r_tol

    @pytest.mark.parametrize("x_val", [2.0, 1.0, -1.5, -0.5])
    def test_class_matches_numerical(self, name_space, x_val):
        """Class ifelse gradient matches the numerical gradient."""
        net = name_space["net"]
        x = torch.tensor(x_val)
        physika_grad = compute_grad(net, x)
        num_grad = numerical_gradient(net, x)[0]
        assert abs(physika_grad - num_grad) < r_tol


class TestDiffFor:
    """
    Tests for differentiable for-loops.
    """

    @pytest.fixture()
    def ns(self):
        return compile("diff_for")

    @pytest.mark.parametrize("s_val, expected", [
        (2.0, 6.0),
        (0.0, 6.0),
        (-1.0, 6.0),
    ])
    def test_sum_for_expr_analytical(self, ns, s_val, expected):
        f = ns["sum_for_expr"]
        g = compute_grad(f, torch.tensor(s_val))
        assert abs(float(g) - expected) < r_tol

    @pytest.mark.parametrize("s_val", [2.0, 0.0, -1.0])
    def test_sum_for_expr_numerical(self, ns, s_val):
        f = ns["sum_for_expr"]
        x = torch.tensor([s_val])
        g = compute_grad(f, torch.tensor(s_val))
        ng = numerical_gradient(lambda v: f(v[0]), x, h=1e-3)
        assert abs(float(g) - float(ng[0])) < r_tol

    @pytest.mark.parametrize("s_val, expected", [
        (1.0, 10.0),
        (3.0, 10.0),
        (-2.0, 10.0),
    ])
    def test_dot_with_arr_analytical(self, ns, s_val, expected):
        f = ns["dot_with_arr"]
        g = compute_grad(f, torch.tensor(s_val))
        assert abs(float(g) - expected) < r_tol

    @pytest.mark.parametrize("s_val", [1.0, 3.0, -2.0])
    def test_dot_with_arr_numerical(self, ns, s_val):
        f = ns["dot_with_arr"]
        x = torch.tensor([s_val])
        g = compute_grad(f, torch.tensor(s_val))
        ng = numerical_gradient(lambda v: f(v[0]), x, h=1e-3)
        assert abs(float(g) - float(ng[0])) < r_tol

    @pytest.mark.parametrize("s_val, expected", [
        (1.0, 10.0),
        (0.0, 10.0),
        (-1.0, 10.0),
    ])
    def test_matmul_scale_analytical(self, ns, s_val, expected):
        f = ns["matmul_scale"]
        g = compute_grad(f, torch.tensor(s_val))
        assert abs(float(g) - expected) < r_tol

    @pytest.mark.parametrize("s_val", [1.0, 0.0, -1.0])
    def test_matmul_scale_numerical(self, ns, s_val):
        f = ns["matmul_scale"]
        x = torch.tensor([s_val])
        g = compute_grad(f, torch.tensor(s_val))
        ng = numerical_gradient(lambda v: f(v[0]), x, h=1e-3)
        assert abs(float(g) - float(ng[0])) < r_tol

    @pytest.mark.parametrize("s_val, expected", [
        (1.0, 495.0),
        (0.0, 495.0),
        (-1.0, 495.0),
    ])
    def test_nested_sum_analytical(self, ns, s_val, expected):
        f = ns["nested_sum"]
        g = compute_grad(f, torch.tensor(s_val))
        assert abs(float(g) - expected) < r_tol

    @pytest.mark.parametrize("x_val, expected", [
        (2.0, [1.0, 2.0, 3.0]),
        (0.0, [1.0, 2.0, 3.0]),
        (-1.0, [1.0, 2.0, 3.0]),
    ])
    def test_scale_vec_jacobian_analytical(self, ns, x_val, expected):
        f = ns["scale_vec"]
        g = compute_grad(f, torch.tensor(x_val))
        for gi, ei in zip(g.tolist(), expected):
            assert abs(gi - ei) < r_tol

    @pytest.mark.parametrize("x_val", [2.0, 1.0, -0.5])
    def test_scale_vec_jacobian_numerical(self, ns, x_val):
        f = ns["scale_vec"]
        x = torch.tensor(x_val)
        h = 1e-4
        jac_num = (f(x + h) - f(x - h)) / (2 * h)
        g = compute_grad(f, x)
        for gi, ngi in zip(g.tolist(), jac_num.tolist()):
            assert abs(gi - ngi) < r_tol

    @pytest.mark.parametrize("x_val, expected", [
        (3.0, [6.0, 12.0, 18.0, 24.0]),
        (1.0, [2.0, 4.0, 6.0, 8.0]),
        (-2.0, [-4.0, -8.0, -12.0, -16.0]),
    ])
    def test_sq_vec_jacobian_analytical(self, ns, x_val, expected):
        f = ns["sq_vec"]
        g = compute_grad(f, torch.tensor(x_val))
        for gi, ei in zip(g.tolist(), expected):
            assert abs(gi - ei) < r_tol

    @pytest.mark.parametrize("x_val", [3.0, 1.0, -2.0])
    def test_sq_vec_jacobian_numerical(self, ns, x_val):
        f = ns["sq_vec"]
        x = torch.tensor(x_val)
        h = torch.tensor(1e-3)
        jac_num = (f(x + h) - f(x - h)) / (2 * h)
        g = compute_grad(f, x)
        for gi, ngi in zip(g.tolist(), jac_num.tolist()):
            assert abs(gi - ngi) < r_tol

    @pytest.mark.parametrize("x_val", [0.5, 1.0, -0.3])
    def test_cos_freqs_jacobian_analytical(self, ns, x_val):
        f = ns["cos_freqs"]
        g = compute_grad(f, torch.tensor(x_val))
        expected = [-(k + 1) * math.sin((k + 1) * x_val) for k in range(4)]
        for gi, ei in zip(g.tolist(), expected):
            assert abs(gi - ei) < r_tol

    @pytest.mark.parametrize("x_val", [0.5, 1.0, -0.3])
    def test_cos_freqs_jacobian_numerical(self, ns, x_val):
        f = ns["cos_freqs"]
        x = torch.tensor(x_val)
        h = torch.tensor(1e-4)
        jac_num = (f(x + h) - f(x - h)) / (2 * h)
        g = compute_grad(f, x)
        for gi, ngi in zip(g.tolist(), jac_num.tolist()):
            assert abs(gi - ngi) < r_tol

    @pytest.mark.parametrize("x_vals, expected_diag", [
        ([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]),
        ([0.5, 1.0, 2.0], [1.0, 2.0, 4.0]),
    ])
    def test_elementwise_sq_jacobian_analytical(self, ns, x_vals,
                                                expected_diag):
        f = ns["elementwise_sq"]
        x = torch.tensor(x_vals)
        jac = compute_grad(f, x)  # shape R[3, 3]
        assert jac.shape == (3, 3)
        for i, ei in enumerate(expected_diag):
            assert abs(jac[i, i].item() - ei) < r_tol
            for j in range(3):
                if j != i:
                    assert abs(jac[i, j].item()) < r_tol


class TestJacobian:
    """
    Tests for calculating jacobians.
    """

    @pytest.fixture()
    def ns(self):
        return compile("example_jacobians")

    @pytest.mark.parametrize("x_val, expected", [
        ([2.0, 3.0], [[3.0, 2.0], [1.0, 1.0]]),
        ([0.0, 3.0], [[3.0, 0.0], [1.0, 1.0]]),
        ([-1.0, 3.0], [[3.0, -1.0], [1.0, 1.0]]),
    ])
    def test_single_arg_jacobian(self, ns, x_val, expected):
        f = ns["single_arg_jacobian"]
        x = torch.tensor(x_val, dtype=torch.float32, requires_grad=True)
        J = compute_grad(f, x)
        assert J.shape == (2, 2)
        assert torch.allclose(J,
                              torch.tensor(expected, dtype=torch.float32),
                              atol=r_tol)

    @pytest.mark.parametrize(
        "state_val, theta_val, expected_state, expected_theta", [
            (
                [1.0, 2.0],
                [1.0, 0.3, 1.3, 0.5],
                [[0.4, -0.3], [1.0, -0.8]],
                [[1.0, -2.0, 0.0, 0.0], [0.0, 0.0, -2.0, 2.0]],
            ),
        ])
    def test_double_arg_jacobians(self, ns, state_val, theta_val,
                                  expected_state, expected_theta):
        f = ns["double_arg_jacobians"]

        state = torch.tensor(state_val,
                             dtype=torch.float32,
                             requires_grad=True)
        theta = torch.tensor(theta_val,
                             dtype=torch.float32,
                             requires_grad=True)

        J_state = compute_grad(f(state, theta), state)
        J_theta = compute_grad(f(state, theta), theta)

        assert J_state.shape == (2, 2)
        assert J_theta.shape == (2, 4)
        assert torch.allclose(J_state,
                              torch.tensor(expected_state,
                                           dtype=torch.float32),
                              atol=r_tol)
        assert torch.allclose(J_theta,
                              torch.tensor(expected_theta,
                                           dtype=torch.float32),
                              atol=r_tol)

    @pytest.mark.parametrize(
        "a_val, b_val, c_val, expected_a, expected_b, expected_c", [
            (
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
                [[3.0, 0.0], [1.0, 0.0]],
                [[1.0, 0.0], [5.0, 0.0]],
                [[1.0, 0.0], [3.0, 0.0]],
            ),
        ])
    def test_three_arg_jacobians(self, ns, a_val, b_val, c_val, expected_a,
                                 expected_b, expected_c):
        f = ns["three_arg_jacobians"]

        a = torch.tensor(a_val, dtype=torch.float32, requires_grad=True)
        b = torch.tensor(b_val, dtype=torch.float32, requires_grad=True)
        c = torch.tensor(c_val, dtype=torch.float32, requires_grad=True)

        J_a = compute_grad(f(a, b, c), a)
        J_b = compute_grad(f(a, b, c), b)
        J_c = compute_grad(f(a, b, c), c)

        assert J_a.shape == (2, 2)
        assert J_b.shape == (2, 2)
        assert J_c.shape == (2, 2)
        assert torch.allclose(J_a,
                              torch.tensor(expected_a, dtype=torch.float32),
                              atol=r_tol)
        assert torch.allclose(J_b,
                              torch.tensor(expected_b, dtype=torch.float32),
                              atol=r_tol)
        assert torch.allclose(J_c,
                              torch.tensor(expected_c, dtype=torch.float32),
                              atol=r_tol)


class TestNablaOperator:
    """
    Tests for nabla ``∇`` operator.
    """

    def test_nabla_operator(self):
        """Tests nabla at top, function, and loop levels."""

        # Top-level program
        src = ("def f(x: ℝ): ℝ:\n"
               "    return x**2\n"
               "\n"
               "x: ℝ = 2.0\n"
               "res: ℝ = ∇(f, x)")
        top_level_ns = run_phyk(src)
        assert top_level_ns["res"].item() == pytest.approx(4.0)

        # Function-level program
        src = ("def f(x: ℝ) : ℝ:\n"
               "    return x**2\n"
               "\n"
               "def slope(x: ℝ) : ℝ:\n"
               "    r: ℝ = ∇(f, x)\n"
               "    return r\n"
               "\n"
               "res: ℝ = slope(3.0)")
        function_level_ns = run_phyk(src)
        assert function_level_ns["res"].item() == pytest.approx(6.0)

        # Loop-level program
        src = ("def f(x: ℝ) : ℝ:\n"
               "    return x**2\n"
               "\n"
               "x, lr: ℝ = 2.0, 0.1\n"
               "\n"
               "for i:ℕ(5):\n"
               "    x = x - lr * ∇(f, x)\n"
               "print(x)")
        loop_level_ns = run_phyk(src)
        assert loop_level_ns["x"].item() == pytest.approx(0.65536)


class TestNestedNabla:
    """
    Tests for nested ``∇``, i.e. derivatives of derivatives.
    """

    defs = ("def f(x: ℝ): ℝ:\n"
            "    return sin(x)\n"
            "\n"
            "def g(x: ℝ, y: ℝ): ℝ:\n"
            "    return x**2 * y**3\n"
            "\n"
            "def line(x: ℝ): ℝ:\n"
            "    return 3.0 * x\n"
            "\n"
            "def q(v: ℝ[2]): ℝ:\n"
            "    return v[0]**2 * v[1] + v[1]**3\n"
            "\n"
            "def vf(v: ℝ[2]): ℝ[2]:\n"
            "    return [v[0]**2, v[0] * v[1]]\n"
            "\n")

    def run(self, src: str) -> torch.Tensor:
        """Run *src* and return its variable ``res``."""
        return run_phyk(self.defs + src)["res"]

    @pytest.mark.parametrize(
        "expr, expected",
        [
            # user function, function name and builtin as the inner argument
            ("∇(∇(f(x), x), x)", -math.sin(0.5)),
            ("∇(∇(f, x), x)", -math.sin(0.5)),
            ("∇(sin(x), x)", math.cos(0.5)),
            ("∇(∇(sin(x), x), x)", -math.sin(0.5)),
            # arithmetic as the inner argument
            ("∇(∇(x**3, x), x)", 3.0),
            # third order
            ("∇(∇(∇(f(x), x), x), x)", -math.cos(0.5)),
            # inner ∇ inside a larger expression (used to be a constant)
            ("∇(2.0 * ∇(f(x), x) + x, x)", 1.0 - 2.0 * math.sin(0.5)),
            # composed calls
            ("∇(f(line(x)), x)", 3.0 * math.cos(1.5)),
            # a derivative that does not depend on x has derivative 0
            ("∇(∇(line(x), x), x)", 0.0),
            ("∇(∇(3.0 * x, x), x)", 0.0),
        ])
    def test_scalar(self, expr, expected):
        """Nested derivatives of scalar functions."""
        res = self.run(f"x: ℝ = 0.5\nres = {expr}\n")
        assert res.item() == pytest.approx(expected, abs=1e-5)
        # the outermost result is detached
        assert not res.requires_grad

    def test_mixed_partials(self):
        """∂²g/∂x∂y of g = x² y³ in both orders, at (2, 3)."""
        xy = self.run("x: ℝ = 2.0\ny: ℝ = 3.0\nres = ∇(∇(g(x, y), x), y)\n")
        yx = self.run("x: ℝ = 2.0\ny: ℝ = 3.0\nres = ∇(∇(g(x, y), y), x)\n")
        assert xy.item() == pytest.approx(108.0)
        assert yx.item() == pytest.approx(108.0)

    def test_inside_functions(self):
        """Nested ∇ in a function body, and ∇ of a function using ∇."""
        res = self.run("def d2f(x: ℝ): ℝ:\n"
                       "    return ∇(∇(f(x), x), x)\n"
                       "\n"
                       "res = d2f(0.5)\n")
        assert res.item() == pytest.approx(-math.sin(0.5), abs=1e-5)
        res = self.run("def df(x: ℝ): ℝ:\n"
                       "    return ∇(f(x), x)\n"
                       "\n"
                       "def d2f(x: ℝ): ℝ:\n"
                       "    return ∇(df(x), x)\n"
                       "\n"
                       "res = d2f(0.5)\n")
        assert res.item() == pytest.approx(-math.sin(0.5), abs=1e-5)

    def test_local_held_constant(self):
        """A local computed from x is constant in ∇(…, x)."""
        res = self.run("def k(x: ℝ): ℝ:\n"
                       "    a: ℝ = x**2\n"
                       "    return ∇(∇(g(x, a), x), x)\n"
                       "\n"
                       "res = k(2.0)\n")
        assert res.item() == pytest.approx(2.0 * 4.0**3)

    def test_pde_residual(self):
        """u = e⁻ᵗ sin x satisfies the heat equation u_t = u_xx."""
        res = self.run("def u(x: ℝ, t: ℝ): ℝ:\n"
                       "    return exp(-t) * sin(x)\n"
                       "\n"
                       "def residual(x: ℝ, t: ℝ): ℝ:\n"
                       "    return ∇(u(x, t), t) - ∇(∇(u(x, t), x), x)\n"
                       "\n"
                       "res = residual(0.7, 0.3)\n")
        assert res.item() == pytest.approx(0.0, abs=1e-5)

    def test_loss_with_derivative(self):
        """Gradient in a of (u_x)² with u = sin(a x), x = 0.5, at a = 1."""
        res = self.run("def u(x: ℝ, a: ℝ): ℝ:\n"
                       "    return sin(a * x)\n"
                       "\n"
                       "def loss(a: ℝ): ℝ:\n"
                       "    x: ℝ = 0.5\n"
                       "    ux: ℝ = ∇(u(x, a), x)\n"
                       "    return ux**2\n"
                       "\n"
                       "a: ℝ = 1.0\n"
                       "res = ∇(loss(a), a)\n")
        expected = 2.0 * math.cos(0.5)**2 - 0.5 * math.sin(1.0)
        assert res.item() == pytest.approx(expected, abs=1e-5)

    def test_through_gradient_descent(self):
        """∇ through three gradient steps z ← z - ¼ ∂/∂z (z - a)²."""
        res = self.run("def h(z: ℝ, a: ℝ): ℝ:\n"
                       "    return (z - a)**2\n"
                       "\n"
                       "def opt(a: ℝ): ℝ:\n"
                       "    z: ℝ = 0.0\n"
                       "    for s: ℕ(3):\n"
                       "        z = z - 0.25 * ∇(h(z, a), z)\n"
                       "    return z\n"
                       "\n"
                       "a: ℝ = 1.0\n"
                       "res = ∇(opt(a), a)\n")
        assert res.item() == pytest.approx(0.875)

    def test_class_method(self):
        """Nested ∇ in a class method that uses a field."""
        res = self.run("class Osc:\n"
                       "    w: ℝ\n"
                       "    def uxx(x: ℝ): ℝ:\n"
                       "        return ∇(∇(sin(this.w * x), x), x)\n"
                       "\n"
                       "o: Osc = Osc(2.0)\n"
                       "res = o.uxx(0.5)\n")
        assert res.item() == pytest.approx(-4.0 * math.sin(1.0), abs=1e-5)

    def test_hessian(self):
        """∇∇ of a scalar function of a vector is its Hessian."""
        res = self.run("v: ℝ[2] = [1.0, 2.0]\nres = ∇(∇(q(v), v), v)\n")
        assert torch.allclose(res.cpu(),
                              torch.tensor([[4.0, 2.0], [2.0, 12.0]]))

    def test_jacobian_of_jacobian(self):
        """∇∇ of a vector function has shape (out, in, in)."""
        res = self.run("v: ℝ[2] = [1.0, 2.0]\nres = ∇(∇(vf(v), v), v)\n")
        expected = torch.tensor([[[2.0, 0.0], [0.0, 0.0]],
                                 [[0.0, 1.0], [1.0, 0.0]]])
        assert torch.allclose(res.cpu(), expected)

    def test_matches_torch_func(self):
        """Orders 1 to 4 agree with ``torch.func.grad``."""

        def func(t):
            return torch.exp(torch.sin(t)) * t**2 + torch.log(1 + t**2)

        def derivative(p):
            return lambda t: compute_grad(p, t)

        mine, ref = func, func
        for _ in range(4):
            mine, ref = derivative(mine), torch.func.grad(ref)
            for val in (0.3, 1.1, -0.7):
                t = torch.tensor(val)
                assert mine(t).item() == pytest.approx(ref(t).item(),
                                                       rel=1e-3)

    def test_constant_still_an_error(self):
        """
        ∇ of something unrelated to x is an error, also when nested; it must
        not turn into a silent zero.
        """
        src = "x: ℝ[2] = [0.0, 0.5]\nu: ℝ[2] = [0.0, 0.4]\n"
        for expr in ("∇(u, x)", "∇(∇(u, x), x)"):
            with pytest.raises(RuntimeError):
                self.run(f"{src}res = {expr}\n")

    def test_lost_dependence_is_an_error(self):
        """
        A nested array literal copies its elements out of the autograd graph,
        so the derivative is unknown; it must not turn into a silent zero.
        """
        with pytest.raises(RuntimeError, match="nested ∇"):
            self.run("def mat(x: ℝ): ℝ[2, 2]:\n"
                     "    return [[∇(f(x), x), 0.0], [0.0, 1.0]]\n"
                     "\n"
                     "x: ℝ = 0.5\n"
                     "res = ∇(mat(x), x)\n")

    def test_nesting_state_after_error(self):
        """An error inside ∇ leaves later calls unaffected."""
        x = torch.tensor(2.0)
        with pytest.raises(ZeroDivisionError):
            compute_grad(lambda t: 1 / 0, x)
        res = compute_grad(lambda t: t**3, x)
        assert res.item() == pytest.approx(12.0)
        assert not res.requires_grad
