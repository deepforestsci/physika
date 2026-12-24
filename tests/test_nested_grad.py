import pytest
from tests.conftest import run_phyk

HEAD = ("def f(x: ℝ): ℝ:\n    return {}\n"
        "def df(x: ℝ): ℝ:\n    return ∇(f, x)\n"
        "def ddf(x: ℝ): ℝ:\n    return ∇(df, x)\n")

@pytest.mark.parametrize("body,expr,want", [
    ("x**4", "∇(f, 2.0)", 32.0),
    ("x**5", "∇(df, 2.0)", 160.0),
    ("x**5", "∇(ddf, 2.0)", 240.0),
    ("x**4", "∇(df, 3.0)", 108.0),
    ("sin(x)", "∇(df, 1.0)", -0.841471),
    ("3.0 * x", "∇(df, 2.0)", 0.0),
    ("x * x", "∇(ddf, 2.0)", 0.0),
    ("7.0", "∇(f, 2.0)", 0.0),
])
def test_nested(body, expr, want):
    ns = run_phyk(HEAD.format(body) + "r: ℝ = " + expr + "\n")
    assert float(ns["r"]) == pytest.approx(want, abs=1e-4)

def test_chain_through_inner_gradient():
    ns = run_phyk(HEAD.format("x**4") +
                  "def g(x: ℝ): ℝ:\n    return x * df(x)\nr: ℝ = ∇(g, 2.0)\n")
    assert float(ns["r"]) == pytest.approx(128.0)


F = "def f(x: ℝ): ℝ:\n    return {}\n"

@pytest.mark.parametrize("body,expr,want", [
    ("x**4", "∇(∇(f(x), x), x)", 48.0),
    ("x**5", "∇(∇(∇(f(x), x), x), x)", 240.0),
    ("3.0 * x", "∇(∇(f(x), x), x)", 0.0),
    ("x**4", "grad(grad(f(x), x), x)", 48.0),
])
def test_direct_top_level(body, expr, want):
    ns = run_phyk(F.format(body) + "x: ℝ = 2.0\nr: ℝ = " + expr + "\n")
    assert float(ns["r"]) == pytest.approx(want)

def test_direct_inside_function():
    ns = run_phyk(F.format("x**4") +
                  "def h(x: ℝ): ℝ:\n    return ∇(∇(f(x), x), x)\n"
                  "r: ℝ = h(2.0)\n")
    assert float(ns["r"]) == pytest.approx(48.0)
