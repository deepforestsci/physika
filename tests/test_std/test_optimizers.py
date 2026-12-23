from tests.conftest import run_phyk, type_errors
import torch

PHYK = "physika/std/optimizers.phyk"


class TestAdam:
    """Test suites for the ``adam`` optimizer step."""

    def test_basic_import(self):
        # Test importing adam gives no errors.
        src = "from std.optimizers import adam\n"
        assert type_errors(src, PHYK) == []

    def test_first_step(self):
        # On the first step m_hat = g and v_hat = g**2, so the parameter
        # moves by lr * sign(g): 1.0 - 0.1 = 0.9. t goes from 1 to 2.
        src = ("from std.optimizers import adam\n"
               "r: ℝ[4] = adam(1.0, 2.0, 0.0, 0.0, 1.0, 0.1)\n")
        r = run_phyk(src, PHYK)["r"]
        assert abs(float(r[0]) - 0.9) < 1e-6
        assert abs(float(r[1]) - 0.2) < 1e-6
        assert abs(float(r[2]) - 0.004) < 1e-6
        assert abs(float(r[3]) - 2.0) < 1e-6

    def test_matches_torch_adam(self):
        # Ten steps on f(a) = (a - 3)**2 must follow torch.optim.Adam.
        src = ("from std.optimizers import adam\n"
               "def f(a: ℝ): ℝ:\n"
               "    return (a - 3.0)**2\n"
               "a: ℝ = 0.0\n"
               "m: ℝ = 0.0\n"
               "v: ℝ = 0.0\n"
               "t: ℝ = 1.0\n"
               "for i: ℕ(10):\n"
               "    g = grad(f, a)\n"
               "    r = adam(a, g, m, v, t, 0.1)\n"
               "    a = r[0]\n"
               "    m = r[1]\n"
               "    v = r[2]\n"
               "    t = r[3]\n")
        ns = run_phyk(src, PHYK)
        p = torch.tensor(0.0, requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.1)
        for _ in range(10):
            opt.zero_grad()
            ((p - 3.0)**2).backward()
            opt.step()
        assert abs(float(ns["a"].detach()) - float(p.detach())) < 1e-5

    def test_zero_gradient_keeps_parameter(self):
        # With no gradient and no history the parameter must not move.
        src = ("from std.optimizers import adam\n"
               "r: ℝ[4] = adam(1.5, 0.0, 0.0, 0.0, 1.0, 0.1)\n")
        r = run_phyk(src, PHYK)["r"]
        assert abs(float(r[0]) - 1.5) < 1e-6
        assert torch.isfinite(r).all()
