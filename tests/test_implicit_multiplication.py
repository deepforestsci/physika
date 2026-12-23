import pytest
from tests.conftest import exec_phyk


@pytest.fixture(scope="module")
def ns():
    """
    Execute implicit_multiplication.phyk, build unified AST, execute; return
    namespace.
    """
    return exec_phyk("implicit_multiplication")


class TestImplicitMul:
    """
    Tests for `examples/implicit_multiplication.phyk`
    file.
    """

    def test_program_level(self, ns):
        # Test program level
        assert ns["mul_xy"] == 2
        assert ns["mul_xyz"] == 6
        assert ns["mul_scalar"] == 4
        assert ns["mul_grouped"] == 6

    def test_function_level(self, ns):
        # Test function level
        assert ns["simple_multiply_result"] == 2
        assert ns["assign_multiply_result"] == 4

    def test_class_level(self, ns):
        # Test class level
        assert ns["class_results"] == 2.0

    def test_differentiability(self, ns):
        # Test differentiability
        assert ns["grad_results"] == 4.0

    def test_equations(self, ns):
        # Test equations
        assert ns["gravitational_results"] == pytest.approx(-62563050.69)
