import pytest
from tests.conftest import exec_phyk


@pytest.fixture(scope="module")
def ns():
    """
    Execute superscript_notation.phyk, build unified AST,
    execute; return namespace.
    """
    return exec_phyk("superscript_notation")


class TestSuperscript:
    """
    Tests for superscript notation.
    """

    def test_program_level(self, ns):
        # Test program level code.
        assert ns["square_r"] == 4.0
        assert ns["cube_r"] == 8.0
        assert ns["fourth_r"] == 16.0

        assert ns["power_n"] == 8.0
        assert ns["next_power"] == 16.0
        assert ns["previous_power"] == 4.0

        assert ns["r_2_2"] == pytest.approx(4.59479341998814)

    def test_function_level(self, ns):
        # Test function level
        assert ns["ki"] == 0.5

    def test_class_level(self, ns):
        # Test class level
        assert ns["rectangle_diagonal"] == 5.0

    def test_differentiability(self, ns):
        # Test differentiability
        assert ns["grad_value"] == 4.0
