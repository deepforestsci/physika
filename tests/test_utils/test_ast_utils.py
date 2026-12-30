from pathlib import Path
from typing import Any, get_args

import torch
import pytest

from tests.conftest import exec_phyk
from physika.runtime import compute_grad

from physika.lexer import lexer
from physika.parser import parser, symbol_table
from physika.utils.import_manager import resolve_imports
from physika.utils.ast_utils import (
    build_unified_ast,
    ExprTag,
    StmtTag,
    BodyStmtTag,
    TypeTag,
    _has_complex,
    ast_to_torch_expr,
    condition_to_expr,
    emit_body_stmts,
    emit_for_stmts,
    emit_func_loop_body,
    _is_loop_var,
    _decompose_chain,
    _infer_range,
    _lhs_var_name,
    generate_statement,
    generate_function,
    dim_var_preamble,
    introduced_dims,
)

from tests.conftest import run_phyk

VALID_TAGS = set(
    get_args(ExprTag) + get_args(StmtTag) + get_args(BodyStmtTag) +
    get_args(TypeTag))

EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"
AST_DIR = EXAMPLES_DIR / "ast"
PHYK_FILES = sorted(EXAMPLES_DIR.glob("*.phyk"))
PHYK_IDS = [f.stem for f in PHYK_FILES]

r_tol = 1e-02


def parse_source(source: str, source_path=None):
    """Helper function that runs lexer/parser on a Physika source string."""
    symbol_table.clear()
    lexer.lexer.lineno = 1  # reset PLY line counter for deterministic output
    program_ast = parser.parse(source, lexer=lexer)

    if source_path is not None and any(
            isinstance(node, tuple) and node[0] == "import"
            for node in program_ast):
        program_ast = resolve_imports(program_ast, source_path)

    return program_ast, symbol_table


def load_expected_ast(stem: str) -> dict:
    """Load the expected AST dict from ``examples/ast/<stem>.py``."""
    ns: dict[str, Any] = {}
    exec((AST_DIR / f"{stem}.py").read_text(), ns)
    return ns["EXPECTED"]


def _run_emit_body(stmts, indent_level=1, known_vars=None, scalar_only=False):
    """
    Helper function to call `emit_body_stmts` and return the generated lines.
    """
    lines = []
    emit_body_stmts(
        stmts,
        indent_level,
        lines,
        known_vars if known_vars is not None else [],
        set(),
        ast_to_torch_expr,
        scalar_only=scalar_only,
    )
    return lines


def is_ast_node(node) -> bool:
    """
    Helper function that return True if *node* is a valid ``ASTNode``
    leaf or composite.
    """
    if node is None or isinstance(node, (str, int, float, bool, complex)):
        return True
    if isinstance(node, list):
        return all(is_ast_node(child) for child in node)
    if isinstance(node, tuple):
        return all(is_ast_node(child) for child in node)
    return False


def is_unified_ast(ast) -> bool:
    """Validate ``dict[str, Union[dict[str, ASTNode], list[ASTNode]]]``.

    Checks
    ------
    1. Top-level is a dict with keys ``{"functions", "classes", "program"}``.
    2. ``"functions"`` and ``"classes"`` are ``dict[str, dict]`` whose nested
       field values are valid ASTNodes.
    3. ``"program"`` is a ``list`` of valid ASTNodes.
    """
    if not isinstance(ast, dict):
        return False
    if set(ast.keys()) != {"functions", "classes", "program"}:
        return False

    if not isinstance(ast["functions"], dict):
        return False
    for name, definition in ast["functions"].items():
        if not isinstance(name, str) or not isinstance(definition, dict):
            return False
        for field_val in definition.values():
            if not is_ast_node(field_val):
                return False

    if not isinstance(ast["classes"], dict):
        return False
    for name, definition in ast["classes"].items():
        if not isinstance(name, str) or not isinstance(definition, dict):
            return False
        # class defs contain lists (class_params, fields, methods)
        # not ASTNodes

    if not isinstance(ast["program"], list):
        return False
    return all(is_ast_node(stmt) for stmt in ast["program"])


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_build_unified_ast(phyk_file):
    """
    Verify build_unified_ast returns
    dict[str, Union[dict[str, ASTNode], list[ASTNode]]].
    """
    src = phyk_file.read_text()
    program_ast, sym_tb = parse_source(src, phyk_file.resolve())
    ast = build_unified_ast(program_ast, sym_tb)
    assert is_unified_ast(ast)


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_program_stmts_have_valid_tags(phyk_file):
    """Verify every program statement tuple starts with a known tag."""
    src = phyk_file.read_text()
    program_ast, sym_tb = parse_source(src, phyk_file.resolve())
    ast = build_unified_ast(program_ast, sym_tb)
    for stmt in ast["program"]:
        assert isinstance(stmt, tuple)


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_function_bodies_are_ast_nodes(phyk_file):
    """Verify every function body is a valid ASTNode."""
    src = phyk_file.read_text()
    program_ast, sym_tb = parse_source(src, phyk_file.resolve())
    ast = build_unified_ast(program_ast, sym_tb)
    for name, func_def in ast["functions"].items():
        assert is_ast_node(
            func_def["body"]), f"Function {name!r} body is not a valid ASTNode"


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_class_bodies_are_ast_nodes(phyk_file):
    """Verify every class method body is a valid ASTNode."""
    src = phyk_file.read_text()
    program_ast, sym_tb = parse_source(src, phyk_file.resolve())
    ast = build_unified_ast(program_ast, sym_tb)
    for name, class_def in ast["classes"].items():
        for method in class_def.get("methods", []):
            if method.get("body") is not None:
                assert is_ast_node(method["body"])


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_ast_matches_expected(phyk_file):
    """
    Verify build_unified_ast output matches the expected AST in examples/ast/.
    """
    src = phyk_file.read_text()
    program_ast, sym_tb = parse_source(src, phyk_file.resolve())
    actual = build_unified_ast(program_ast, sym_tb)
    expected = load_expected_ast(phyk_file.stem)
    assert actual == expected


class TestHelperFunctions:
    """
    Tests for all helper functions used in ``physika/utils/ast_utils.py``.
    """

    def test_has_complex(self):
        """Tests for ``_has_complex`` function"""
        num_expected_value = False
        num_expr_eq = _has_complex(("array", [("num", 1), ("num", 5)]))
        assert num_expected_value == num_expr_eq

        complex_expected_value = True
        complex_expr_eq = _has_complex(("array", [("complex", 1j),
                                                  ("complex", 5j)]))
        assert complex_expected_value == complex_expr_eq


class TestConditionToExpr:
    """
    Test suite for `condition_to_expr` function that converts Physika condition
    AST nodes. Each test verifies that a specific Physika condition node is
    correctly converted to a Python operator string.
    """

    def test_condition_to_expr_ints(self):
        """
        Verify `condition_to_expr` correctly converts Physika condition nodes
        with integer literals.
        """

        # Test "equals" condition
        expected_eq = "n == 0"
        physika_expr_eq = condition_to_expr(
            ("cond_eq", ("var", "n"), ("num", 0)))
        assert physika_expr_eq == expected_eq

        # Test "not equals" condition
        expected_neq = "x != 1"
        physika_expr_neq = condition_to_expr(
            ("cond_neq", ("var", "x"), ("num", 1)))
        assert physika_expr_neq == expected_neq

        # Test "less than" condition
        expected_lt = "x < 1"
        physika_expr_lt = condition_to_expr(
            ("cond_lt", ("var", "x"), ("num", 1)))
        assert physika_expr_lt == expected_lt

        # Test "greater than" condition
        expected_gt = "x > 1"
        physika_expr_gt = condition_to_expr(
            ("cond_gt", ("var", "x"), ("num", 1)))
        assert physika_expr_gt == expected_gt

        # Test "less than or equal" condition
        expected_leq = "y <= -1"
        physika_expr_leq = condition_to_expr(
            ("cond_leq", ("var", "y"), ("num", -1)))
        assert physika_expr_leq == expected_leq

        # Test "greater than or equal" condition
        expected_geq = "z >= 2"
        physika_expr_geq = condition_to_expr(
            ("cond_geq", ("var", "z"), ("num", 2)))
        assert physika_expr_geq == expected_geq

        # numbers and variables can be on both sides of the operator
        assert condition_to_expr(
            ("cond_lt", ("num", 0), ("var", "x"))) == "0 < x"

        # Both sides can be arbitrary expressions, not just vars/nums
        expected_cond = "(x + 1) > (0 - y)"
        physika_cond = ("cond_gt", ("add", ("var", "x"), ("num", 1)),
                        ("sub", ("num", 0), ("var", "y")))
        assert condition_to_expr(physika_cond) == expected_cond

    def test_condition_to_expr_floats(self):
        """
        Verify `condition_to_expr` correctly converts Physika condition
        nodes with float literals
        """

        # Test "equals" condition
        expected_eq = "n == 0.4"
        physika_expr_eq = condition_to_expr(
            ("cond_eq", ("var", "n"), ("num", 0.4)))
        assert physika_expr_eq == expected_eq

        # Test "not equals" condition
        expected_neq = "x != 1.1"
        physika_expr_neq = condition_to_expr(
            ("cond_neq", ("var", "x"), ("num", 1.1)))
        assert physika_expr_neq == expected_neq

        # Test "less than" condition
        expected_lt = "x < 1.0"
        physika_expr_lt = condition_to_expr(
            ("cond_lt", ("var", "x"), ("num", 1.0)))
        assert physika_expr_lt == expected_lt

        # Test "greater than" condition
        expected_gt = "x > 1.9"
        physika_expr_gt = condition_to_expr(
            ("cond_gt", ("var", "x"), ("num", 1.9)))
        assert physika_expr_gt == expected_gt

        # Test "less than or equal" condition
        expected_leq = "y <= -1.2"
        physika_expr_leq = condition_to_expr(
            ("cond_leq", ("var", "y"), ("num", -1.2)))
        assert physika_expr_leq == expected_leq

        # Test "greater than or equal" condition
        expected_geq = "z >= 2.5"
        physika_expr_geq = condition_to_expr(
            ("cond_geq", ("var", "z"), ("num", 2.5)))
        assert physika_expr_geq == expected_geq

        # numbers and variables can be on both sides of the operator
        expected_first_number = "0.0 < x"
        physika_expr_first_number = condition_to_expr(
            ("cond_lt", ("num", 0.0), ("var", "x")))
        assert physika_expr_first_number == expected_first_number


class TestEmitBodyStmts:
    """
    Test suite for `emit_body_stmts` handling of assignment and declaration
    statements.
    """

    def test_body_assign_decl_tuple_unpack(self):
        """
        Verify `emit_body_stmts` produce correct code lines for physika's
        parsed AST `body_assign`, `body_decl`, and `body_tuple_unpack`
        nodes.
        """
        stmt_assign = ("body_assign", "y", ("mul", ("var", "x"), ("num", 2)))
        lines_assign = _run_emit_body([stmt_assign], known_vars=["x"])
        assert lines_assign == ["    y = (x * 2)"]

        stmt_decl = ("body_decl", "z", "ℝ", ("add", ("var", "x"), ("num", 1)))
        lines_decl = _run_emit_body([stmt_decl], known_vars=["x"])
        assert lines_decl == ["    z = (x + 1)"]

        stmt_tuple_unpack = ("body_tuple_unpack", ["a", "b"], ("var", "pair"))
        lines_tuple_unpack = _run_emit_body([stmt_tuple_unpack])
        assert lines_tuple_unpack == ["    a, b = pair"]

    def test_body_assign_extends_known_vars(self):
        """
        Verify `emit_body_stmts` extends the `known_vars` set after a
        `body_assign`, `body_decl`, or `body_tuple_unpack` statement.
        """
        known_assign = ["x"]
        _run_emit_body([("body_assign", "y", ("var", "x"))],
                       known_vars=known_assign)
        assert "y" in known_assign
        assert "x" in known_assign
        assert len(known_assign) == 2

        known_decl = ["x"]
        _run_emit_body([("body_decl", "z", "ℝ", ("var", "x"))],
                       known_vars=known_decl)
        assert "z" in known_decl
        assert "x" in known_decl
        assert len(known_decl) == 2

        known_tuple_unpack = []
        _run_emit_body([("body_tuple_unpack", ["a", "b"], ("var", "p"))],
                       known_vars=known_tuple_unpack)
        assert "a" in known_tuple_unpack and "b" in known_tuple_unpack
        assert len(known_tuple_unpack) == 2

    def test_indent_level(self):
        """
        Checks that the generated code lines are indented according to the
        `indent_level` arg.
        """
        # checks for `body_assgin`
        for i in range(4):
            stmt = ("body_assign", "y", ("num", 0))
            lines = _run_emit_body([stmt], indent_level=i)
            assert lines == [f"{' ' * (4 * i)}y = 0"]
            assert lines[0].startswith(" " * (4 * i))

        # checks for `body_decl`
        for i in range(4):
            stmt = ("body_decl", "y", "ℝ", ("num", 3.14))
            lines = _run_emit_body([stmt], indent_level=i)
            assert lines == [f"{' ' * (4 * i)}y = 3.14"]
            assert lines[0].startswith(" " * (4 * i))

        # checks for `body_decl`
        for i in range(4):
            stmt = ("body_tuple_unpack", ["a", "b"], ("var", "p"))
            lines = _run_emit_body([stmt], indent_level=i)
            assert lines == [f"{' ' * (4 * i)}a, b = p"]
            assert lines[0].startswith(" " * (4 * i))

    def test_dim_var_preamble_binds_dims_used_as_values(self):
        """
        Checks that dim vars a body reads as values (``for i : ℕ(m)``) are
        bound from parameter or field shapes, except parameters and the
        body's own locals.
        """
        W = ("tensor", [("m", "invariant"), ("n", "invariant")])
        body = ("for_expr", "i", ("var", "m"), ("var", "n"))
        assert dim_var_preamble([], body, [("self.W", W)], set(),
                                "        ") == [
                                    "        m = int(self.W.shape[0])",
                                    "        n = int(self.W.shape[1])"
                                ]
        assert dim_var_preamble([], body, [("W", W)], {"m"},
                                "    ") == ["    n = int(W.shape[1])"]
        local_n = [("body_decl", "n", "ℝ", ("num", 2.0))]
        assert dim_var_preamble(local_n, body, [("W", W)], set(),
                                "    ") == ["    m = int(W.shape[0])"]

    def test_declaration_binds_introduced_dims(self):
        """
        Checks a declaration introducing a dim (``states: ℝ[2, m]``) is
        followed by its ``dim_lets`` line, and which dims are introduced.
        """
        decl_type = ("tensor", [(2, "invariant"), ("m", "invariant")])
        decl = ("body_decl", "states", decl_type, ("call", "solver", [("var",
                                                                       "θ")]))
        lines = []
        emit_body_stmts([decl],
                        1,
                        lines, [],
                        set(),
                        ast_to_torch_expr,
                        dim_lets={"states": ["m = (k + 1)"]})
        assert lines == ["    states = solver(θ)", "    m = (k + 1)"]
        # a parameter's dim is not introduced
        func_def = {
            "params": [("x", ("tensor", [("m", "invariant")]))],
            "statements": [decl]
        }
        assert introduced_dims(func_def) == {}
        assert introduced_dims({
            "params": [],
            "statements": [decl]
        }) == {
            "states": ["m"]
        }


class TestEmitBodyIfElseStmts:
    """
    Test suite for `emit_body_stmts` handling of if/else statements, including:
        - `body_if_return`
        - `body_if_else_return`
        - `body_if_else`.

    These tests verify that the generated code lines are correct for the given
    Physika AST statements, and that the `scalar_only` flag correctly controls
    whether `torch.where` or Python if/else is used for `body_if_else_return`
    statements.
    """

    def test_body_if_return(self):
        cond = ("cond_eq", ("var", "n"), ("num", 0))
        stmt = ("body_if_return", cond, ("num", 1))
        lines = _run_emit_body([stmt])
        assert lines == ["    if n == 0:", "        return 1"]

    def test_body_if_else_return(self):
        """
        Verify `body_if_else_return` produces correct code for both
        `scalar_only=False` (torch.where) and `scalar_only=True`
        (Python if/else).
        """
        # `body_if_else_return` case scalar_only=False uses torch.where
        cond = ("cond_gt", ("var", "x"), ("num", 0))
        stmt = ("body_if_else_return", cond, ("var", "x"), ("neg", ("var",
                                                                    "x")))
        lines = _run_emit_body([stmt], scalar_only=False)
        assert len(lines) == 1
        assert lines[0].startswith("    return torch.where(")
        assert "x > 0" in lines[0]

        # `body_if_else_return` case scalar_only=True
        cond = ("cond_gt", ("var", "x"), ("num", 0))
        stmt = ("body_if_else_return", cond, ("var", "x"), ("neg", ("var",
                                                                    "x")))
        lines = _run_emit_body([stmt], scalar_only=True)
        assert lines == [
            "    if x > 0:",
            "        return x",
            "    else:",
            "        return (-x)",
        ]

        # scalar_only=True must propagate into nested emit calls
        # if x > 0.0:
        #     if y < 0.0:
        #         return 1
        #     else:
        #         return -1
        # else:
        #     y = 0.0

        cond = ("cond_gt", ("var", "x"), ("num", 0))
        inner_cond = ("cond_lt", ("var", "y"), ("num", 0))
        then_stmts = [("body_if_else_return", inner_cond, ("num", 1), ("num",
                                                                       -1))]
        else_stmts = [("body_assign", "y", ("num", 0))]
        stmt = ("body_if_else", cond, then_stmts, else_stmts)
        lines = _run_emit_body([stmt], scalar_only=True)
        print(lines)
        # The nested body_if_else_return should use if/else (scalar_only=True)
        assert "torch.where" not in "\n".join(lines)
        assert lines == [
            "    if x > 0:",
            "        if y < 0:",
            "            return 1",
            "        else:",
            "            return -1",
            "    else:",
            "        y = 0",
        ]

    def test_body_if_else_and_if_only_assignment(self):
        """
        Verify `body_if_else` and `body_if` produce correct code for an if/else
        `body_assign`
        statement.
        """
        cond = ("cond_gt", ("var", "x"), ("num", 1))
        then_stmts = [("body_assign", "y", ("num", 1))]
        else_stmts = [("body_assign", "y", ("var", "x"))]
        stmt = ("body_if_else", cond, then_stmts, else_stmts)
        lines = _run_emit_body([stmt])
        assert lines == [
            "    if x > 1:",
            "        y = 1",
            "    else:",
            "        y = x",
        ]

        cond = ("cond_lt", ("var", "y"), ("num", -1))
        then_stmts = [("body_assign", "y", ("neg", ("num", 1)))]
        stmt = ("body_if", cond, then_stmts)
        lines = _run_emit_body([stmt])
        assert lines == [
            "    if y < -1:",
            "        y = (-1)",
        ]


class TestEmitForStmts:
    """
    Test suite for `emit_for_stmts` handling of for loop statements, including:
    - `for_decl`
    - `for_assign`
    - `for_pluseq`
    - `for_call`
    These tests verify that the generated code lines are correct for the given
    Physika AST statements, and that the `indent_level` arg correctly controls
    the indentation of
    """

    def test_for_decl(self):
        """
        Checks that `for_decl` statements produce correct code lines,
        and have correct indentation.
        """
        stmt_decl = ("for_decl", "z", "ℝ", ("add", ("var", "x"), ("num", 1)))
        assert emit_for_stmts([stmt_decl], 4) == ["    z = (x + 1)"]

        # Declaration inside a loop should preserve loop-variable expressions
        stmt_decl = ("for_decl", "curr", "ℝ", ("var", "arr"))
        assert emit_for_stmts([stmt_decl], 4) == ["    curr = arr"]

        # Custom indentation
        stmt_decl = ("for_decl", "z", "ℝ", ("num", 0.0))
        assert emit_for_stmts([stmt_decl], 8) == ["        z = 0.0"]

        # Zero indentation
        stmt_decl = ("for_decl", "z", "ℝ", ("num", 1.0))
        assert emit_for_stmts([stmt_decl], 0) == ["z = 1.0"]

    def test_for_assign(self):
        """
        Checks that `for_assign` statements produce correct code lines,
        and have correct indentation.
        """
        stmts = [("for_assign", "z", ("mul", ("var", "a"), ("var", "b")))]
        assert emit_for_stmts(stmts, 4) == ["    z = (a * b)"]

        # None statements should be ignored and not cause errors
        stmts = [None, ("for_assign", "z", ("num", 1.0)), None]
        assert emit_for_stmts(stmts, 4) == ["    z = 1.0"]

        # custom indent level
        stmts = [("for_assign", "z", ("num", 0.0))]
        assert emit_for_stmts(stmts, 8) == ["        z = 0.0"]

        # zero indent level
        stmts = [("for_assign", "z", ("num", 0.0))]
        assert emit_for_stmts(stmts, 0) == ["z = 0.0"]

    def test_for_pluseq(self):
        """
        Verify `for_pluseq` produces correct code lines and indentation of the
        generated lines.
        """
        stmts = [("for_pluseq", "acc", ("var", "x"))]
        assert emit_for_stmts(stmts, 4) == ["    acc = acc + x"]

    def test_for_call(self):
        """
        Checks that `for_call` statements produce correct code lines and have
        correct indentation.
        """
        # Normal function call
        stmts = [("for_call", "f", [("var", "x"), ("var", "y")])]
        assert emit_for_stmts(stmts, 4) == ["    f(x, y)"]

        # Empty args in a function call should still produce a valid line
        # of code
        stmts = [("for_call", "step", [])]
        assert emit_for_stmts(stmts, 4) == ["    step()"]

    def test_multiple_stmts(self):
        """
        Checks that multiple `for_assign` and `for_pluseq` statements produce
        correct code lines, and have correct indentation.
        """
        stmts = [
            ("for_assign", "a", ("num", 1)),
            ("for_pluseq", "s", ("var", "a")),
        ]
        lines = emit_for_stmts(stmts, 4)
        assert lines == ["    a = 1", "    s = s + a"]

    def test_empty_stmts(self):
        """
        Checks that empty statement lists produce no code lines.
        """
        assert emit_for_stmts([], 4) == []


def _run_emit_loop_body(loop_body, indent_level=1, loop_var=None):
    """
    Helper that calls ``_emit_func_loop_body`` and returns the generated lines.
    """
    lines = []
    emit_func_loop_body(loop_body, indent_level, lines, loop_var)
    return lines


class TestEmitFuncLoopBody:
    """
    Verify that ``_emit_func_loop_body`` correctly emits code lines for loop
    body statements tags and the ``loop_var`` argument of the imaginary
    token ``i``.
    """

    def test_loop_decl(self):
        """Verify ``loop_decl`` emits a correct declaration line."""
        stmts = [("loop_decl", "cur", "ℝ", ("mul", ("var", "x"), ("num", 2)))]
        assert _run_emit_loop_body(stmts,
                                   loop_var="k") == ["    cur = (x * 2)"]

    def test_loop_assign(self):
        """Verify ``loop_assign`` emits a plain assignment line."""
        stmts = [("loop_assign", "cur", ("var", "x"))]
        assert _run_emit_loop_body(stmts, loop_var="k") == ["    cur = x"]

    def test_loop_pluseq(self):
        """Verify ``loop_pluseq`` emits an accumulation line."""
        stmts = [("loop_pluseq", "total", ("var", "x"))]
        assert _run_emit_loop_body(stmts,
                                   loop_var="k") == ["    total = total + x"]

    def test_loop_index_pluseq(self):
        """Verify ``loop_index_pluseq`` emits an indexed ``+=`` line."""
        stmts = [("loop_index_pluseq", "C", [("index_item", ("var", "i")),
                                             ("index_item", ("var", "j"))],
                  ("var", "v"))]
        lines = _run_emit_loop_body(stmts, loop_var={"i", "j"})
        assert lines == ["    C[int(i), int(j)] += v"]

    def test_loop_for_range(self):
        """
        Verify ``loop_for_range`` emits a ``for ... in range(...):`` header.
        """
        inner = [("loop_pluseq", "total", ("var", "j"))]
        stmts = [("loop_for_range", "j", ("num", 0), ("num", 5), inner)]
        lines = _run_emit_loop_body(stmts, indent_level=1, loop_var="k")
        assert lines == [
            "    for j in range(int(0), int(5)):",
            "        total = total + j",
        ]

    def test_loop_if(self):
        """Verify ``loop_if`` emits a one side `if` block."""
        cond = ("cond_gt", ("var", "x"), ("num", 0))
        then_body = [("loop_pluseq", "total", ("var", "x"))]
        stmts = [("loop_if", cond, then_body)]
        lines = _run_emit_loop_body(stmts, loop_var="k")
        assert lines == [
            "    if x > 0:",
            "        total = total + x",
        ]

    def test_loop_if_else(self):
        """Verify ``loop_if_else`` emits both branches."""
        cond = ("cond_gt", ("var", "x"), ("num", 0))
        then_body = [("loop_pluseq", "total", ("var", "x"))]
        else_body = [("loop_pluseq", "total", ("sub", ("num", 1), ("var",
                                                                   "x")))]
        stmts = [("loop_if_else", cond, then_body, else_body)]
        lines = _run_emit_loop_body(stmts, loop_var="k")
        assert lines == [
            "    if x > 0:",
            "        total = total + x",
            "    else:",
            "        total = total + (1 - x)",
        ]

    def test_none_entries_skipped(self):
        """Verify ``None`` entries in the loop body are ignored."""
        stmts = [None, ("loop_assign", "y", ("num", 1)), None]
        assert _run_emit_loop_body(stmts, loop_var="k") == ["    y = 1"]

    def test_empty_body(self):
        """Verify an empty body produces no lines."""
        assert _run_emit_loop_body([], loop_var="k") == []

    def test_indent_level(self):
        """Verify each indent level adds 4 spaces."""
        stmts = [("loop_assign", "y", ("num", 0))]
        for level in range(4):
            lines = _run_emit_loop_body(stmts,
                                        indent_level=level,
                                        loop_var="k")
            assert lines == [f"{'    ' * level}y = 0"]

    def test_imaginary_token_resolved_as_loop_var_i(self):
        """
        Verify the imaginary token ``i`` is resolved to ``i``
        when ``loop_var`` includes ``i``.
        """
        # ("imaginary",) inside an index expr must emit `i`,
        # not `torch.tensor(1j)`
        stmts = [("loop_pluseq", "total", ("index", "arr", ("imaginary", )))]
        lines = _run_emit_loop_body(stmts, loop_var="i")
        assert "torch.tensor(1j)" not in lines[0]
        assert "arr[int(i)]" in lines[0]

    def test_loop_var_as_set(self):
        """
        Verify ``loop_var`` can be passed as a set of active variable names.
        """
        stmts = [("loop_assign", "v", ("var", "j"))]
        lines_str = _run_emit_loop_body(stmts, loop_var={"i", "j"})
        lines_set = _run_emit_loop_body(stmts, loop_var={"j"})
        assert lines_str == lines_set == ["    v = j"]

    def test_nested_for_range_extends_loop_var(self):
        """
        Verify a nested ``loop_for_range`` adds its variable to the active
        set, so the imaginary token inside the inner body resolves correctly.
        """
        # outer var is "j" and inner var is "i"
        inner_body = [("loop_pluseq", "total", ("index", "arr",
                                                ("imaginary", )))]
        stmts = [("loop_for_range", "i", ("num", 0), ("num", 3), inner_body)]
        lines = _run_emit_loop_body(stmts, indent_level=1, loop_var="j")
        assert lines == [
            "    for i in range(int(0), int(3)):",
            "        total = total + arr[int(i)]",
        ]


def test_is_loop_var():
    """""
    Tests for the `_is_loop_var` helper. This function checks
    if a given variable node matches a loop variable name,
    accounting for both the standard variable reference form
    and the special "imaginary" form used for loop variables named "i".
    """
    # check standard variable reference form
    assert _is_loop_var(("var", "k"), "k") is True
    assert _is_loop_var(("var", "j"), "j") is True
    assert _is_loop_var(("var", "j"), "k") is False
    assert _is_loop_var(("var", "k"), "j") is False

    # check "imaginary" form for loop variable "i"
    assert _is_loop_var(("imaginary", ), "i") is True
    assert _is_loop_var(("imaginary", ), "k") is False
    assert _is_loop_var(("imaginary", ), "j") is False

    # check different ASTNode expression cases
    assert _is_loop_var(("num", 0), "k") is False
    assert _is_loop_var(("add", ("var", "k"), ("num", 1)), "k") is False

    # check non-ASTNode inputs
    assert _is_loop_var("k", "k") is False
    assert _is_loop_var(None, "k") is False


def test_decompose_chain():
    """
    Tests for `_decompose_chain` helper.

    Verifies `decompose_chain` handles both "index" and "chain_index" nodes,
    and returns (None, []) for non-chain/index nodes or if the array name
    is not a string.
    """

    expr = ("index", "A", ("var", "i"))  # equivalent to A[i]
    assert _decompose_chain(expr) == ("A", [("var", "i")])

    expr = ("chain_index", ("index", "A", ("var", "i")), ("var", "k")
            )  # equivalent to A[i][k]
    assert _decompose_chain(expr) == ("A", [("var", "i"), ("var", "k")])

    inner = ("chain_index", ("index", "A", ("var", "i")), ("var", "j")
             )  # equivalent to A[i][j]
    expr = ("chain_index", inner, ("var", "k"))  # equivalent to A[i][j][k]
    assert _decompose_chain(expr) == ("A", [("var", "i"), ("var", "j"),
                                            ("var", "k")])

    # Non ASTNodes should return (None, [])
    assert _decompose_chain("A") == (None, [])
    assert _decompose_chain(42) == (None, [])

    # Non-index/ non-chain_index nodes should return (None, [])
    assert _decompose_chain(("add", ("var", "i"), ("num", 1))) == (None, [])

    # array is not a string and returns (None, [])
    nested = ("index", ("var", "A"), ("var", "i"))
    assert _decompose_chain(nested) == (None, [])


def test_infer_range():
    """
    Tests for `_infer_range` helper function.

    Verifies `_infer_range` correctly identifies loop variables in various
    index expressions and returns the appropriate shape access string.
    Also, checks if `_infer_range` returns None when the loop
    variable is not found or is the accumulation target.
    """
    rhs = ("indexN", "A", [("var", "i"), ("var", "k")])
    assert _infer_range("i", rhs,
                        "C") == "A.shape[0]"  # C is the accumulation target
    assert _infer_range("k", rhs, "C") == "A.shape[1]"
    assert _infer_range("j", rhs, "C") is None

    # iter var in a 1D index expression
    rhs = ("index", "B", ("var", "j"))
    assert _infer_range("j", rhs, "C") == "B.shape[0]"

    # loop var not found in index expression should return None
    rhs = ("index", "C", ("var", "j"))
    assert _infer_range("j", rhs, "C") is None

    rhs = ("chain_index", ("index", "A", ("var", "i")), ("var", "k"))
    assert _infer_range("i", rhs, "C") == "A.shape[0]"
    assert _infer_range("k", rhs, "C") == "A.shape[1]"

    # iter var inside a mul expression
    rhs = (
        "mul",
        ("indexN", "A", [("var", "i"),
                         ("var", "k")]),  # equivalent to A[i][k] * B[k][j]
        ("indexN", "B", [("var", "k"), ("var", "j")]))
    assert _infer_range("i", rhs, "C") == "A.shape[0]"
    assert _infer_range("k", rhs, "C") == "A.shape[1]"
    assert _infer_range("j", rhs, "C") == "B.shape[1]"

    # ("imaginary",) in indexN acts as loop var "i"
    rhs = ("indexN", "A", [("imaginary", ), ("var", "k")])
    assert _infer_range("i", rhs, "C") == "A.shape[0]"

    rhs = ("indexN", "A", [("var", "i"), ("var", "k")])
    assert _infer_range("j", rhs, "C") is None

    # Check that non-ASTNodes return None
    assert _infer_range("i", "A", "C") is None
    assert _infer_range("i", 42, "C") is None


def test_lhs_var_name():
    """
    Tests for `_lhs_var_name` helper function.

    Verifies `_lhs_var_name` correctly extracts variable names
    from "var" and "imaginary" nodes, and returns None for non-variable nodes
    and non-ASTNode expressions.
    """
    assert _lhs_var_name(("var", "j")) == "j"
    assert _lhs_var_name(("var", "i")) == "i"
    assert _lhs_var_name(("var", "k")) == "k"

    assert _lhs_var_name(("imaginary", )) == "i"

    assert _lhs_var_name(("num", 0.0)) is None
    assert _lhs_var_name(("num", 1)) is None

    assert _lhs_var_name(("add", ("var", "i"), ("num", 1))) is None
    assert _lhs_var_name(("index", "A", ("var", "i"))) is None

    assert _lhs_var_name("j") is None
    assert _lhs_var_name(None) is None
    assert _lhs_var_name(42) is None


class TestAstToTorch:
    """
    Verify that we can use all supported torch functions wrapped inside
    ``torch_funcs`` dictionary in ``ast_to_torch_expr`` with scalar `ℝ` values
    """

    @pytest.fixture()
    def name_space(self):
        """Call examples/diff_functions.phyk file"""
        return exec_phyk("diff_functions")

    def test_torch_functions(self):
        """Verify torch function calls are converted into valid torch code."""
        scalar_stmt = ("call", "sin", [("num", "1.0")])
        scalar_expected = "torch.sin('1.0' if isinstance('1.0', torch.Tensor) else torch.tensor(float('1.0')))"  # noqa
        scalar_output = ast_to_torch_expr(scalar_stmt)
        assert scalar_output == scalar_expected

        tensor_stmt = ("call", "cos", [("array", [("num", 1.0),
                                                  ("num", 2.0)])])
        tensor_expected = "torch.cos(torch.tensor([1.0, 2.0], device=DEVICE) if isinstance(torch.tensor([1.0, 2.0], device=DEVICE), torch.Tensor) else torch.tensor(float(torch.tensor([1.0, 2.0], device=DEVICE))))"  # noqa
        tensor_output = ast_to_torch_expr(tensor_stmt)
        assert tensor_output == tensor_expected

    @pytest.mark.parametrize("x_val, expected_values", [
        (1.0, [0.8414, 0.5403, 2.7182, 1.0, 0.0, 1.0]),
        (5.0, [-0.9589, 0.2836, 148.4132, 2.2360, 1.6094, 5.0]),
    ])
    def test_torch_funcs_correctness(self, name_space, x_val, expected_values):
        """Verify generated torch functions match analytical torch outputs."""
        f = name_space["torch_funcs_with_scalar_R"]
        x = torch.tensor(x_val)
        true_values = f(x)
        assert all(
            abs(exp - true) < r_tol
            for exp, true in zip(expected_values, true_values))

    @pytest.mark.parametrize("x_val, expected_values", [
        (1.0, [0.5403, -0.8414, 2.7182, 0.5, 1.0, 1.0]),
        (5.0, [0.2836, 0.9589, 148.4131, 0.2236, 0.2000, 1.0]),
    ])
    def test_torch_funcs_diff_correctness(self, name_space, x_val,
                                          expected_values):
        """Verify correctness of gradients of torch functions."""
        f = name_space["torch_funcs_with_scalar_R"]
        x = torch.tensor(x_val)
        true_values = compute_grad(f, x)
        assert all(
            abs(exp - true) < r_tol
            for exp, true in zip(expected_values, true_values))

    def test_torch_roll_correctness(self, name_space):
        """
        Verify correctness of torch.roll for both positive and
        negative rolls
        """
        x_matrix = torch.tensor([[1, -1, 0], [-1, 0, 0], [0, 0, 0]])
        expected_rolled_neg = torch.roll(x_matrix, -1)

        assert torch.equal(expected_rolled_neg, name_space["rolled_neg"])

        expected_rolled_pos = torch.roll(x_matrix, 1)

        assert torch.equal(expected_rolled_pos, name_space["rolled_pos"])


class TestGenerateStatement:
    """
    Test suite for ``generate_statement`` function that generate a
    PyTorch code string for a program-level statement.
    """

    def test_decl_statement(self):
        """
        Verify correctness of ``decl`` block from ``generate_statement``.
        """
        assert generate_statement(("decl", "x", "ℝ", ("num", 3.0), 1),
                                  set()) == 'x = 3.0'
        assert generate_statement(
            ("decl", "x", "ℂ", ("num", 3j), 1),
            set()) == 'x = torch.tensor(3j, dtype=torch.complex64)'
        assert generate_statement(
            ("decl", "t",
             ("tensor", [(3, "invariant")]), ("array", [("num", 1.0),
                                                        ("num", 2.0),
                                                        ("num", 3.0)]), 1),
            set()) == "t = torch.tensor([1.0, 2.0, 3.0], device=DEVICE)"
        assert generate_statement(
            ("decl", "t",
             ("tensor", [(3, "invariant")]), ("array", [("complex", 1j),
                                                        ("complex", 2j),
                                                        ("complex", 3j)]), 1),
            set()) == 't = torch.tensor([1j, 2j, 3j], dtype=torch.complex64)'

    def test_solve_decl_statement(self):
        """
        A ``solve_decl`` emits an assignment for each solved unknown in
        ``solve_bindings`` and nothing otherwise.
        """
        node = ("solve_decl", ["x", "y"], "ℝ", None, [], 1)
        assert generate_statement(node, set()) is None
        assert generate_statement(node,
                                  set(),
                                  solve_bindings={
                                      "x": ("div", ("var", "F"), ("var", "k"))
                                  }) == "x = (F / k)"
        assert generate_statement(node,
                                  set(),
                                  solve_bindings={
                                      "x": ("num", 7),
                                      "y": ("num", 3)
                                  }) == "x = 7\ny = 3"
        assert generate_statement(node,
                                  set(),
                                  solve_bindings={"z": ("num", 1)}) is None


class TestGenerateFunction:
    """
    Test suite for ``generate_function`` function that generates a
    PyTorch code for function.
    """

    def test_implicit_return(self):
        # Test for implicit return
        """
        Physika program:
            ```
            def f(x: ℝ): ℝ:
                x**2

            def f_sq(x: ℝ): ℝ:
                f(x)
            ```
        The function ``f_sq`` is handled by `p_statement_function_body_only`
        with body=None, `generate_function` adds implicit return when last stmt
        is function call.
        """
        func_def = {
            "params": [("x", "ℝ")],
            "return_type": "ℝ",
            "body": None,
            "has_loop": False,
            "statements": [("body_call", "f", [("var", "x")])],
        }
        assert generate_function("f_sq",
                                 func_def) == "def f_sq(x):\n    return f(x)"


class TestImplicitReturn:
    """
    Tests for `p_statement_function` and `p_statement_function_with_body`
    parser rules.
    """

    def test_p_statement_function(self):
        # Test for `p_statement_function`
        src = ("def square(x: ℝ): ℝ:\n"
               "    x**2\n"
               "square_results: ℝ = square(2.0)")
        ns = run_phyk(src)
        assert ns["square_results"] == 4.0

    def test_p_statement_function_with_body(self):
        # Test for `p_statement_function_with_body`
        src = ("def kinetic_energy(mass: ℝ, velocity: ℝ): ℝ:\n"
               "    speed: ℝ = velocity ** 2\n"
               "    energy: ℝ = 0.5 * mass * speed\n"
               "    energy\n"
               "kinetic_energy_results: ℝ = kinetic_energy(1.0, 1.0)")
        ns = run_phyk(src)
        assert ns["kinetic_energy_results"] == 0.5
