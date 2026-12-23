"""
Blank lines and comment-only lines must not affect parsing.

As in Python, a line that is blank or holds only a comment is not a logical
line: it neither ends a statement nor changes indentation.
"""
import pytest

from tests.conftest import run_phyk
from tests.test_codegen import parse_source_to_ast

CLASS_MEMBERS = "class C:\n    a : ℝ\n{}    b : ℝ\n"
FUNC_BODY = "def f() : ℝ:\n    y : ℝ = 1.0\n{}    return y\n"
METHOD_BODY = ("class C:\n    a : ℝ\n    def g() : ℝ:\n        y : ℝ = a\n"
               "{}        return y\n")

FILLERS = {
    "blank": "\n",
    "whitespace_only": "   \t\n",
    "comment": "    # a comment\n",
    "comment_odd_indent": "  # a comment\n",
    "comment_deeper_indent": "            # a comment\n",
    "several": "\n    # a comment\n\n        # another\n",
}


@pytest.mark.parametrize("filler", FILLERS.values(), ids=FILLERS.keys())
@pytest.mark.parametrize("template", [CLASS_MEMBERS, FUNC_BODY, METHOD_BODY],
                         ids=["class_members", "function_body", "method_body"])
def test_filler_line_ignored(template, filler):
    """Same AST with and without the blank/comment line."""
    assert (parse_source_to_ast(
        template.format(filler)) == parse_source_to_ast(template.format("")))


def test_comment_before_first_class_field():
    src = "class C:\n    # a comment\n    a : ℝ\n"
    assert parse_source_to_ast(src) == parse_source_to_ast(
        "class C:\n    a : ℝ\n")


def test_comment_directly_after_def_line():
    ns = run_phyk("def f() : ℝ:\n    # a comment\n    return 1.0\n"
                  "x : ℝ = f()\n")
    assert float(ns["x"]) == 1.0


def test_blank_line_then_dedent_to_top_level():
    ns = run_phyk("def f() : ℝ:\n    return 2.0\n\nx : ℝ = f()\n")
    assert float(ns["x"]) == 2.0


def test_trailing_comment_without_final_newline():
    ns = run_phyk("x : ℝ = 1.0\n# end")
    assert float(ns["x"]) == 1.0


def test_trailing_blank_lines():
    ns = run_phyk("x : ℝ = 1.0\n\n\n")
    assert float(ns["x"]) == 1.0


def test_line_numbers_survive_skipped_lines():
    """Skipped lines still count towards line numbers."""
    with pytest.raises(SyntaxError, match=r"line 4"):
        parse_source_to_ast("x : ℝ = 1.0\n\n# comment\ny : ℝ = = 2.0\n")


class TestSyntaxErrorMessages:

    def test_names_layout_token_type(self):
        with pytest.raises(SyntaxError,
                           match=r"^Syntax error at INDENT \(line 2\)$"):
            parse_source_to_ast("x : ℝ = 1.0\n    y : ℝ = 2.0\n")

    def test_names_ordinary_token_value(self):
        with pytest.raises(SyntaxError,
                           match=r"^Syntax error at '=' \(line 1\)$"):
            parse_source_to_ast("x : ℝ = = 1\n")
