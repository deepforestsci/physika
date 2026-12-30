import pytest

from physika.lexer import (IndentLexer, _raw_lexer, collapse_syntax_header,
                           is_call_header, is_rules_body, line_bindings,
                           make_token, match_syntax_use, parse_syntax_pattern,
                           rewrite_syntax_uses, scan_syntax_patterns,
                           starts_rule_set, syntax_name)

HALF = [("word", "half"), ("hole", "x")]
TWICE_ON = [("word", "twice"), ("hole", "f"), ("word", "on"), ("hole", "x")]
WHILE = [("word", "while"), ("hole", "c"), ("block", "body")]

# helper functions for testing new tokens and syntax patterns


def raw(src):
    """Raw tokens of ``src``, before notation is rewritten."""
    lx = _raw_lexer.clone()
    lx.input(src)
    return list(iter(lx.token, None))


def values(toks):
    """Token values, NEWLINE tokens left out."""
    return [t.value for t in toks if t.type != "NEWLINE"]


def indent_lexer(src):
    """A fresh ``IndentLexer`` reading ``src``."""
    lx = IndentLexer(_raw_lexer.clone())
    lx.input(src)
    return lx


def all_tokens(src):
    """(type, value) of every token ``IndentLexer.token`` returns."""
    lx = indent_lexer(src)
    return [(t.type, t.value) for t in iter(lx.token, None)]


def test_lexer_tokens():
    """
    Macro keywords, braces and the ellipsis lex to their own tokens.
    ``syntax-rules`` is one token.
    """
    assert [t.type for t in raw("def-syntax syntax-rule syntax-rules")
            ] == ["DEF_SYNTAX", "DEF_SYNTAX", "SYNTAX_RULES"]
    assert [t.type for t in raw("{body}...")
            ] == ["LBRACE", "ID", "RBRACE", "ELLIPSIS"]


def test_make_token():
    """
    The new token takes its type and value from the arguments and its
    position from ``like``.
    """
    like = raw("y = half 8.0")[2]
    tok = make_token("LPAREN", "(", like)
    assert (tok.type, tok.value) == ("LPAREN", "(")
    assert (tok.lineno, tok.lexpos) == (like.lineno, like.lexpos)


def test_syntax_name():
    """
    The call name joins the fixed words with spaces, holes and blocks
    left out.
    """
    assert syntax_name(HALF) == "half"
    assert syntax_name(TWICE_ON) == "twice on"
    assert syntax_name(WHILE) == "while"


def test_parse_syntax_pattern():
    """
    Holes, fixed words and a last ``{name}...`` block are read in order.
    """
    assert parse_syntax_pattern(raw("lerp {a} to {b}")) == [("word", "lerp"),
                                                            ("hole", "a"),
                                                            ("word", "to"),
                                                            ("hole", "b")]
    assert parse_syntax_pattern(raw("while {c} {body}...")) == WHILE
    assert parse_syntax_pattern(raw("tau")) == [("word", "tau")]


@pytest.mark.parametrize("header", [
    "{a} + {b}",
    "lerp {a} {b}",
    "2.0 {x}",
    "",
])
def test_parse_syntax_pattern_rejects(header):
    """
    A pattern must start with a name. Reject invalid syntax.
    """
    with pytest.raises(SyntaxError, match="must start with a name"):
        parse_syntax_pattern(raw(header))


def test_is_call_header():
    """
    Only ``name(...)`` headers are call shaped.
    """
    assert is_call_header(raw("twice({f}, {x})"))
    assert is_call_header(raw("zeros()"))
    assert not is_call_header(raw("half {x}"))
    assert not is_call_header(raw("zeros"))
    assert not is_call_header([])


def test_starts_rule_set():
    """
    A line starting with ``syntax-rules`` opens a rule set.
    """
    assert starts_rule_set(raw("syntax-rules:\n"))
    assert not starts_rule_set(raw("() → 0.0\n"))
    assert not starts_rule_set(raw("\n"))
    assert not starts_rule_set([])


def test_is_rules_body():
    """
    A rule is a parenthesized group followed by ``→``. A parenthesized
    expression is not one, even when it contains an arrow later on.
    """
    assert is_rules_body(raw("() → 0.0\n"))
    assert is_rules_body(raw("({n}, {m}...) → zeros({m}...)\n"))
    assert is_rules_body(raw("(f([1, 2])) → 0.0\n"))
    assert not is_rules_body(raw("(2.0 * π)\n"))
    assert not is_rules_body(raw("(a) + (b → c)\n"))
    assert not is_rules_body(raw("x → 0.0\n"))
    assert not is_rules_body(raw("(a\n"))
    assert not is_rules_body([])


def test_scan_syntax_patterns():
    """
    Notation patterns are keyed by their first word. Call shaped macros
    and rule sets are left out, their uses are already calls.
    """
    src = ("def-syntax half {x}:\n    {x} / 2.0\n"
           "def-syntax twice {f} on {x}:\n    {f}({f}({x}))\n"
           "def-syntax twice {f}:\n    {f}({f}(1.0))\n"
           "def-syntax sq({x}):\n    {x} * {x}\n"
           "def-syntax zeros:\n    syntax-rules:\n        () → 0.0\n"
           "def-syntax tau:\n    6.28\n")
    patterns = scan_syntax_patterns(_raw_lexer.clone(), src)
    assert patterns == {
        "half": [HALF],
        "twice": [TWICE_ON, [("word", "twice"), ("hole", "f")]],
        "tau": [[("word", "tau")]],
    }


def test_collapse_syntax_header():
    """
    A notation header becomes one SYNTAX_PATTERN token holding its
    pattern. Call shaped headers and other lines are left as they are.
    """
    out = collapse_syntax_header(raw("def-syntax while {c} {body}...:\n"))
    assert [t.type for t in out
            ] == ["DEF_SYNTAX", "SYNTAX_PATTERN", "COLON", "NEWLINE"]
    assert out[1].value == WHILE

    call = raw("def-syntax sq({x}):\n")
    assert collapse_syntax_header(call) == call
    line = raw("y = half 8.0\n")
    assert collapse_syntax_header(line) == line
    assert collapse_syntax_header([]) == []


def test_match_syntax_use_block():
    """
    A block pattern matches a line ending in a colon, its head is a
    MACRO_BLOCK token and the colon stays for the parser.
    """
    line = raw("while x < 3.0:\n")
    start, end, call = match_syntax_use(WHILE, line, 0)
    assert [(t.type, t.value) for t in call] == [("MACRO_BLOCK", "while"),
                                                 ("LPAREN", "("), ("ID", "x"),
                                                 ("LT", "<"), ("NUMBER", 3.0),
                                                 ("RPAREN", ")")]
    assert line[end].type == "COLON"
    assert match_syntax_use(WHILE, raw("while x < 3.0\n"), 0) is None


def test_rewrite_syntax_uses():
    """
    Uses are rewritten anywhere on the line, and notation nests.
    """
    line = raw("y = half half 8.0\n")
    out = rewrite_syntax_uses(line, {"half": [HALF]})
    assert values(out) == ["y", "=", "half", "(", "half", "(", 8.0, ")", ")"]


def test_rewrite_syntax_uses_tries_patterns_in_order():
    """
    The first pattern that matches is used.
    """
    patterns = {"twice": [TWICE_ON, [("word", "twice"), ("hole", "f")]]}
    assert values(rewrite_syntax_uses(raw("twice g\n"),
                                      patterns)) == ["twice", "(", "g", ")"]
    assert values(rewrite_syntax_uses(raw("twice g on 1.0\n"), patterns)) == [
        "twice on", "(", "g", ",", 1.0, ")"
    ]


def test_rewrite_syntax_uses_leaves_other_lines():
    """
    Lines without a use, strings and unknown words are not rewritten.
    """
    line = raw("y = 'half' + halfway\n")
    assert rewrite_syntax_uses(line, {"half": [HALF]}) == line
    assert rewrite_syntax_uses(line, {}) == line


def test_line_bindings():
    """
    Parameters and block for loops bind in the block after the line, a
    declaration from the line on, and a for expression's index only on
    the line.
    """
    patterns = {"half": [HALF]}
    assert line_bindings(raw("def f(half: ℝ): ℝ:\n"),
                         patterns) == (set(), {"half"}, set())
    assert line_bindings(raw("for half : ℕ(3):\n"),
                         patterns) == (set(), {"half"}, set())
    assert line_bindings(raw("y = sum(for half → 1.0)\n"),
                         patterns) == (set(), set(), {"half"})
    assert line_bindings(raw("half : ℝ = 2.0\n"),
                         patterns) == ({"half"}, set(), set())
    assert line_bindings(raw("half = 2.0\n"),
                         patterns) == ({"half"}, set(), set())


def test_line_bindings_ignores_uses():
    """
    A use, a line without notation names and an empty line bind nothing.
    A notation whose second word is ``=`` is a use, not an assignment.
    """
    patterns = {"half": [HALF]}
    assert line_bindings(raw("y = half 8.0\n"),
                         patterns) == (set(), set(), set())
    assert line_bindings(raw("def f(x: ℝ): ℝ:\n"),
                         patterns) == (set(), set(), set())
    assert line_bindings(raw("\n"), patterns) == (set(), set(), set())
    let = {"let": [[("word", "let"), ("word", "="), ("hole", "x")]]}
    assert line_bindings(raw("let = 2.0\n"), let) == (set(), set(), set())


def test_indent_lexer_input_resets_state():
    """
    ``input`` scans the new program's notation and discards the old one.
    """
    lx = indent_lexer("def-syntax half {x}:\n    {x} / 2.0\n")
    lx.raw_token()
    assert lx.syntax_patterns == {"half": [HALF]}
    assert lx.raw_queue
    lx.input("y = 1.0")
    assert lx.syntax_patterns == {}
    assert lx.raw_queue == [] and lx.peeked_lines == []
    assert lx.shadows == [] and lx.line_indent == 0
    assert lx.indent_stack == [0]


def test_rest_of_line():
    """
    A NEWLINE inside brackets doesn't end the line, and the end of the input
    gives an empty line.
    """
    lx = indent_lexer("y = f(1,\n  2)\nz = [3,\n4]\n")
    assert values(lx.rest_of_line()) == ["y", "=", "f", "(", 1, ",", 2, ")"]
    assert values(lx.rest_of_line()) == ["z", "=", "[", 3, ",", 4, "]"]
    assert lx.rest_of_line() == []


def test_rest_of_line_peeked_first():
    """
    Lines read ahead are returned before new ones.
    """
    lx = indent_lexer("a = 1\nb = 2\n")
    first = lx.rest_of_line()
    lx.peeked_lines.append(first)
    assert lx.rest_of_line() is first
    assert values(lx.rest_of_line()) == ["b", "=", 2]


def test_raw_token_rewrites_notation():
    """
    The header becomes a SYNTAX_PATTERN token and uses become calls.
    """
    lx = indent_lexer("def-syntax half {x}:\n    {x} / 2.0\ny = half 8.0\n")
    toks = list(iter(lx.raw_token, None))
    assert [t.type
            for t in toks[:3]] == ["DEF_SYNTAX", "SYNTAX_PATTERN", "COLON"]
    assert values(toks)[-6:] == ["y", "=", "half", "(", 8.0, ")"]


def test_raw_token_rule_set_header():
    """
    ``def-syntax name:`` followed by ``syntax-rules:`` stays as it is for
    the rule set grammar, and the line read ahead is not lost.
    """
    lx = indent_lexer("def-syntax zeros:\n    syntax-rules:\n"
                      "        () → 0.0\n")
    types = [t.type for t in iter(lx.raw_token, None)]
    assert types[:4] == ["DEF_SYNTAX", "ID", "COLON", "NEWLINE"]
    assert types[4:6] == ["SYNTAX_RULES", "COLON"]


def test_raw_token_hole_less_notation():
    """
    ``def-syntax name:`` with a template under it is a notation without
    holes: its header is collapsed and its uses become calls.
    """
    lx = indent_lexer("def-syntax tau:\n    6.28\ny = tau\n")
    toks = list(iter(lx.raw_token, None))
    assert [t.type
            for t in toks[:3]] == ["DEF_SYNTAX", "SYNTAX_PATTERN", "COLON"]
    assert values(toks)[-5:] == ["y", "=", "tau", "(", ")"]


def test_raw_token_at_end():
    """
    The end of the input gives None. ``input`` ends the program with a
    newline, so an empty program is one NEWLINE.
    """
    lx = indent_lexer("")
    assert lx.raw_token().type == "NEWLINE"
    assert lx.raw_token() is None
    assert lx.raw_token() is None


def test_visible_parameter_shadow_ends_with_block():
    """
    A parameter named like a notation hides it inside the function only.
    """
    lx = indent_lexer("def-syntax half {x}:\n    {x} / 2.0\n"
                      "def f(half: ℝ): ℝ:\n    return half\n"
                      "y = half 8.0\n")
    seen = [sorted(lx.visible(lx.rest_of_line())) for _ in range(5)]
    assert seen == [["half"], ["half"], [], [], ["half"]]


def test_visible_declaration_shadow():
    """
    A declaration hides a notation from its line on, at its indentation
    and deeper.
    """
    lx = indent_lexer("def-syntax half {x}:\n    {x} / 2.0\n"
                      "half : ℝ = 2.0\nfor i : ℕ(2):\n    y = half\n")
    seen = [sorted(lx.visible(lx.rest_of_line())) for _ in range(5)]
    assert seen == [["half"], ["half"], [], [], []]


def test_visible_without_patterns():
    """
    A program without notation always sees an empty pattern table.
    """
    lx = indent_lexer("half : ℝ = 2.0\n")
    assert lx.visible(lx.rest_of_line()) == {}


def test_token_indents_macro_template():
    """
    The template under a def-syntax header is an indented block.
    """
    toks = all_tokens("def-syntax half {x}:\n    {x} / 2.0\ny = half 8.0\n")
    types = [t for t, _ in toks]
    assert types[:5] == [
        "DEF_SYNTAX", "SYNTAX_PATTERN", "COLON", "NEWLINE", "INDENT"
    ]
    assert "DEDENT" in types
    assert types.index("DEDENT") < types.index("EQUALS")


def test_token_block_notation():
    """
    A use of a block notation is a MACRO_BLOCK call followed by its
    indented block.
    """
    src = ("def-syntax while {c} {body}...:\n    {body}...\n"
           "while n < 3.0:\n    n = n + 1.0\n")
    toks = all_tokens(src)
    i = toks.index(("MACRO_BLOCK", "while"))
    assert [t for t, _ in toks[i:i + 8]] == [
        "MACRO_BLOCK", "LPAREN", "ID", "LT", "NUMBER", "RPAREN", "COLON",
        "NEWLINE"
    ]
    assert toks[i + 8][0] == "INDENT"
