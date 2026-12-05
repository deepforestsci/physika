import pytest

from physika.utils.macro_utils import (
    all_names, assigned_holes, count_holes, declared_names, escape_meaning,
    escape_word, fill_holes, for_blocks, free_names, fresh_name, has_word,
    local_names, looped_holes, macro_rules, macro_stmt_use, make_assign,
    make_decl, named_holes, nested_decl, rename, rename_binders, select_rule,
    stmt_prefix, stmt_tag, subnodes, template_blocks, template_locals)


def test_subnodes():
    """
    Every tuple node is yielded, walking lists and dicts, skipping the
    ``skip`` tags and everything inside them.
    """
    node = {"body": [("add", ("var", "x"), ("hole", "y"))]}
    assert [n[0] for n in subnodes(node)] == ["add", "var", "hole"]
    assert [n[0] for n in subnodes(node, skip=("hole", ))] == ["add", "var"]
    assert list(subnodes(("string", "a"), skip=("string", ))) == []


def test_all_names():
    """
    Every string in the node is collected, tags included.
    """
    node = {"f": ("call", "f", [("var", "x")])}
    assert all_names(node, set()) == {"call", "f", "var", "x"}


def test_fresh_name():
    """
    Tests a taken var name produces a new name (_+1)
    """
    taken = {"x", "x_1"}
    assert fresh_name("x", taken) == "x_2"
    assert fresh_name("x", taken) == "x_3"
    assert {"x_2", "x_3"} <= taken


def test_rename_skips_holes_strings_and_attributes():
    """
    Opaque nodes (holes, strings) and attribute names are not renamed.
    """
    node = ("add", ("var", "a"), ("hole", "a"), ("string", "a"),
            ("method_call", "a", "a", [("var", "a")]), ("field_access", "a",
                                                        "a"))
    assert rename(node, "a",
                  "b") == ("add", ("var", "b"), ("hole", "a"), ("string", "a"),
                           ("method_call", "b", "a",
                            [("var", "b")]), ("field_access", "b", "a"))


def test_rename_params_and_declarations():
    """
    Params and declarations are renamed.
    """
    func = {"params": [("a", "ℝ")], "body": ("var", "a"), "statements": []}
    assert rename(func, "a", "a_1") == {
        "params": [("a_1", "ℝ")],
        "body": ("var", "a_1"),
        "statements": []
    }


def test_rename_binders_only_renames_their_scope():
    """
    A for expression binder is renamed only in its body.
    """
    template = ("add", ("var", "i"), ("for_expr", "i", ("var", "i"), ("hole",
                                                                      "body")))
    renamed = rename_binders(template, {"i"})
    # the size expression is outside the loop, so it keeps the free i
    assert renamed == ("add", ("var", "i"), ("for_expr", "i_1", ("var", "i"),
                                             ("hole", "body")))


def test_rename_binders_statement_template_locals():
    """
    Names a statement template assigns are fresh at each use, assigned
    holes are left alone.
    """
    template = [("macro_assign", "t", ("hole", "x")),
                ("macro_assign", ("hole", "x"), ("var", "t"))]
    assert rename_binders(template, {"t"}) == [
        ("macro_assign", "t_1", ("hole", "x")),
        ("macro_assign", ("hole", "x"), ("var", "t_1")),
    ]


def test_fill_holes_and_binder_holes():
    """
    Holes are filled, a hole in binder position must be given a name.
    """
    assert fill_holes(("neg", ("hole", "x")), {"x": ("num", 2.0)}) == \
        ("neg", ("num", 2.0))
    template = ("for_expr", ("hole", "k"), ("num", 3), ("var", "k"))
    assert fill_holes(template, {"k": ("var", "j")}) == \
        ("for_expr", "j", ("num", 3), ("var", "k"))
    with pytest.raises(SyntaxError, match="must be given a name"):
        fill_holes(template, {"k": ("num", 1.0)})
    with pytest.raises(SyntaxError, match="Unknown macro hole"):
        fill_holes(("hole", "y"), {})


def test_fill_holes_splices():
    """
    ``{m}...`` splices the remaining arguments into a call and a block
    hole splices the statements of the use.
    """
    rest = {"m": ("rest_args", [("num", 2), ("num", 3)])}
    assert fill_holes(("call", "f", [("num", 1), ("arg_splice", "m")]),
                      rest) == ("call", "f", [("num", 1), ("num", 2),
                                              ("num", 3)])
    body = [("for_assign", "x", ("num", 1.0))]
    assert fill_holes([("macro_splice", "b")], {"b": body}) == body


def test_fill_holes_splice_errors():
    """
    A rest hole is only used spliced, and splices need the right
    bindings.
    """
    with pytest.raises(SyntaxError, match="takes the rest"):
        fill_holes(("hole", "m"), {"m": ("rest_args", [])})
    with pytest.raises(SyntaxError, match="needs remaining arguments"):
        fill_holes([("arg_splice", "n")], {"n": ("num", 1)})
    with pytest.raises(SyntaxError, match="needs the block"):
        fill_holes([("macro_splice", "b")], {"b": ("num", 1)})


def test_fill_holes_assigned_hole():
    """
    A hole assigned to in a statement template must be given a variable.
    """
    template = [("macro_assign", ("hole", "x"), ("num", 1.0))]
    assert fill_holes(template, {"x": ("var", "a")}) == \
        [("macro_assign", "a", ("num", 1.0))]
    with pytest.raises(SyntaxError, match="assigned to"):
        fill_holes(template, {"x": ("num", 1.0)})


def test_macro_rules_and_select_rule():
    """
    A rule is picked by argument count, a rest rule takes at least its
    holes.
    """
    one = {"params": ["x"], "template": ("hole", "x")}
    assert macro_rules(one) == [one]
    zeros = {
        "clauses": [{
            "params": [],
            "rest": None,
            "template": ("num", 0.0)
        }, {
            "params": ["n"],
            "rest": "m",
            "template": ("hole", "n")
        }]
    }
    assert select_rule("zeros", zeros, 0)["template"] == ("num", 0.0)
    assert select_rule("zeros", zeros, 3)["rest"] == "m"
    with pytest.raises(SyntaxError, match=r"takes 1 argument\(s\), got 2"):
        select_rule("f", one, 2)
    pair = {"clauses": [{"params": []}, {"params": ["a", "b"]}]}
    with pytest.raises(SyntaxError, match="takes 0 or 2"):
        select_rule("pair", pair, 1)


def test_count_and_named_holes():
    """
    Holes are counted and the ones used as a function or array named.
    """
    template = ("mul", ("index", ("hole", "A"), ("hole", "i")),
                ("call", ("hole", "f"), [("hole", "i")]))
    assert count_holes(template, {}) == {"A": 1, "i": 2, "f": 1}
    assert named_holes(template, set()) == {"A", "f"}


def test_statement_template_helpers():
    """
    Locals, assigned holes and looped holes of a statement template,
    including the ones in nested for and if blocks.
    """
    template = [("macro_assign", "t", ("hole", "x")),
                ("macro_assign", ("hole", "x"), ("hole", "y")),
                ("macro_for", "k", ("num", 3), [("macro_if", ("hole", "c"), [
                    ("macro_assign", ("hole", "y"), ("var", "t"))
                ], [("macro_decl", "u", "ℝ", ("num", 0.0))])])]
    assert template_locals(template) == ["t", "k", "u"]
    assert template_locals(("var", "t")) == []
    assert assigned_holes(template) == {"x", "y"}
    assert assigned_holes(("hole", "x")) == set()
    assert looped_holes(template) == {"c", "y"}
    assert looped_holes(("hole", "x")) == set()


def test_template_blocks():
    """
    Nested statement lists of template statements.
    """
    body = [("macro_splice", "b")]
    assert template_blocks(("macro_for", "k", ("num", 3), body)) == [body]
    assert template_blocks(("macro_if", ("hole", "c"), body, [])) == \
        [body, []]
    assert template_blocks(("macro_param", "p", body)) == [body]
    assert template_blocks(("macro_assign", "t", ("num", 1.0))) == []


def test_free_names():
    """
    Free variables, called functions, indexed arrays and objects, but not
    for expression binders or holes.
    """
    template = ("add", ("call", "sq", [
        ("var", "g")
    ]), ("index", "W", ("num", 0)), ("method_call", "model", "loss", []),
                ("for_expr", "i", ("num", 3), ("var", "i")), ("hole", "x"))
    assert free_names(template) == {"sq", "g", "W", "model"}
    assert free_names([("var", "a"), ("var", "b")], frozenset({"b"})) == {"a"}


def test_declared_names():
    """
    Names declared by a statement or binder node.
    """
    assert declared_names(("decl", "x", "ℝ", ("num", 1.0), 1)) == ["x"]
    assert declared_names(
        ("dual_sample", "x", "ℝ", "y", "ℝ", ("var", "d"))) == ["x", "y"]
    assert declared_names(
        ("stmt_tuple_unpack", [("a", "ℝ"), ("b", "ℝ")], None)) == ["a", "b"]
    assert declared_names(("for_expr", "i", ("num", 3), ("var", "i"))) == \
        ["i"]
    assert declared_names(("expr", ("var", "x"), 1)) == []
    assert declared_names("x") == []


def test_nested_decl():
    """
    The first typed declaration nested in a block of a top level statement.
    """
    loop = ("for_loop_range", "k", ("num", 0), ("num", 2),
            [("for_decl", "g", "ℝ", ("num", 5.0))], 1)
    assert nested_decl(loop, "g") == ("for_decl", "g", "ℝ", ("num", 5.0))
    assert nested_decl(loop, "h") is None
    assert nested_decl(("decl", "g", "ℝ", ("num", 1.0), 1), "g") is None
    assert nested_decl("g", "g") is None


def test_local_names():
    """
    Params, loop variable and declarations of a function.
    """
    func = {
        "params": [("x", "ℝ")],
        "loop_var": "i",
        "init_stmts": [("init_assign", "acc", ("num", 0.0))],
        "loop_body": [("loop_decl", "t", "ℝ", ("var", "x"))],
        "body": ("var", "acc"),
    }
    assert local_names(func) == {"x", "i", "acc", "t"}


def test_stmt_tag():
    """
    Tags of statements only, not of expressions or binders.
    """
    assert stmt_tag(("body_assign", "y", ("num", 1.0))) == "body_assign"
    assert stmt_tag(("expr", ("var", "x"), 1)) == "expr"
    assert stmt_tag(("for_expr", "i", ("num", 3), ("var", "i"))) is None
    assert stmt_tag(("add", ("var", "x"), ("var", "y"))) is None
    assert stmt_tag("x") is None


def test_make_assign_and_decl():
    """
    The kind of assignment or declaration follows the statement it goes
    before.
    """
    one = ("num", 1.0)
    assert make_assign("t", one, ("body_call", "f", [])) == \
        ("body_assign", "t", one)
    assert make_assign("t", one, ("loop_call", "f", [])) == \
        ("loop_assign", "t", one)
    assert make_assign("t", one, ("for_call", "f", [])) == \
        ("for_assign", "t", one)
    assert make_assign("t", one, ("expr", ("var", "t"), 7)) == \
        ("assign", "t", one, 7)
    assert make_decl("t", "ℝ", one, ("loop_call", "f", [])) == \
        ("loop_decl", "t", "ℝ", one)
    assert make_decl("t", "ℝ", one, ("expr", ("var", "t"), 7)) == \
        ("decl", "t", "ℝ", one, 7)
    assert make_decl("t", ("unit_typed", "ℝ", "m"), one,
                     ("expr", ("var", "t"), 7)) == \
        ("unit_decl", "t", "ℝ", "m", one, 7)


def test_macro_stmt_use():
    """
    A statement macro used on its own line, as a call statement or a top
    level expression.
    """
    macros = {
        "swap": {
            "params": ["x", "y"],
            "template": []
        },
        "sq": {
            "params": ["x"],
            "template": ("hole", "x")
        }
    }
    args = [("var", "a")]
    assert macro_stmt_use(("for_call", "swap", args), macros) == \
        ("swap", args)
    assert macro_stmt_use(("expr", ("call", "swap", args), 1), macros) == \
        ("swap", args)
    assert macro_stmt_use(("for_call", "print", []), macros) is None
    # an expression macro is not a statement macro
    assert macro_stmt_use(("body_call", "sq", args), macros) is None
    assert macro_stmt_use(("expr", ("var", "a"), 1), macros) is None


def test_stmt_prefix():
    """
    Prefix of a statement, empty at the top level.
    """
    assert stmt_prefix(("body_macro_block", "while", [])) == "body_"
    assert stmt_prefix(("loop_assign", "x", ("num", 1.0))) == "loop_"
    assert stmt_prefix(("for_if", None, [])) == "for_"
    assert stmt_prefix(("expr", ("var", "x"), 1)) == ""


def test_has_word_and_for_blocks():
    """
    A word alone on a line, found in nested if and loop blocks.
    """
    brk = ("for_word", "break")
    cond = ("cond_gt", ("var", "x"), ("num", 1))
    assert for_blocks(("for_if", cond, [brk])) == [[brk]]
    assert for_blocks(("for_if_else", cond, [], [brk])) == [[], [brk]]
    assert for_blocks(
        ("for_loop_range", "k", ("num", 0), ("num", 2), [brk], 1)) == [[brk]]
    assert for_blocks(("for_assign", "x", ("num", 1))) == []
    assert has_word([("for_if_else", cond, [], [brk])], "break")
    assert not has_word([("for_if", cond, [brk])], "continue")


def test_escape_word_guards_the_rest():
    """
    The word becomes ``flag = value``, the statements after it never run
    and the rest of the body is guarded by the flag.
    """
    body = [("for_assign", "x", ("num", 1.0)),
            ("for_if", ("cond_gt", ("var", "x"), ("num", 0.0)),
             [("for_word", "break"), ("for_assign", "dead", ("num", 0.0))]),
            ("for_assign", "y", ("num", 2.0))]
    assert has_word(body, "break")
    guard = ("cond_neq", ("var", "on"), ("num", 0.0))
    assert escape_word(body, "break", "on", ("num", 0.0)) == [
        ("for_assign", "x", ("num", 1.0)),
        ("for_if", ("cond_gt", ("var", "x"), ("num", 0.0)),
         [("for_assign", "on", ("num", 0.0))]),
        ("for_if", guard, [("for_assign", "y", ("num", 2.0))]),
    ]


def test_escape_word_in_nested_loop_and_prefix():
    """
    In a nested loop the loop body is guarded too, and the escape uses the
    statement's prefix.
    """
    off = ("num", 0.0)
    guard = ("cond_neq", ("var", "on"), off)
    loop = ("loop_for_range", "k", ("num", 0), ("num", 2), [("for_word",
                                                             "break")], 1)
    assert escape_word([loop], "break", "on", off, "loop_") == [
        ("loop_for_range", "k", ("num", 0), ("num", 2),
         [("loop_if", guard, [("loop_assign", "on", off)])], 1)
    ]
    # no word, nothing changes
    plain = [("for_assign", "x", ("num", 1.0))]
    assert escape_word(plain, "break", "on", off) == plain


def test_escape_meaning():
    """
    The meaning of a word is one ``flag = value`` assignment.
    """
    assert escape_meaning("break", [("macro_assign", "on", ("num", 0.0))]) \
        == ("on", ("num", 0.0))
    with pytest.raises(SyntaxError, match="one assignment"):
        escape_meaning("break", [])
    with pytest.raises(SyntaxError, match="one assignment"):
        escape_meaning("break",
                       [("macro_assign", ("hole", "x"), ("num", 0.0))])
