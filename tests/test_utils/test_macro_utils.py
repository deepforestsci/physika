from contextlib import redirect_stdout
from io import StringIO

import pytest

import physika.runtime
from physika.lexer import (lexer, parse_syntax_pattern, rewrite_syntax_uses,
                           line_bindings)
from physika.parser import parser, symbol_table
from physika.codegen import from_ast_to_torch 
from physika.core.elab.elab import Elab
from physika.core.inductive import mk_builtin_env
from physika.units import dim_analysis
from physika.utils.ast_utils import build_unified_ast
from physika.utils.macro_utils import (
    assigned_holes, count_holes, declared_names, escape_meaning, escape_word,
    fill_holes, free_names, fresh_name, has_word, local_names, macro_stmt_use,
    make_decl, named_holes, rename, rename_binders, select_rule,
    template_locals)


def raw_tokens(src: str) -> list:
    """Raw PLY tokens of ``src``, before indentation and macro rewriting."""
    raw = lexer.lexer.clone()  # rebuilt with the ELF tokens, like ᵀ
    raw.input(src)
    return list(iter(raw.token, None))


def unified_ast(src: str) -> dict:
    """Parse ``src`` and build its unified AST, macros expanded."""
    symbol_table.clear()
    lexer.lexer.lineno = 1
    return build_unified_ast(parser.parse(src, lexer=lexer), symbol_table)


def run_phyk(src: str) -> tuple[list[str], list[str]]:
    """Run ``src`` like ``physika file.phyk``.

    Returns the printed values (the text before `` ∈ ``) and the CIC
    elaboration errors.
    """
    unified = unified_ast(src)
    elab = Elab(mk_builtin_env())
    res = elab.elaborate(unified)
    sigs: dict = {}
    dim_analysis(unified, elab.state.env, sigs)
    code = from_ast_to_torch(
        unified,
        print_code=False,
        resolved_bodies=res.get("resolved_bodies"),
        resolved_methods=res.get("resolved_methods"),
        resolved_program=res.get("resolved_program"),
        resolved_program_fvar_names=res.get("resolved_program_fvar_names"),
        cic_env=elab.state.env,
        func_sigs=sigs)
    out = StringIO()
    with redirect_stdout(out):
        exec(code, dict(vars(physika.runtime)))
    values = [
        line.split(" ∈ ")[0] for line in out.getvalue().splitlines()
        if " ∈ " in line
    ]
    return values, list(res.get("errors", []))


def run_values(src: str) -> list[float]:
    """Printed scalar values of ``src``, checking CIC elaborated all of it."""
    values, errors = run_phyk(src)
    assert errors == []
    return [float(v.split()[0]) for v in values]


SQ = '''
def sq(y: ℝ): ℝ:
    return y * y
'''

TWICE = '''
def-syntax twice({f}, {x}):
    {f}({f}({x}))
'''

SQUARE_OF = '''
def-syntax square of {y}:
    sq({y})
'''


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
    Helpers for testing that opaque holes are skipped.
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
    Test that params nd declaration are renamed
    """
    func = {"params": [("a", "ℝ")], "body": ("var", "a"), "statements": []}
    assert rename(func, "a", "a_1") == {
        "params": [("a_1", "ℝ")],
        "body": ("var", "a_1"),
        "statements": []
    }


def test_rename_binders_only_renames_their_scope():
    """
    Tests binders are renames
    """
    template = ("add", ("var", "i"), ("for_expr", "i", ("var", "i"), ("hole",
                                                                      "body")))
    renamed = rename_binders(template, {"i"})
    # the size expression is outside the loop, so it keeps the free i
    assert renamed == ("add", ("var", "i"), ("for_expr", "i_1", ("var", "i"),
                                             ("hole", "body")))


def test_fill_holes_and_binder_holes():
    """
    Test ataht holes are filled properly.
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


def test_count_and_named_holes():
    """
    Helper for testing that holes are counted and the names are stored
    as expected.
    """
    template = ("mul", ("index", ("hole", "A"), ("hole", "i")),
                ("call", ("hole", "f"), [("hole", "i")]))
    assert count_holes(template, {}) == {"A": 1, "i": 2, "f": 1}
    assert named_holes(template, set()) == {"A", "f"}


def test_free_names():
    """
    Tests that which names are present
    """
    template = ("add", ("call", "sq", [
        ("var", "g")
    ]), ("index", "W", ("num", 0)), ("method_call", "model", "loss", []),
                ("for_expr", "i", ("num", 3), ("var", "i")), ("hole", "x"))
    assert free_names(template) == {"sq", "g", "W", "model"}


def test_declared_names():
    """
    Helper for catching which declarned names are taken
    """
    assert declared_names(("decl", "x", "ℝ", ("num", 1.0), 1)) == ["x"]
    assert declared_names(
        ("dual_sample", "x", "ℝ", "y", "ℝ", ("var", "d"))) == ["x", "y"]
    assert declared_names(
        ("stmt_tuple_unpack", [("a", "ℝ"), ("b", "ℝ")], None)) == ["a", "b"]
    assert declared_names(("for_expr", "i", ("num", 3), ("var", "i"))) == \
        ["i"]
    assert declared_names(("expr", ("var", "x"), 1)) == []


def test_local_names():
    """
    Given a dictionary, yests which are the local names defined.
    """
    func = {
        "params": [("x", "ℝ")],
        "loop_var": "i",
        "init_stmts": [("init_assign", "acc", ("num", 0.0))],
        "loop_body": [("loop_decl", "t", "ℝ", ("var", "x"))],
        "body": ("var", "acc"),
    }
    assert local_names(func) == {"x", "i", "acc", "t"}


def test_parse_syntax_pattern():
    """
    Tests general lexer and parse syntax of macros
    """
    assert parse_syntax_pattern(raw_tokens("{A}ᵀ")) == \
        [("hole", "A"), ("word", "ᵀ")]
    assert parse_syntax_pattern(raw_tokens("iterate {f} from {x}")) == \
        [("word", "iterate"), ("hole", "f"), ("word", "from"), ("hole", "x")]
    with pytest.raises(SyntaxError, match="fixed words between holes"):
        parse_syntax_pattern(raw_tokens("mix {a} {b}"))
    with pytest.raises(SyntaxError, match="fixed words between holes"):
        parse_syntax_pattern(raw_tokens("{a}"))


def test_rewrite_syntax_uses_nested_and_repeated():
    """
    rewrite syntax whold take into account nested and repeated statemetns.
    """
    half = [("word", "half"), ("hole", "x")]
    line = rewrite_syntax_uses(raw_tokens("y = half half 8.0\n"),
                               {"half": [half]})
    assert [t.value for t in line][:-1] == \
        ["y", "=", "half", "(", "half", "(", 8.0, ")", ")"]
    tr = [("hole", "A"), ("word", "ᵀ")]
    line = rewrite_syntax_uses(raw_tokens("Aᵀ @ Bᵀ\n"), {"ᵀ": [tr]})
    assert [t.value for t in line][:-1] == \
        ["ᵀ", "(", "A", ")", "@", "ᵀ", "(", "B", ")"]

    # no matching lines
    half = [("word", "half"), ("hole", "x"), ("word", "of")]
    line = raw_tokens("half = 3.0\n")
    assert rewrite_syntax_uses(line, {"half": [half]}) == line


def test_call_shaped_macros():
    """
    Test macro expansion, the CIC and codegen, full program run
    """
    src = SQ + TWICE + '''
def half(y: ℝ): ℝ:
    return y / 2.0

def-syntax compose({f}, {g}, {x}):
    {f}({g}({x}))

def-syntax four_times({f}, {x}):
    twice({f}, twice({f}, {x}))

twice(sq, 3.0)
compose(sq, half, 6.0)
four_times(half, 32.0)
'''
    assert run_values(src) == [81.0, 9.0, 2.0]

    # case of noration macros
    src = SQ + SQUARE_OF + '''
def-syntax lerp {a} to {b} by {t}:
    {a} + {t} * ({b} - {a})

def smoothstep(t: ℝ): ℝ:
    return lerp 0.0 to 1.0 by t * t * (3.0 - 2.0 * t)

lerp 0.0 to 10.0 by 0.25
smoothstep(0.5)
square of square of 2.0
'''
    assert run_values(src) == [2.5, 0.5, 16.0]

    # macro for postfix transpose
    src = '''
def transpose(M: ℝ[m, n]): ℝ[n, m]:
    return for j : ℕ(n) → for k : ℕ(m) → M[k, j]

def-syntax {A}ᵀ:
    transpose({A})

def gram(M: ℝ[m, n]): ℝ[n, n]:
    return Mᵀ @ M

A: ℝ[2, 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
Aᵀ
gram(A)
'''
    values, errors = run_phyk(src)
    assert errors == []
    assert values == [
        "[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]",
        "[[17.0, 22.0, 27.0], [22.0, 29.0, 36.0], "
        "[27.0, 36.0, 45.0]]"
    ]


def test_thigiene():
    """
    Tests for hygiene. A template binder does not capture local variable.
    """
    src = '''
def-syntax total {n} of {body}:
    sum(for j : ℕ({n}) → {body})

x : ℝ[4] = [1.0, 2.0, 3.0, 4.0]
j : ℝ = 10.0
total 3 of j * x[0]
'''
    assert run_values(src) == [30.0]  # not 0 + 1 + 2

    # binder holes calls bind name
    src = '''
def-syntax Σ {k} below {n} of {body}:
    sum(for {k} : ℕ({n}) → {body})

x : ℝ[4] = [1.0, 2.0, 3.0, 4.0]
Σ k below 4 of x[k] * x[k]
'''
    assert run_values(src) == [30.0]

    # method and class member doesnt capture tempelate refernece
    src = SQ + SQUARE_OF + '''
class Scaler(k: ℝ):
    def λ(sq: ℝ) → ℝ:
        return k * square of sq

class Box(sq: ℝ):
    def λ(x: ℝ) → ℝ:
        return sq + square of x

s = Scaler(2.0)
s(3.0)
b = Box(1.0)
b(3.0)
'''
    assert run_values(src) == [18.0, 10.0]

    # a class's members are its parameters and field names, whatever the
    # field types (a tensor type holds lists)
    src = '''
def-syntax zeros:
    syntax-rules:
        () → 0.0
        ({n}, {m}...) → for k : ℕ({n}) → zeros({m}...)

class Pair(a: ℝ):
    v: ℝ[1,2]
    def λ(x: ℝ) → ℝ:
        return x * a

z: ℝ[1, 2] = zeros(1, 2)
z
'''
    assert run_phyk(src)[0] == ["[[0.0, 0.0]]"]

    # class memeber shadowing non function is an error
    src = '''
def-syntax scaled {x}:
    {x} * sum([1.0])

class Box(sum: ℝ):
    def λ(x: ℝ) → ℝ:
        return scaled x
'''
    with pytest.raises(SyntaxError, match="rename the member"):
        unified_ast(src)

    # tpo level varable does nor capture tmepllate refence
    src = SQ + SQUARE_OF + '''
sq : ℝ = 4.0
square of sq
sq
'''
    assert run_values(src) == [16.0, 4.0]

    # repeated value is evaluet just once.
    src = '''
def-syntax cube({x}):
    {x} * {x} * {x}

def g(y: ℝ): ℝ:
    return cube(y + 1.0)

g(1.0)
cube(1.0 + 1.0)
'''
    assert run_values(src) == [8.0, 8.0]
    unified = unified_ast(src)
    assert unified["functions"]["g"]["statements"] == [
        ("body_assign", "x_1", ("add", ("var", "y"), ("num", 1.0)))
    ]

    # local vars named as macros, the macros must shdow it.
    src = SQ + TWICE + '''
def apply(twice: ℝ → ℝ, y: ℝ): ℝ:
    return twice(y)

apply(sq, 3.0)
twice(sq, 2.0)
twice : ℝ = 5.0
twice
'''
    assert run_values(src) == [9.0, 16.0, 5.0]


HALF = '''
def-syntax half {x}:
    {x} / 2.0
'''


def test_line_bindings():
    """
    Test line binding and shadowinfg cases.
    """
    half = {"half": [[("word", "half"), ("hole", "x")]]}
    assert line_bindings(raw_tokens("def f(half: ℝ): ℝ:"), half) == \
        (set(), {"half"}, set())
    assert line_bindings(raw_tokens("half : ℝ = 2.0"), half) == \
        ({"half"}, set(), set())
    assert line_bindings(raw_tokens("for half : ℕ(3):"), half) == \
        (set(), {"half"}, set())
    assert line_bindings(raw_tokens("y = sum(for half : ℕ(3) → half)"),
                         half) == (set(), set(), {"half"})
    assert line_bindings(raw_tokens("y = half 8.0"), half) == \
        (set(), set(), set())

    src = HALF + '''
def f(half: ℝ): ℝ:
    return half + 1.0

f(3.0)
half 8.0
'''
    assert run_values(src) == [4.0, 4.0]

    src = HALF + '''
def f(y: ℝ): ℝ:
    half : ℝ = y * 3.0
    return half + 1.0

def g(y: ℝ): ℝ:
    return half y

f(3.0)
g(8.0)
'''
    assert run_values(src) == [10.0, 4.0]

    src = HALF + '''
s : ℝ = 0.0
for half : ℕ(3):
    s = s + half
s
sum(for half : ℕ(4) → half * 1.0)
half 8.0
'''
    assert run_values(src) == [3.0, 6.0, 4.0]

    src = HALF + '''
half 8.0
half : ℝ = 2.0
half * 3.0
'''
    assert run_values(src) == [4.0, 6.0]

    src = '''
def pair(x: ℝ): ℝ[2]:
    return [x, 2.0 * x]

def-syntax second of {x}:
    pair({x})[1]

def f(pair: ℝ): ℝ:
    return second of pair

f(3.0)
'''
    # CIC does not elaborate f(x)[i] yet, with or without macros, so only
    # the value is checked
    values, _ = run_phyk(src)
    assert values == ["6.0"]


def test_for_body_declaration_is_a_new_binding():
    """
    Body declaration is a new binding.
    """
    src = '''
g : ℝ = 10.0

def-syntax addg {x}:
    {x} + g

for k : ℕ(2):
    print(g)
    g : ℝ = 5.0
    print(addg 1.0)
g
'''
    # the caller's g is 5.0 after its declaration, the template's g is 10.0
    assert run_values(src) == [10.0, 11.0, 5.0, 11.0, 5.0]


SWAP = '''
def-syntax swap({x}, {y}):
    tmp = {x}
    {x} = {y}
    {y} = tmp
'''


def test_statement_template_helpers():
    """
    tests for statement template helpers and macro parse
    statement templates.
    """
    template = [("macro_assign", "t", ("hole", "x")),
                ("macro_assign", ("hole", "x"), ("hole", "y")),
                ("macro_assign", ("hole", "y"), ("var", "t"))]
    assert template_locals(template) == ["t"]
    assert assigned_holes(template) == {"x", "y"}
    assert rename_binders(template,
                          {"t"})[0] == ("macro_assign", "t_1", ("hole", "x"))
    filled = fill_holes(template, {"x": ("var", "a"), "y": ("var", "b")})
    assert filled[1] == ("macro_assign", "a", ("var", "b"))
    with pytest.raises(SyntaxError, match="assigned to"):
        fill_holes(template, {"x": ("num", 1.0), "y": ("var", "b")})
    assert make_decl("t", "ℝ", ("num", 1.0),
                     ("loop_call", "f", [])) == ("loop_decl", "t", "ℝ", ("num",
                                                                         1.0))
    macros = {"swap": {"params": ["x", "y"], "template": template}}
    assert macro_stmt_use(("for_call", "swap", []), macros) == ("swap", [])
    assert macro_stmt_use(("for_call", "print", []), macros) is None

    unified_ast(SWAP)
    assert symbol_table["swap"]["value"]["template"] == [
        ("macro_assign", "tmp", ("hole", "x")),
        ("macro_assign", ("hole", "x"), ("hole", "y")),
        ("macro_assign", ("hole", "y"), ("var", "tmp")),
    ]

    # swap should work at top level program.
    src = SWAP + '''
a : ℝ = 1.0
b : ℝ = 2.0
swap(a, b)
a
b
'''
    assert run_values(src) == [2.0, 1.0]


def test_swap_in_function_branch_and_loop():
    """
    Tests for macros alled insde a branch and loop
    """
    src = SWAP + '''
def sorted_diff(p: ℝ, q: ℝ): ℝ:
    if p > q:
        swap(p, q)
    return q - p

def swap_twice(v: ℝ[2]): ℝ:
    x : ℝ = v[0]
    y : ℝ = v[1]
    for i : ℕ(2):
        swap(x, y)
    return x - y

sorted_diff(5.0, 3.0)
sorted_diff(3.0, 5.0)
swap_twice([1.0, 2.0])
'''
    assert run_values(src) == [2.0, 2.0, -1.0]


def test_statement_macro_hoists_repeated_argument():
    """
    macros stamemtes shold hoist repeated argumetns
    """
    src = '''
def-syntax add_twice({x}, {v}):
    {x} = {x} + {v} + {v}

a : ℝ = 1.0
add_twice(a, a * 2.0)
a
'''
    assert run_values(src) == [5.0]
    program = unified_ast(src)["program"]
    a_times_2 = ("mul", ("var", "a"), ("num", 2.0))
    assert program[1][:3] == ("assign", "v_1", a_times_2)


def test_statement_macro_errors():
    """
    Test macro errors should be reported proerply.
    """
    with pytest.raises(SyntaxError, match="assigns to"):
        unified_ast(SWAP + "b : ℝ = 2.0\nswap(b + 1.0, b)\n")
    with pytest.raises(SyntaxError, match="own line"):
        unified_ast(SWAP + "a : ℝ = 1.0\nb : ℝ = 2.0\nc : ℝ = swap(a, b)\n")


WHILE = '''
def-syntax while {cond} {body}...:
    running : ℝ = 1.0
    skipping : ℝ = 0.0
    for k : ℕ(1000):
        if running > 0.0:
            skipping = 0.0
            if {cond}:
                {body}...
            else:
                running = 0.0
    break:
        running = 0.0
    continue:
        skipping = 1.0
'''


def test_escape_word_guards_the_rest():
    """
    Tests for escape work that stores the rest of assignment poropely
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
    with pytest.raises(SyntaxError, match="one assignment"):
        escape_meaning("break", [])


def test_while_macro():
    """
    Tests while macro runs correclty
    """
    src = WHILE + '''
x : ℝ = 0.0
while x < 3.0:
    x = x + 1.0
x
'''
    assert run_values(src) == [3.0]


def test_while_continue():
    src = WHILE + '''
m : ℝ = 0.0
total : ℝ = 0.0
while m < 9.0:
    m = m + 1.0
    if m == 4.0:
        continue
    if m > 6.5:
        break
    total = total + m
total
'''
    assert run_values(src) == [17.0]


def test_nested_while_break_binds_innermost():
    src = WHILE + '''
m : ℝ = 0.0
total : ℝ = 0.0
while m < 10.0:
    m = m + 1.0
    j : ℝ = 0.0
    while j < 10.0:
        j = j + 1.0
        if j > m:
            break
        total = total + 1.0
    if m > 3.5:
        break
total
'''
    assert run_values(src) == [10.0]
    # inside a for loop
    src = WHILE + '''
s : ℝ = 0.0
for n : ℕ(3):
    c : ℝ = 0.0
    while c < 2.0:
        c = c + 1.0
        s = s + 1.0
s
'''
    assert run_values(src) == [6.0]

    # should not capture inner value
    src = WHILE + '''
running : ℝ = 5.0
k : ℝ = 0.0
while running < 8.0:
    running = running + 1.0
    k = k + 1.0
running
k
'''
    assert run_values(src) == [8.0, 3.0]

    # body decalratino should be a new assignment
    src = WHILE + '''
g : ℝ = 10.0

def-syntax addg {x}:
    {x} + g

n : ℝ = 0.0
while n < 1.0:
    g : ℝ = 5.0
    n = n + 1.0
    print(addg 1.0)
'''
    assert run_values(src) == [11.0]

    # macro whikle early stop
    src = WHILE + '''
x : ℝ = 0.0
while x < 3.0:
    x = x + 1.0
    if x > 1.5:
        break
x
'''
    code = from_ast_to_torch(unified_ast(src), print_code=False).splitlines()
    loop = next(k for k, line in enumerate(code) if line.startswith("for "))
    assert code[loop + 1:loop +
                3] == ["    if not (running_1 > 0.0):", "        break"]
    assert run_values(src) == [2.0]


ZEROS = '''
def-syntax zeros():
    0.0

def-syntax zeros({n}, {m}...):
    for k : ℕ({n}) → zeros({m}...)
'''

ZEROS_RULES = '''
def-syntax zeros:
    syntax-rules:
        () → 0.0
        ({n}, {m}...) → for k : ℕ({n}) → zeros({m}...)
'''


def test_zeros_macro():
    # one def-syntax with a syntax-rules block, same macro as ZEROS
    unified_ast(ZEROS_RULES)
    zeros = symbol_table["zeros"]["value"]
    assert [(r["params"], r["rest"]) for r in zeros["clauses"]] == \
        [([], None), (["n"], "m")]
    values, errors = run_phyk(ZEROS_RULES + "zeros()\nzeros(2, 3)\n")
    assert errors == []
    assert values == ["0.0", "[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"]

    # a parenthesized template is no rule, (...) is not followed by →
    src = "def-syntax tau:\n    (2.0 * 3.0)\n\ntau\n"
    assert run_values(src) == [6.0]

    unified_ast(ZEROS)
    zeros = symbol_table["zeros"]["value"]
    assert [(r["params"], r["rest"]) for r in zeros["clauses"]] == \
        [([], None), (["n"], "m")]
    assert select_rule("zeros", zeros, 0)["template"] == ("num", 0.0)
    assert select_rule("zeros", zeros, 3)["rest"] == "m"
    one = {"params": ["n"], "rest": None, "template": ("hole", "n")}
    with pytest.raises(SyntaxError, match="takes 1 argument"):
        select_rule("one", one, 2)

    src = ZEROS + '''
zeros()
zeros(4)
zeros(2, 3)
zeros(2, 2, 2)
'''
    values, errors = run_phyk(src)
    assert errors == []
    assert values == [
        "0.0", "[0.0, 0.0, 0.0, 0.0]", "[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]",
        "[[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]"
    ]

    # should be cic verified
    src = ZEROS + '''
nx : ℕ = 3
f: ℝ[nx, 2] = zeros(nx, 2)
bad: ℝ[2, 2] = zeros(3, 2)
'''
    errors = [str(e) for e in run_phyk(src)[1]]
    assert errors == [
        "At top level ('bad'): inferred type does not match "
        "declared type"
    ]

    # do not capture caller's name
    # the template's loop variable k is fresh at every level
    src = ZEROS + '''
k : ℕ = 2
g: ℝ[2, 3] = zeros(k, 3)
g
'''
    assert run_phyk(src) == (["[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"], [])


def test_rest_hole_errors():
    with pytest.raises(SyntaxError, match="takes 0 or 2\\+ argument"):
        unified_ast(
            ZEROS.replace("{n}, {m}...", "{n}, {p}, {m}...") + "zeros(1)\n")
    with pytest.raises(SyntaxError, match="use it as {m}... in a call"):
        unified_ast("def-syntax first({n}, {m}...):\n    {m}\n"
                    "first(1, 2)\n")
    with pytest.raises(SyntaxError, match="needs remaining arguments"):
        unified_ast("def-syntax f({n}):\n    g({n}...)\nf(1)\n")
