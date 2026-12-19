from itertools import count
from typing import Any, Iterator, Optional

MAX_EXPANSION_DEPTH = 64

# Expression nodes binding the name at index 1, and the indices in its scope
BINDERS = {
    "for_expr": (3, ),
    "for_expr_range": (4, ),
    "sample_expr": (),
    "typed_sample_expr": (),
}

# Statements declaring names, and the indices holding them (a name, or a
# list of names or (name, type) pairs)
DECLS = {
    # function bodies
    "body_decl": (1, ),
    "body_assign": (1, ),
    "body_zeros_decl": (1, ),
    "body_tuple_unpack": (1, ),
    "body_for": (1, ),
    "body_for_accum": (1, ),
    "body_for_map": (1, ),
    "body_for_range": (1, ),
    "init_assign": (1, ),
    # loop bodies
    "loop_decl": (1, ),
    "loop_assign": (1, ),
    "loop_tuple_unpack": (1, ),
    "loop_for_range": (1, ),
    # top level for bodies
    "for_decl": (1, ),
    "for_assign": (1, ),
    "for_loop": (1, ),
    "for_loop_range": (1, ),
    # top level
    "decl": (1, ),
    "assign": (1, ),
    "unit_decl": (1, ),
    "stmt_tuple_unpack": (1, ),
    "symbol_decl_multi": (1, ),
    "function_decl_multi": (1, ),
    "equation_decl": (1, ),
    # randomness ELF
    "sample": (1, ),
    "typed_sample": (1, ),
    "sample_rhs": (1, ),
    "dual_sample": (1, 3),
}

# a plain assignment changes the current binding instead similar to
# Racket's set!
NEW_BINDINGS = ("decl", "unit_decl", "typed_sample", "dual_sample",
                "stmt_tuple_unpack", "symbol_decl_multi",
                "function_decl_multi", "equation_decl")

# Typed declarations in a block of a top level statement
# a name stays bound after a for loop
NESTED_DECLS = ("for_decl", "loop_decl", "decl", "unit_decl")

# Top level statements, nested statement lists use the "body_", "loop_" and
# "for_" prefixed statements
PROGRAM_STMTS = tuple(DECLS) + ("expr", "if_else", "if_only", "macro_block")

# Assignment statement for a hoisted value, by statement prefix
ASSIGN_TAGS = {
    "body_": "body_assign",
    "loop_": "loop_assign",
    "for_": "for_assign"
}

# Expression positions evaluated only on some paths, nothing is hoisted out
CONDITIONAL = {"body_if_return": (2, ), "body_if_else_return": (2, 3)}

# Nodes whose index 2 is an attribute name (obj.field, obj.method(...))
ATTRIBUTES = ("field_access", "method_call", "body_field_assign",
              "for_field_assign")

# Nodes whose strings are data, never names
OPAQUE = ("string", "equation_string", "hole", "arg_splice", "syntax_def",
          "func_def", "class_def")

# Arguments that do not need hoisting
TRIVIAL = ("var", "num", "complex", "string")

# Nodes naming a function or array at index 1: f(x), A[i], A[i, j]
NAMED = ("call", "call_index", "index", "indexN")

# Statements of a statement macro template, assigning the name at index 1
TEMPLATE_STMTS = ("macro_assign", "macro_decl")

# Call statements, by statement prefix, a statement macro can be used as
CALL_STMTS = ("body_call", "loop_call", "for_call")

# Typed declaration statement, by statement prefix
DECL_TAGS = {"body_": "body_decl", "loop_": "loop_decl", "for_": "for_decl"}

# Uses of a macro taking a block (while x < 3.0: ...): at the top level, in
# for bodies, in function bodies and in function loop bodies
BLOCK_USES = ("macro_block", "for_macro_block", "body_macro_block",
              "loop_macro_block")

# How a template's for and if blocks are written, by statement prefix (""
# is the top level): (for, if, if else)
BLOCK_TAGS = {
    "": ("for_loop_range", "if_only", "if_else"),
    "for_": ("for_loop_range", "for_if", "for_if_else"),
    "body_": ("body_for_range", "body_if", "body_if_else"),
    "loop_": ("loop_for_range", "loop_if", "loop_if_else"),
}

# Prefix of the statements in a template's for and if blocks, by the prefix
# of the statement around them
LOOP_PREFIX = {"": "for_", "for_": "for_", "body_": "loop_", "loop_": "loop_"}
IF_PREFIX = {"": "for_", "for_": "for_", "body_": "body_", "loop_": "loop_"}

# Loop statements, by tag: position of their body
LOOP_BODY = {
    "for_loop_range": 4,
    "loop_for_range": 4,
    "body_for_range": 4,
    "for_loop": 2,
    "body_for": 2
}

# Function body statements a loop body statement can be written with
BODY_TAGS = ("body_assign", "body_decl", "body_call", "body_if",
             "body_if_else", "body_for_range")


def subnodes(node: Any, skip: tuple = ()) -> Iterator[tuple]:
    """
    Every AST node in ``node``. ``subnodes``, if skip is sepcidfied, avoids
    going thoriug the holes of a macro node expresisons.

    Parameters
    ----------
    node : ASTNode
        AST node, or unified AST to be inspected.
    skip : tuple, default ()
        Node tags neither yielded nor entered.

    Examples
    --------
    >>> from physika.utils.macro_utils import subnodes
    >>> [n[0] for n in subnodes([("add", ("var", "x"), ("hole", "y"))])]
    ['add', 'var', 'hole']
    >>> [n[0] for n in subnodes(("add", ("hole", "y")), skip=("hole", ))]
    ['add']
    """
    if isinstance(node, dict):
        for v in node.values():
            yield from subnodes(v, skip)
    elif isinstance(node, list):
        for n in node:
            yield from subnodes(n, skip)
    elif isinstance(node, tuple) and node and node[0] not in skip:
        yield node
        for n in node:
            yield from subnodes(n, skip)


def all_names(node: Any, out: set[str]) -> set[str]:
    """
    Collect every string names in ``node``, used to pick
    fresh names and preserve hygiene for repeated var names in
    macro declaration.

    Parameters
    ----------
    node : ASTNode
        AST node, list or dict to search.
    out : set[str]
        Strings are added to this set as output.

    Examples
    --------
    >>> from physika.utils.macro_utils import all_names
    >>> sorted(all_names(("call", "f", [("var", "x")]), set()))
    ['call', 'f', 'var', 'x']
    """
    if isinstance(node, str):
        out.add(node)
    elif isinstance(node, dict):
        for v in node.values():
            all_names(v, out)
    elif isinstance(node, (tuple, list)):
        for n in node:
            all_names(n, out)
    return out


def fresh_name(name: str, taken: set[str]) -> str:
    """
    If there are repeated names for variables in top level and
    inside a macro declaration, this function adds a number to the repeated
    name (``name_1``, ``name_2``, in `taken`)

    Parameters
    ----------
    name : str
        Base name, e.g. ``"i"``.
    taken : set[str]
        Names already in use. The new name is added to it.

    Examples
    --------
    >>> from physika.utils.macro_utils import fresh_name
    >>> taken = {"i", "i_1"}
    >>> fresh_name("i", taken)
    'i_2'
    >>> "i_2" in taken
    True
    """
    for k in count(1):
        new = f"{name}_{k}"
        if new not in taken:
            taken.add(new)
            return new
    raise AssertionError


def rename(node: Any, old: str, new: str) -> Any:
    """
    Rename every use of name ``old`` to ``new`` in ``node``.

    Parameters
    ----------
    node : Any
        AST node, list or dict to rename in.
    old : str
        Name to replace.
    new : str
        Replacement name.

    Examples
    --------
    >>> from physika.utils.macro_utils import rename
    >>> rename(("add", ("var", "i"), ("hole", "i")), "i", "i_1")
    ('add', ('var', 'i_1'), ('hole', 'i'))
    >>> rename([("i", "ℕ")], "i", "i_1")
    [('i_1', 'ℕ')]
    >>> rename(("method_call", "i", "i", []), "i", "i_1")
    ('method_call', 'i_1', 'i', [])
    """
    if isinstance(node, str):
        return new if node == old else node
    if isinstance(node, dict):
        return {k: rename(v, old, new) for k, v in node.items()}
    if isinstance(node, list):
        return [rename(n, old, new) for n in node]
    if not isinstance(node, tuple) or not node or node[0] in OPAQUE:
        return node
    return tuple(
        n if i == 2 and node[0] in ATTRIBUTES else rename(n, old, new)
        for i, n in enumerate(node))


def rename_binders(template: Any, taken: set[str], top: bool = True) -> Any:
    """
    Give every name bound inside a macro template a fresh name.

    Parameters
    ----------
    template : Any
        Macro template: an expression node, or a list of
        template statements.
    taken : set[str]
        Names already in use, fresh names are added to it.
    top : bool, default True
        Whether ``template`` is the whole template, so the
        names its statements assign are renamed too.

    Examples
    --------
    >>> from physika.utils.macro_utils import rename_binders
    >>> body = ("add", ("var", "i"), ("hole", "x"))
    >>> rename_binders(("for_expr", "i", ("num", 3), body), {"i"})
    ('for_expr', 'i_1', ('num', 3), ('add', ('var', 'i_1'), ('hole', 'x')))
    >>> rename_binders([("macro_assign", "t", ("hole", "x")),
    ...                 ("macro_assign", ("hole", "x"), ("var", "t"))], {"t"})
    [('macro_assign', 't_1', ('hole', 'x')), ('macro_assign', ('hole', 'x'), ('var', 't_1'))]
    """  # noqa: E501
    if isinstance(template, list):
        # Names a statement template assigns are local to each use
        # similar to racket template let binds
        out = [rename_binders(n, taken, False) for n in template]
        for name in template_locals(out) if top else []:
            out = rename(out, name, fresh_name(name, taken))
        return out
    if not isinstance(template, tuple) or not template or \
            template[0] in OPAQUE:
        return template
    node = tuple(rename_binders(n, taken, False) for n in template)
    if node[0] in BINDERS and isinstance(node[1], str):
        old, new = node[1], fresh_name(node[1], taken)
        scope = BINDERS[node[0]]
        node = node[:1] + (new, ) + tuple(
            rename(n, old, new) if i in scope else n
            for i, n in enumerate(node[2:], start=2))
    return node


def fill_holes(template: Any, bindings: dict[str, Any]) -> Any:
    """
    Replace every ``("hole", name)`` in ``template`` by ``bindings[name]``

    Parameters
    ----------
    template : Any
        Macro template with ``("hole", name)`` nodes.
    bindings : dict[str, Any]
        Hole name to the AST node it stands for, a statement
        list for a block hole, or ``("rest_args", args)`` for a
        ``{x}...`` hole.

    Examples
    --------
    >>> from physika.utils.macro_utils import fill_holes
    >>> fill_holes(("call", "f", [("hole", "x")]), {"x": ("num", 1.0)})
    ('call', 'f', [('num', 1.0)])
    >>> fill_holes(("for_expr", ("hole", "i"), ("num", 3), ("var", "k")),
    ...            {"i": ("var", "k")})
    ('for_expr', 'k', ('num', 3), ('var', 'k'))
    """
    if isinstance(template, list):
        out = []
        for t in template:
            if isinstance(t, tuple) and t[:1] == ("arg_splice", ):
                if not isinstance(bindings.get(t[1]), tuple) or \
                        bindings[t[1]][:1] != ("rest_args", ):
                    # call to args
                    raise SyntaxError(f"Macro hole '{{{t[1]}}}...' needs "
                                      "remaining arguments, "
                                      f"{{{t[1]}}}... in the header")
                out.extend(bindings[t[1]][1])
                continue
            if isinstance(t, tuple) and t[:1] == ("macro_splice", ):
                # refer to body stmts
                if not isinstance(bindings.get(t[1]), list):
                    raise SyntaxError(f"Macro block '{{{t[1]}}}...' needs "
                                      "the block of a use")
                out.extend(bindings[t[1]])
            else:
                out.append(fill_holes(t, bindings))
        return out
    if not isinstance(template, tuple) or not template:
        return template
    if template[0] == "hole":
        if template[1] not in bindings:
            raise SyntaxError(f"Unknown macro hole '{{{template[1]}}}'")
        if isinstance(bindings[template[1]], tuple) and \
                bindings[template[1]][:1] == ("rest_args", ):
            raise SyntaxError(f"Macro hole '{{{template[1]}}}' takes the "
                              "rest of the arguments, use it as "
                              f"{{{template[1]}}}... in a call")
        return bindings[template[1]]
    node = tuple(fill_holes(t, bindings) for t in template)
    if node[0] in TEMPLATE_STMTS and isinstance(node[1], tuple):
        if node[1][0] != "var":
            raise SyntaxError(
                f"Macro hole '{{{template[1][1]}}}' is assigned to, it "
                "must be given a variable")
        node = node[:1] + (node[1][1], ) + node[2:]
    if node[0] in BINDERS and isinstance(node[1], tuple):
        if node[1][0] != "var":
            raise SyntaxError(
                f"Macro hole '{{{template[1][1]}}}' binds a variable, it "
                "must be given a name")
        node = node[:1] + (node[1][1], ) + node[2:]
    return node


def macro_rules(macro: dict) -> list[dict]:
    """
    The rules of a macro, in the order they are tried.

    Parameters
    ----------
    macro : dict
        Macro symbol table entry: one rule (``params``,
        ``template``) or a rule set under ``"clauses"``.

    Examples
    --------
    >>> from physika.utils.macro_utils import macro_rules
    >>> macro_rules({"params": ["x"], "template": ("hole", "x")})
    [{'params': ['x'], 'template': ('hole', 'x')}]
    """
    return macro.get("clauses", [macro])


def select_rule(name: str, macro: dict, n_args: int) -> dict:
    """
    First rule of ``macro`` taking ``n_args`` arguments, like
    Racket's ``syntax-rules``: exactly its holes, or at least them when its
    last hole takes the rest (``{m}...``).

    Parameters
    ----------
    name : str
        Macro name, for the error message.
    macro : dict
        Macro symbol table entry.
    n_args : int
        Number of arguments of the use.

    Examples
    --------
    >>> from physika.utils.macro_utils import select_rule
    >>> zeros = {"clauses": [
    ...     {"params": [], "rest": None, "template": ("num", 0.0)},
    ...     {"params": ["n"], "rest": "m", "template": ("hole", "n")}]}
    >>> select_rule("zeros", zeros, 0)["template"]
    ('num', 0.0)
    >>> select_rule("zeros", zeros, 3)["rest"]
    'm'
    """
    for rule in macro_rules(macro):
        n = len(rule["params"])
        if n_args == n or (rule.get("rest") is not None and n_args > n):
            return rule
    counts = sorted({
        f"{len(r['params'])}+" if r.get("rest") else str(len(r["params"]))
        for r in macro_rules(macro)
    })
    raise SyntaxError(f"Macro '{name}' takes {' or '.join(counts)} "
                      f"argument(s), got {n_args}")


def count_holes(template: Any, out: dict[str, int]) -> dict[str, int]:
    """Number of uses of each hole in ``template``.

    Parameters
    ----------
    template : Any
        Macro template.
    out : dict[str, int]
        Counts per hole name, updated in place.

    Examples
    --------
    >>> from physika.utils.macro_utils import count_holes
    >>> count_holes(("mul", ("hole", "x"), ("hole", "x")), {})
    {'x': 2}
    """
    for node in subnodes(template):
        if node[0] == "hole":
            out[node[1]] = out.get(node[1], 0) + 1
    return out


def named_holes(template: Any, out: set[str]) -> set[str]:
    """
    Holes used as a named function or array (``{f}(x)``, ``{A}[i]``).

    Parameters
    ----------
    template : Any
        Macro template.
    out : set[str]
        Hole names found, updated in place.

    Examples
    --------
    >>> from physika.utils.macro_utils import named_holes
    >>> sorted(named_holes(("index", ("hole", "A"), ("hole", "i")), set()))
    ['A']
    """
    out.update(
        node[1][1] for node in subnodes(template)
        if node[0] in NAMED and isinstance(node[1], tuple) and node[1][:1] == (
            "hole", ))
    return out


def template_locals(template: Any) -> list[str]:
    """
    Names a statement macro template assigns, in order.

    Parameters
    ----------
    template : Any
        Macro template; only a statement template (a list)
        has locals.

    Examples
    --------
    >>> from physika.utils.macro_utils import template_locals
    >>> template_locals([("macro_assign", "t", ("hole", "x")),
    ...                  ("macro_assign", ("hole", "x"), ("var", "t"))])
    ['t']
    >>> template_locals(("var", "t"))
    []
    """
    if not isinstance(template, list):
        return []
    names = []
    for stmt in template:
        if stmt[0] in TEMPLATE_STMTS + ("macro_for", ) and \
                isinstance(stmt[1], str) and stmt[1] not in names:
            names.append(stmt[1])
        for block in template_blocks(stmt):
            names += [n for n in template_locals(block) if n not in names]
    return names


def template_blocks(stmt: tuple) -> list[list]:
    """Statement lists nested in the template statement ``stmt``.

    Parameters
    ----------
    stmt : tuple
        Template statement (``macro_for``, ``macro_if``,
        ``macro_param``, ...).

    Examples
    --------
    >>> from physika.utils.macro_utils import template_blocks
    >>> template_blocks(("macro_if", ("hole", "c"), [("macro_splice", "b")],
    ...                  []))
    [[('macro_splice', 'b')], []]
    """
    if stmt[0] == "macro_for":
        return [stmt[3]]
    if stmt[0] == "macro_if":
        return [stmt[2], stmt[3]]
    if stmt[0] == "macro_param":
        return [stmt[2]]
    return []


def assigned_holes(template: Any) -> set[str]:
    """
    Holes a statement macro template assigns to (``{x} = ...``).

    Parameters
    ----------
    template : Any
        Macro template; only a statement template (a list)
        assigns.

    Examples
    --------
    >>> from physika.utils.macro_utils import assigned_holes
    >>> assigned_holes([("macro_assign", ("hole", "x"), ("hole", "y"))])
    {'x'}
    """
    if not isinstance(template, list):
        return set()
    out = set()
    for stmt in template:
        if stmt[0] in TEMPLATE_STMTS and isinstance(stmt[1], tuple):
            out.add(stmt[1][1])
        for block in template_blocks(stmt):
            out |= assigned_holes(block)
    return out


def looped_holes(template: Any) -> set[str]:
    """Holes used inside a ``for`` block of a statement template, evaluated
    on every iteration, so never hoisted.

    Parameters
    ----------
    template : Any
        Macro template; only a statement template (a list)
        has loops.

    Examples
    --------
    >>> from physika.utils.macro_utils import looped_holes
    >>> looped_holes([("macro_for", "k", ("num", 3),
    ...                [("macro_if", ("hole", "c"), [], [])])])
    {'c'}
    """
    if not isinstance(template, list):
        return set()
    out = set()
    for stmt in template:
        if stmt[0] == "macro_for":
            out |= set(count_holes(stmt[3], {}))
        else:
            for block in template_blocks(stmt):
                out |= looped_holes(block)
    return out


def free_names(template: Any, bound: frozenset = frozenset()) -> set[str]:
    """
    Names a macro template refers to. Variables, called functions,
    indexed arrays and objects whose fields or methods are used.

    Parameters
    ----------
    template : Any
        Macro template or AST node.
    bound : frozenset
        Names bound around ``template`` (by an enclosing
        ``for`` expression), not free.

    Examples
    --------
    >>> from physika.utils.macro_utils import free_names
    >>> t = ("call", "sq", [("for_expr", "i", ("hole", "n"), ("var", "i"))])
    >>> sorted(free_names(t))
    ['sq']
    >>> sorted(free_names(("index", "W", ("num", 0))))
    ['W']
    """
    out: set[str] = set()
    if isinstance(template, list):
        for n in template:
            out |= free_names(n, bound)
        return out
    if not isinstance(template, tuple) or not template or \
            template[0] in OPAQUE:
        return out
    if template[0] in ("var", "field_access", "method_call") + NAMED and \
            isinstance(template[1], str) and template[1] not in bound:
        out.add(template[1])
    if template[0] in BINDERS and isinstance(template[1], str):
        bound = bound | {template[1]}
    for n in template[1:]:
        out |= free_names(n, bound)
    return out


def declared_names(node: Any) -> list[str]:
    """Names declared by statement ``node``.

    Parameters
    ----------
    node : Any
        Statement or binder node.

    Examples
    --------
    >>> from physika.utils.macro_utils import declared_names
    >>> declared_names(("dual_sample", "x", "ℝ", "y", "ℝ", ("var", "d")))
    ['x', 'y']
    >>> declared_names(("body_tuple_unpack", [("a", "ℝ"), "b"], ("var", "f")))
    ['a', 'b']
    """
    if not isinstance(node, tuple) or not node:
        return []
    names = []
    indices = DECLS.get(node[0], (1, ) if node[0] in BINDERS else ())
    for i in indices:
        decl = node[i]
        for d in decl if isinstance(decl, list) else [decl]:
            name = d if isinstance(d, str) else d[0]
            if isinstance(name, str):
                names.append(name)
    return names


def nested_decl(node: Any, name: str) -> Optional[tuple]:
    """
    First typed declaration of ``name`` nested in the blocks of the top
    level statement ``node`` (a ``for`` body, an ``if`` branch, the block
    of a macro use).

    Parameters
    ----------
    node : Any
        Top level program statement.
    name : str
        Declared name to look for.

    Examples
    --------
    >>> from physika.utils.macro_utils import nested_decl
    >>> loop = ("for_loop_range", "k", ("num", 0), ("num", 2),
    ...         [("for_decl", "g", "ℝ", ("num", 5.0))], 1)
    >>> nested_decl(loop, "g")
    ('for_decl', 'g', 'ℝ', ('num', 5.0))
    >>> nested_decl(("decl", "g", "ℝ", ("num", 1.0), 1), "g") is None
    True
    """
    if not isinstance(node, tuple):
        return None
    return next((n for n in subnodes(list(node[1:]), OPAQUE)
                 if n[0] in NESTED_DECLS and n[1] == name), None)


def local_names(func_def: dict) -> set[str]:
    """Parameters and locals declared in a function or method body.

    Parameters
    ----------
    func_def : dict
        Function or method definition (``params``, ``body``,
        ``statements``, ...).

    Examples
    --------
    >>> from physika.utils.macro_utils import local_names
    >>> f = {"params": [("x", "ℝ")], "body": ("var", "y"),
    ...      "statements": [("body_decl", "y", "ℝ", ("var", "x"))]}
    >>> sorted(local_names(f))
    ['x', 'y']
    """
    names = {p[0] for p in func_def.get("params", [])}
    if isinstance(func_def.get("loop_var"), str):
        names.add(func_def["loop_var"])
    for node in subnodes([v for k, v in func_def.items() if k != "params"],
                         OPAQUE):
        names.update(declared_names(node))
    return names


def stmt_tag(node: Any) -> Optional[str]:
    """Tag of ``node`` just for a statement, else ``None``.

    Parameters
    ----------
    node : Any
        AST node.

    Examples
    --------
    >>> from physika.utils.macro_utils import stmt_tag
    >>> stmt_tag(("body_assign", "y", ("num", 1.0)))
    'body_assign'
    >>> stmt_tag(("for_expr", "i", ("num", 3), ("var", "i"))) is None
    True
    """
    if not isinstance(node, tuple) or not node or \
            not isinstance(node[0], str) or node[0] in BINDERS:
        return None
    if node[0] in PROGRAM_STMTS or node[0].startswith(tuple(ASSIGN_TAGS)):
        return node[0]
    return None


def make_assign(name: str, value: Any, like: tuple) -> tuple:
    """
    Assignment ``name = value`` placed before the statement ``like``.

    Parameters
    ----------
    name : str
        Assigned variable.
    value : Any
        Assigned expression.
    like : tuple
        Statement the assignment goes before; its prefix
        (``body_``, ``loop_``, ``for_``, or the top level) picks the
        kind of assignment.

    Examples
    --------
    >>> from physika.utils.macro_utils import make_assign
    >>> make_assign("t", ("num", 1.0), ("body_decl", "y", "ℝ", ("var", "t")))
    ('body_assign', 't', ('num', 1.0))
    >>> make_assign("t", ("num", 1.0), ("expr", ("var", "t"), 7))
    ('assign', 't', ('num', 1.0), 7)
    """
    for prefix, tag in ASSIGN_TAGS.items():
        if like[0].startswith(prefix):
            return (tag, name, value)
    lineno = like[-1] if isinstance(like[-1], int) else 0
    return ("assign", name, value, lineno)


def make_decl(name: str, type_spec: Any, value: Any, like: tuple) -> tuple:
    """Typed declaration ``name : type_spec = value`` placed before the
    statement ``like``.

    Parameters
    ----------
    name : str
        Declared variable.
    type_spec : Any
        Declared type.
    value : Any
        Initial value.
    like : tuple
        Statement the declaration goes before; its prefix
        picks the kind of declaration.

    Examples
    --------
    >>> from physika.utils.macro_utils import make_decl
    >>> make_decl("t", "ℝ", ("num", 1.0), ("body_call", "f", []))
    ('body_decl', 't', 'ℝ', ('num', 1.0))
    >>> make_decl("t", "ℝ", ("num", 1.0), ("expr", ("var", "t"), 7))
    ('decl', 't', 'ℝ', ('num', 1.0), 7)
    """
    for prefix, tag in DECL_TAGS.items():
        if like[0].startswith(prefix):
            return (tag, name, type_spec, value)
    lineno = like[-1] if isinstance(like[-1], int) else 0
    if isinstance(type_spec, tuple) and type_spec[0] == "unit_typed":
        return ("unit_decl", name, type_spec[1], type_spec[2], value, lineno)
    return ("decl", name, type_spec, value, lineno)


def macro_stmt_use(stmt: Any, macros: dict[str, dict]) -> Optional[tuple]:
    """``(name, args)`` if ``stmt`` uses a statement macro on its own line.

    Parameters
    ----------
    stmt : Any
        Statement to inspect.
    macros : dict[str, dict]
        Macros of the program, by name.

    Examples
    --------
    >>> from physika.utils.macro_utils import macro_stmt_use
    >>> swap = {"params": ["x", "y"], "template": []}
    >>> macro_stmt_use(("body_call", "swap", [("var", "a")]), {"swap": swap})
    ('swap', [('var', 'a')])
    >>> macro_stmt_use(("expr", ("var", "a"), 1), {"swap": swap}) is None
    True
    """
    if not isinstance(stmt, tuple) or not stmt:
        return None
    if stmt[0] in CALL_STMTS:
        name, args = stmt[1], stmt[2]
    elif stmt[0] == "expr" and isinstance(stmt[1], tuple) and \
            stmt[1][0] == "call" and len(stmt[1]) == 3:
        name, args = stmt[1][1], stmt[1][2]
    else:
        return None
    if isinstance(name, str) and \
            isinstance(macros.get(name, {}).get("template"), list):
        return name, args
    return None


def stmt_prefix(stmt: tuple) -> str:
    """Prefix of the statement ``stmt`` (``"for_"``, ``"body_"``,
    ``"loop_"``), ``""`` at the top level.

    Parameters
    ----------
    stmt : tuple
        Statement.

    Examples
    --------
    >>> from physika.utils.macro_utils import stmt_prefix
    >>> stmt_prefix(("body_macro_block", "while", [])), stmt_prefix(("expr", ))
    ('body_', '')
    """
    return next((p for p in BLOCK_TAGS if p and stmt[0].startswith(p)), "")


def has_word(stmts: list, word: str) -> bool:
    """Whether the for body ``stmts`` uses ``word`` alone on a line.

    Parameters
    ----------
    stmts : list
        Loop body statements.
    word : str
        Word, e.g. ``"break"``.

    Examples
    --------
    >>> from physika.utils.macro_utils import has_word
    >>> has_word([("for_if", ("cond_gt", ("var", "x"), ("num", 1)),
    ...            [("for_word", "break")])], "break")
    True
    """
    return any(stmt == ("for_word", word) or any(
        has_word(block, word) for block in for_blocks(stmt)) for stmt in stmts)


def for_blocks(stmt: tuple) -> list[list]:
    """Statement lists nested in the for body statement ``stmt``.

    Parameters
    ----------
    stmt : tuple
        Loop body statement (an ``if``, ``if else`` or loop).

    Examples
    --------
    >>> from physika.utils.macro_utils import for_blocks
    >>> for_blocks(("for_if_else", ("cond_gt", ("var", "x"), ("num", 1)),
    ...             [], [("for_word", "break")]))
    [[], [('for_word', 'break')]]
    """
    if stmt[0].endswith("_if"):
        return [stmt[2]]
    if stmt[0].endswith("_if_else"):
        return [stmt[2], stmt[3]]
    if stmt[0] in LOOP_BODY:
        return [stmt[LOOP_BODY[stmt[0]]]]
    return []


def escape_word(stmts: list,
                word: str,
                flag: str,
                value: Any,
                prefix: str = "for_") -> list:
    """Give ``word`` (``break``) in the loop body ``stmts``, of statements
    with ``prefix``, the meaning ``flag = value``, escaping the rest of the
    body.

    Parameters
    ----------
    stmts : list
        The caller's block, loop body statements.
    word : str
        Word to give a meaning, e.g. ``"break"``.
    flag : str
        Variable the meaning assigns, e.g. ``"running"``.
    value : Any
        Value it assigns, e.g. ``("num", 0.0)``.
    prefix : str, default "for_"
        Prefix of the statements of ``stmts``: ``"for_"`` at
        the top level, ``"loop_"`` in a function.

    Examples
    --------
    >>> from physika.utils.macro_utils import escape_word
    >>> body = [("for_if", ("cond_gt", ("var", "x"), ("num", 1)),
    ...          [("for_word", "break")]),
    ...         ("for_assign", "x", ("num", 2))]
    >>> escape_word(body, "break", "on", ("num", 0.0))[1]
    ('for_if', ('cond_neq', ('var', 'on'), ('num', 0.0)), [('for_assign', 'x', ('num', 2))])
    """  # noqa: E501
    escape = (prefix + "assign", flag, value)
    guard = ("cond_neq", ("var", flag), value)
    out: list = []
    for k, stmt in enumerate(stmts):
        if stmt == ("for_word", word):
            out.append(escape)  # the statements after it never run
            return out
        if not has_word([stmt], word):
            out.append(stmt)
            continue
        if stmt[0] in (prefix + "if", prefix + "if_else"):
            out.append(stmt[:2] + tuple(
                escape_word(b, word, flag, value, prefix) for b in stmt[2:]))
        elif stmt[0] in LOOP_BODY:
            at = LOOP_BODY[stmt[0]]
            inner = escape_word(stmt[at], word, flag, value, prefix)
            out.append(stmt[:at] + ([(prefix + "if", guard, inner)], ) +
                       stmt[at + 1:])
        rest = stmts[k + 1:]
        if rest:
            out.append((prefix + "if", guard,
                        escape_word(rest, word, flag, value, prefix)))
        return out
    return out


def escape_meaning(word: str, body: list) -> tuple[str, Any]:
    """``(flag, value)`` of a template's ``word:`` block, ``flag = value``.

    Parameters
    ----------
    word : str
        Word the block gives a meaning, for the error message.
    body : list
        Statements of the template's ``word:`` block.

    Examples
    --------
    >>> from physika.utils.macro_utils import escape_meaning
    >>> escape_meaning("break", [("macro_assign", "on", ("num", 0.0))])
    ('on', ('num', 0.0))
    """
    if len(body) != 1 or body[0][0] != "macro_assign" or \
            not isinstance(body[0][1], str):
        raise SyntaxError(f"The meaning of '{word}' must be one assignment "
                          f"flag = value, got {body}")
    return body[0][1], body[0][2]


def realize(stmt: tuple, like: tuple) -> tuple:
    """Statement (``stmt``) of a filled statement template after macro
    elaboration, written as the kind of statement ``like``
    (top level or for body).

    Parameters
    ----------
    stmt : tuple
        Statement of a filled template, or of the caller's
        block.
    like : tuple
        Statement the macro is used as. The iprefix picks the
        kind of the result.

    Examples
    --------
    >>> from physika.utils.macro_utils import realize
    >>> loop = ("macro_for", "k", ("num", 3),
    ...         [("macro_assign", "x", ("num", 1.0))])
    >>> realize(loop, ("macro_block", "while", [], 4))
    ('for_loop_range', 'k', ('num', 0), ('num', 3), [('for_assign', 'x', ('num', 1.0))], 4)
    """  # noqa: E501
    lineno = like[-1] if isinstance(like[-1], int) else 0
    prefix = stmt_prefix(like)
    if stmt[0] == "macro_assign":
        return make_assign(stmt[1], stmt[2], like)
    if stmt[0] == "macro_decl":
        return make_decl(stmt[1], stmt[2], stmt[3], like)
    if stmt[0] in ("macro_for", "macro_if"):
        inner = (LOOP_PREFIX if stmt[0] == "macro_for" else IF_PREFIX)[prefix]
        blocks = [[realize(s, (inner + "macro_block", )) for s in b]
                  for b in template_blocks(stmt)]
        loop, if_only, if_else = BLOCK_TAGS[prefix]
        if stmt[0] == "macro_for":
            return (loop, stmt[1], ("num", 0), stmt[2], blocks[0]) + (
                (lineno, ) if loop == "for_loop_range" else ())
        if blocks[1]:
            return (if_else, stmt[1]) + tuple(blocks)
        return (if_only, stmt[1], blocks[0])
    if not prefix:
        raise SyntaxError("A macro block ({body}...) is spliced inside a for "
                          "or if block of its template")
    if prefix == "body_" and stmt[0].startswith("loop_"):
        return as_body(stmt)
    return stmt


def as_body(stmt: tuple) -> tuple:
    """The function loop body statement ``stmt`` (the caller's block of a
    macro) written as a function body statement, where a template splices
    it outside its loops.

    Parameters
    ----------
    stmt : tuple
        Function loop body statement (``loop_assign``,
        ``loop_if``, ...).

    Examples
    --------
    >>> from physika.utils.macro_utils import as_body
    >>> as_body(("loop_if", ("cond_gt", ("var", "x"), ("num", 0)),
    ...          [("loop_assign", "x", ("num", 0))]))
    ('body_if', ('cond_gt', ('var', 'x'), ('num', 0)), [('body_assign', 'x', ('num', 0))])
    """  # noqa: E501
    tag = "body_" + stmt[0][len("loop_"):]
    if tag not in BODY_TAGS:
        raise SyntaxError(f"'{stmt[0]}' can't be spliced outside a loop of "
                          "the macro's template")
    if tag in ("body_if", "body_if_else"):
        return (tag, stmt[1]) + tuple([as_body(s) for s in b]
                                      for b in stmt[2:])
    return (tag, ) + stmt[1:]


def unbound_words(node: Any) -> list[str]:
    """Words alone on a line when no macro have a meaning.

    Parameters
    ----------
    node : Any
        AST node, list or dict to search.

    Examples
    --------
    >>> from physika.utils.macro_utils import unbound_words
    >>> unbound_words([("for_loop_range", "k", ("num", 0), ("num", 3),
    ...                 [("for_word", "break")], 1)])
    ['break']
    """
    return [n[1] for n in subnodes(node) if n[0] == "for_word"]


class MacroExpander:
    """Hygienic expansion of macro uses to be added in a unified AST.

    Parameters
    ----------
    macros : dict[str, dict]
        Macros of the program, identified in a dictionary with name
        as key.
    taken : set[str]
        Names in use in the program, fresh names are added
        to it.

    Examples
    --------
    >>> from physika.utils.macro_utils import MacroExpander
    >>> square = {"params": ["x"],
    ...         "template": ("mul", ("hole", "x"), ("hole", "x"))}
    >>> ex = MacroExpander({"square": square}, set())
    >>> ex.expand_stmts([("expr", ("call", "square", [("call", "f", [])]), 3)])
    [('assign', 'x_1', ('call', 'f', []), 3), ('expr', ('mul', ('var', 'x_1'), ('var', 'x_1')), 3)]
    """  # noqa: E501

    def __init__(self, macros: dict[str, dict], taken: set[str]):
        self.macros = macros
        self.taken = taken
        self.aliases: dict[str, str] = {}  # template name -> global alias
        self.macro_aliases: dict[str, dict[str, str]] = {}

    def expand(self,
               node: Any,
               hoist: Optional[list] = None,
               bound: frozenset = frozenset(),
               depth: int = 0) -> Any:
        """Expand every macro use in ``node``.

        Parameters
        ----------
        node : Any
            AST node or list to expand.
        hoist : list, optional
            Where arguments used more than once are
            ``(name, value)``, assigned before the statement; ``None``
            where nothing can be hoisted (a loop or a branch).
        bound : frozenset, default frozenset()
            Names bound by enclosing ``for`` expressions.
        depth : int, default 0
            Expansion depth, stopped at ``MAX_EXPANSION_DEPTH``.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> square = {"params": ["x"],
        ...           "template": ("mul", ("hole", "x"), ("hole", "x"))}
        >>> ex = MacroExpander({"square": square}, set())
        >>> ex.expand(("add", ("call", "square", [("var", "a")]), ("num", 1.0)))
        ('add', ('mul', ('var', 'a'), ('var', 'a')), ('num', 1.0))
        >>> hoist = []
        >>> ex.expand(("call", "square", [("call", "f", [])]), hoist)
        ('mul', ('var', 'x_1'), ('var', 'x_1'))
        >>> hoist
        [('x_1', ('call', 'f', []))]
        """  # noqa: E501
        if isinstance(node, list):
            if node and all(stmt_tag(n) for n in node):
                # case all tag nodes are stmts
                return self.expand_stmts(node, depth)
            # recursively checks node by node
            return [self.expand(n, hoist, bound, depth) for n in node]
        # invalid AST node or macro hole
        if not isinstance(node, tuple) or not node or node[0] in OPAQUE:
            return node
        # case of function call indise macros
        if len(node) == 3 and node[0] == "call" and node[1] in self.macros:
            if any(
                    isinstance(r["template"], list)
                    for r in macro_rules(self.macros[node[1]])):
                raise SyntaxError(f"Macro '{node[1]}' expands to statements, "
                                  "use it on its own line")
            return self.expand_func_call(node, hoist, bound, depth)
        # binder case for example bound variables in a for loop.
        # expand each inner with k var plus outer bound vars
        if node[0] in BINDERS and isinstance(node[1], str):
            inner = bound | {node[1]}
            node = tuple(self.expand(n, None, inner, depth) for n in node)
        else:
            # nothing is hoisted out of a conditional branch, it runs
            # only when its condition holds
            skip = CONDITIONAL.get(node[0], ())
            node = tuple(
                self.expand(n, None if i in skip else hoist, bound, depth)
                for i, n in enumerate(node))
        # A hole filled with a variable as a name
        if node[0] in NAMED and isinstance(node[1], tuple) and \
                node[1][0] == "var":
            # build expected structure for filled named hole
            # example ("call", "f", args)
            return (node[0], node[1][1]) + node[2:]
        return node

    def expand_func_call(self, node: tuple, hoist: Optional[list],
                         bound: frozenset, depth: int) -> Any:
        """Expand one macro use ``("call", macro, args)``, recursively,
        until the result has no macro calls left.

        Parameters
        ----------
        node : tuple
            Macro use ``("call", name, args)``.
        hoist : list, optional
            Where repeated arguments are hoisted, as in
            ``expand``.
        bound : frozenset
            Names bound by enclosing ``for`` expressions.
        depth : int
            Current expansion depth.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> square = {"params": ["x"],
        ...           "template": ("mul", ("hole", "x"), ("hole", "x"))}
        >>> ex = MacroExpander({"square": square}, set())
        >>> ex.expand_func_call(("call", "square", [("var", "a")]), None,
        ...                     frozenset(), 0)
        ('mul', ('var', 'a'), ('var', 'a'))
        """
        return self.expand(
            self.instantiate(node[1], node[2], hoist, bound, depth), hoist,
            bound, depth + 1)

    def instantiate(self,
                    name: str,
                    args: list,
                    hoist: Optional[list],
                    bound: frozenset,
                    depth: int,
                    prefix: str = "for_") -> Any:
        """Template of the macro ``name`` with its holes filled by ``args``,
        repeated arguments appended to ``hoist``; a block argument is made
        of statements with ``prefix``.

        Parameters
        ----------
        name : str
            Macro name.
        args : list
            Arguments to be used. A block argument is a statement
            list.
        hoist : list, optional
            Where repeated arguments are hoisted, as in
            ``expand``.
        bound : frozenset
            Names bound by enclosing ``for`` expressions.
        depth : int
            Current expansion depth.
        prefix : str, default "for_"
            Prefix of the block argument's statements.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> square = {"params": ["x"],
        ...           "template": ("mul", ("hole", "x"), ("hole", "x"))}
        >>> ex = MacroExpander({"square": square}, set())
        >>> ex.instantiate("square", [("var", "a")], None, frozenset(), 0)
        ('mul', ('var', 'a'), ('var', 'a'))
        """  # noqa: E501
        if depth >= MAX_EXPANSION_DEPTH:
            raise RecursionError(f"Macro '{name}' did not stop expanding "
                                 f"after {MAX_EXPANSION_DEPTH} steps")
        macro = select_rule(name, self.macros[name], len(args))
        # a {m}... hole takes the arguments after the named ones
        rest_args = args[len(macro["params"]):]
        args = args[:len(macro["params"])]
        # hygiene: names the template binds are fresh, so they can't
        # capture the caller's variables
        template = rename_binders(macro["template"], self.taken)
        # maps of older names to new names in macro calls
        aliases = {**self.macro_aliases.get(name, {}), **self.aliases}
        for old, new in aliases.items():
            template = rename(template, old, new)
        # an argument used in a template loop is evaluated on every
        # iteration, nothing in it is hoisted out of the loop
        looped = looped_holes(template)
        # expand each argument
        args = [
            self.expand(a, None if param in looped else hoist, bound, depth)
            for param, a in zip(macro["params"], args)
        ]
        # meanings the template gives words in the caller's block (break:)
        meanings = {}
        if isinstance(template, list):
            meanings = {
                stmt[1]: escape_meaning(stmt[1], stmt[2])
                for stmt in template if stmt[0] == "macro_param"
            }
            template = [s for s in template if s[0] != "macro_param"]
        uses = count_holes(template, {})
        named = named_holes(template, set())
        assigned = assigned_holes(template)
        bindings: dict[str, Any] = {}
        for param, arg in zip(macro["params"], args):
            if isinstance(arg, list):
                # the caller's block
                for word, (flag, value) in meanings.items():
                    arg = escape_word(arg, word, flag, value, prefix)
                bindings[param] = arg
                continue
            # an assigned hole must name the caller's variable, a hoisted
            # copy would be assigned instead
            if param in assigned and arg[0] != "var":
                raise SyntaxError(f"Macro '{name}' assigns to {{{param}}}, "
                                  "pass a variable here")
            repeated = uses.get(param, 0) > 1 and arg[0] not in TRIVIAL
            unnamed = param in named and arg[0] != "var"
            # hoist args used more than once
            if (repeated or unnamed) and hoist is not None and \
                    param not in looped:
                tmp = fresh_name(param, self.taken)
                hoist.append((tmp, arg))
                arg = ("var", tmp)
            elif unnamed:
                raise SyntaxError(
                    f"Macro '{name}' uses {{{param}}} as a name, pass a "
                    "variable here")
            # maps each param to its final arg
            bindings[param] = arg
        if macro.get("rest") is not None:
            # spliced into a call of the template, expanded there
            bindings[macro["rest"]] = ("rest_args", rest_args)

        # build the expanded node with {param} holes replaces byfinal
        # args as referenced in bindings
        return fill_holes(template, bindings)

    def expand_stmt_call(self, stmt: tuple, depth: int) -> list:
        """
        Expand a statement macro used on its own line (``swap(a, b)``),
        or with a block (``while x < 3.0:``), into its template's
        statements, written in the kind of ``stmt``.

        Parameters
        ----------
        stmt : tuple
            Macro statement or a block
            use (``macro_block``, ``body_macro_block``.
        depth : int
            Current expansion depth.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> swap = {"params": ["x", "y"], "template": [
        ...     ("macro_decl", "t", "ℝ", ("hole", "x")),
        ...     ("macro_assign", ("hole", "x"), ("hole", "y")),
        ...     ("macro_assign", ("hole", "y"), ("var", "t"))]}
        >>> ex = MacroExpander({"swap": swap}, {"a", "b"})
        >>> ex.expand_stmt_call(("body_call", "swap",
        ...                      [("var", "a"), ("var", "b")]), 0)
        [('body_decl', 't_1', 'ℝ', ('var', 'a')), ('body_assign', 'a', ('var', 'b')), ('body_assign', 'b', ('var', 't_1'))]
        """  # noqa: E501
        if stmt[0] in BLOCK_USES:
            name, args = stmt[1], stmt[2]
        else:
            use = macro_stmt_use(stmt, self.macros)
            assert use is not None, "only called on a macro statement"
            name, args = use
        hoist: list = []
        # a block in a function is a function loop body
        prefix = "for_" if stmt_prefix(stmt) in ("", "for_") else "loop_"
        body = [
            realize(t,
                    stmt) for t in self.instantiate(name, args, hoist,
                                                    frozenset(), depth, prefix)
        ]
        return [make_assign(n, v, stmt)
                for n, v in hoist] + self.expand_stmts(body, depth + 1)

    def expand_stmts(self, stmts: list, depth: int = 0) -> list:
        """Expand a statement list, assigning hoisted arguments first.

        Parameters
        ----------
        stmts : list
            Statements to expand.
        depth : int, default 0
            Current expansion depth.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> loop = {"params": ["body"], "template": [
        ...     ("macro_decl", "on", "ℝ", ("num", 1.0)),
        ...     ("macro_for", "k", ("num", 3),
        ...      [("macro_if", ("cond_gt", ("var", "on"), ("num", 0.0)),
        ...        [("macro_splice", "body")], [])]),
        ...     ("macro_param", "break",
        ...      [("macro_assign", "on", ("num", 0.0))])]}
        >>> ex = MacroExpander({"loop": loop}, set())
        >>> body = [("for_assign", "y", ("num", 1.0)), ("for_word", "break")]
        >>> ex.expand_stmts([("macro_block", "loop", [body], 4)])
        [('decl', 'on_1', 'ℝ', ('num', 1.0), 4), ('for_loop_range', 'k_1', ('num', 0), ('num', 3), [('for_if', ('cond_gt', ('var', 'on_1'), ('num', 0.0)), [('for_assign', 'y', ('num', 1.0)), ('for_assign', 'on_1', ('num', 0.0))])], 4)]
        """  # noqa: E501
        out = []
        for stmt in stmts:
            if stmt[0] in BLOCK_USES or macro_stmt_use(stmt, self.macros):
                out.extend(self.expand_stmt_call(stmt, depth))
                continue
            hoist: list = []
            new = self.expand(stmt, hoist, frozenset(), depth)
            # hoist is updated in place by expand_function_call if present
            out.extend(make_assign(n, v, stmt) for n, v in hoist)
            out.append(new)
        return out

    def uses_macros(self, node: Any) -> bool:
        """Whether ``node`` calls any macro.

        Parameters
        ----------
        node : Any
            AST node, list or dict.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> square = {"params": ["x"],
        ...           "template": ("mul", ("hole", "x"), ("hole", "x"))}
        >>> ex = MacroExpander({"square": square}, set())
        >>> ex.uses_macros(("call", "square", [("var", "a")]))
        True
        >>> ex.uses_macros(("var", "a"))
        False
        """
        return bool(all_names(node, set()) & set(self.macros))

    def expand_function(self, func_def: dict, refs: set[str]) -> dict:
        """Expand a function or method, renaming locals that would shadow
        the names in ``refs`` that macro templates refer to.

        Parameters
        ----------
        func_def : dict
            Function or method definition.
        refs : set[str]
            Names macro templates refer to, which locals must
            not shadow.

        Examples
        --------
        >>> from physika.utils.macro_utils import MacroExpander
        >>> square = {"params": ["x"],
        ...           "template": ("mul", ("hole", "x"), ("hole", "x"))}
        >>> ex = MacroExpander({"square": square}, set())
        >>> f = {"params": [("y", "ℝ")], "statements": [],
        ...      "body": ("call", "square", [("call", "g", [("var", "y")])])}
        >>> ex.expand_function(f, set())
        {'params': [('y', 'ℝ')], 'statements': [('body_assign', 'x_1', ('call', 'g', [('var', 'y')]))], 'body': ('mul', ('var', 'x_1'), ('var', 'x_1'))}
        """  # noqa: E501
        if not self.uses_macros(func_def):
            return func_def
        # reanme locals to preserve hygiene
        for local in sorted(local_names(func_def) & refs):
            func_def = rename(func_def, local, fresh_name(local, self.taken))
        out = {}
        hoist: Optional[list] = [] if "statements" in func_def else None
        for key, value in func_def.items():
            if key == "body": 
                out[key] = self.expand(value, hoist)
            elif key in ("statements", "init_stmts", "loop_body"):
                out[key] = self.expand_stmts(value)
            else:
                out[key] = value
        if hoist:
            out["statements"] = out["statements"] + [("body_assign", n, v)
                                                     for n, v in hoist]
        return out


def check_closed(name: str, before: dict, after: dict,
                 top_vars: set[str]) -> None:
    """Raise when macro expansion made the function ``before`` (expanded
    to ``after``) read a top level variable.

    Parameters
    ----------
    name : str
        Function name, for the error message.
    before : dict
        Function definition before expansion.
    after : dict
        Function definition after expansion.
    top_vars : set[str]
        Top level variables of the program.

    Examples
    --------
    >>> from physika.utils.macro_utils import check_closed
    >>> f = {"params": [("y", "ℝ")], "body": ("call", "addg", [])}
    >>> g = {"params": [("y", "ℝ")], "body": ("add", ("var", "y"),
    ...                                        ("var", "g"))}
    >>> # check_closed("f", f, g, {"g"}) should raise SyntaxError
    """  # noqa: E501
    added = free_names(list(after.values())) - free_names(list(
        before.values())) - local_names(after)
    leaked = sorted(added & top_vars)
    if leaked:
        raise SyntaxError(
            f"Function '{name}' uses a macro whose template refers to the "
            f"top level variable '{leaked[0]}'")


def check_words(unified: dict[str, Any]) -> None:
    """Raise for a word alone on a line outside every macro
    giving it a meaning, like a Racket syntax parameter's default.

    Parameters
    ----------
    unified : dict[str, Any]
        Expanded unified AST.
    """
    words = unbound_words(unified["program"]) + unbound_words(
        unified["functions"]) + unbound_words(unified["classes"])
    if words:
        raise SyntaxError(f"'{words[0]}' is used outside a macro")


def rebind_top_level(program: list, refs: set[str], module: set[str],
                     ex: "MacroExpander") -> list:
    """
    Keep a template's references to top level names like Racket's lexical
    scope.

    Parameters
    ----------
    program : list
        Top level statements, ``syntax_def`` markers where
        macros are defined.
    refs : set[str]
        Names macro templates refer to.
    module : set[str]
        Functions, classes and macros of the program.
    ex : MacroExpander
        Expander, whose ``taken`` names and
        ``macro_aliases`` are updated.

    Examples
    --------
    >>> from physika.utils.macro_utils import rebind_top_level, MacroExpander
    >>> ex = MacroExpander({}, set())
    >>> program = [("decl", "x", "ℝ", ("num", 1.0), 1),
    ...            ("syntax_def", "m"),
    ...            ("decl", "x", "ℝ", ("num", 2.0), 3)]
    >>> [s[1] for s in rebind_top_level(program, {"x"}, set(), ex)]
    ['x', 'm', 'x_1']
    >>> ex.macro_aliases
    {}
    """
    for var in sorted(refs):
        defined_at = {
            stmt[1]: k
            for k, stmt in enumerate(program) if stmt[0] == "syntax_def"
        }
        nested = {
            k: found
            for k, stmt in enumerate(program)
            if (found := nested_decl(stmt, var)) is not None
        }
        decls = [
            k for k, stmt in enumerate(program)
            if var in declared_names(stmt) or k in nested
        ]
        if not decls:
            continue
        if var in module:
            # every variable binding shadows the module level name
            starts = decls
        else:
            starts = [
                k for k in decls[1:]
                if program[k][0] in NEW_BINDINGS or k in nested
            ]
        current, segments, shift = var, [], 0
        for k in starts:
            new = fresh_name(var, ex.taken)
            at = k + shift
            if program[at][0] in ("for_loop_range", "for_loop") and \
                    program[at][1] == current and k not in nested:
                # a loop variable is bound in its loop only
                loop = rename(program[at], current, new)
                program = program[:at] + [loop] + program[at + 1:]
                continue
            init = []
            if var not in module and k in nested and \
                    nested[k][0] in ("for_decl", "loop_decl", "decl"):
                # a declaration in a for body: the new binding starts
                # at the loop, holding the old value until the body
                # declares it, so the first iteration reads the same
                lineno = program[at][-1]
                init = [
                    make_decl(new, nested[k][2], ("var", current),
                              ("decl", lineno))
                ]
                shift += 1
            program = program[:at] + init + rename(program[at:], current, new)
            current = new
            segments.append((k, new))
        if var in module:
            continue
        for macro_name, at in defined_at.items():
            seen = [new for k, new in segments if k < at]
            if seen:
                # redeclared after the macro's definition: the template
                # keeps the binding it saw (assignments are set!)
                ex.macro_aliases.setdefault(macro_name, {})[var] = seen[-1]
    return program


def expand_macros(unified: dict[str, Any], macros: dict[str, dict]) -> None:
    """
    Expand macro uses in the functions, classes and program.

    Parameters
    ----------
    unified : dict[str, Any]
        Unified AST (``functions``, ``classes``,
        ``program``), updated in place.
    macros : dict[str, dict]
        Macros of the program, by name.

    Examples
    --------
    >>> from physika.utils.macro_utils import expand_macros
    >>> ident = {"params": ["x"], "template": ("hole", "x")}
    >>> unified = {"functions": {}, "classes": {},
    ...            "program": [("expr", ("call", "ident", [("num", 3.0)]), 1)]}
    >>> expand_macros(unified, {"ident": ident})
    >>> unified["program"]
    [('expr', ('num', 3.0), 1)]
    """
    if not macros:
        check_words(unified)
        return
    ex = MacroExpander(macros,
                       all_names(unified, set()) | all_names(macros, set()))
    # Locals must not shadow template references or macros themselves
    refs: set[str] = set(macros)
    for macro in macros.values():
        for rule in macro_rules(macro):
            refs |= free_names(rule["template"]) - set(
                template_locals(rule["template"]))
    module = set(unified["functions"]) | set(unified["classes"]) | set(macros)
    top_vars = {
        n
        for stmt in unified["program"]
        for n in declared_names(stmt)
    } - module
    functions = {}
    for name, func_def in unified["functions"].items():
        functions[name] = ex.expand_function(func_def, refs)
        check_closed(name, func_def, functions[name], top_vars)

    classes = {}
    for name, class_def in unified["classes"].items():
        members = {p[0] for p in class_def.get("class_params") or []}
        members |= {f[0] for f in class_def.get("fields") or []}
        if not ex.uses_macros(class_def["methods"]):
            members = set()
        for member in sorted(members & refs):
            if member not in functions:
                raise SyntaxError(
                    f"Class '{name}' has a member '{member}' that a macro "
                    "template refers to, rename the member")
            alias = fresh_name(member, ex.taken)
            functions[alias] = functions[member]
            ex.aliases[member] = alias
        classes[name] = dict(class_def)
        classes[name]["methods"] = [
            ex.expand_function(m, refs) for m in class_def["methods"]
        ]
        for m, expanded in zip(class_def["methods"], classes[name]["methods"]):
            check_closed(f"{name}.{m.get('name', '')}", m, expanded, top_vars)
        ex.aliases = {}

    module = set(functions) | set(classes) | set(macros)
    program = unified["program"]
    if ex.uses_macros(program):
        program = rebind_top_level(program, refs, module, ex)
    program = [stmt for stmt in program if stmt[0] != "syntax_def"]
    unified["functions"] = functions
    unified["classes"] = classes
    unified["program"] = ex.expand_stmts(program)
    check_words(unified)
