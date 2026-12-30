from typing import Any
import unicodedata

POWERS = {
    "²": ("_sq", 2),
}

# same as SUB (lexer.py) but as list of numbers
_SUB_CODEPOINTS = [
    *range(0x2080, 0x208A), *range(0x2090, 0x209D), *range(0x1D62, 0x1D66),
    0x2C7C
]

_MANGLE = {
    "\u2202": "partial_",
    "\u2044": "_over_",
    **{
        char: suffix
        for char, (suffix, _) in POWERS.items()
    },
    **{
        chr(c): "_" + unicodedata.normalize("NFKC", chr(c))
        for c in _SUB_CODEPOINTS
    },
}


def mangle_identifier(name: str) -> str:
    """
    Replace characters that Python identifiers cannot contain with ASCII
    equivalents.

    Parameters
    ----------
    name : str
        The identifier text as matched by the lexer
        (e.g. ``"∂𝘓⁄∂x"``).

    Returns
    -------
    str
        The identifier with every character found in ``_MANGLE`` replaced
        by its mapped string (e.g. ``"partial_𝘓_over_partial_x"``).

    Examples
    --------
    >>> mangle_identifier("∂x")
    'partial_x'
    >>> mangle_identifier("x²")
    'x_sq'
    >>> mangle_identifier("∂𝘓⁄∂x")
    'partial_𝘓_over_partial_x'
    >>> mangle_identifier("alpha")
    'alpha'
    """
    return "".join(_MANGLE.get(ch, ch) for ch in name)


def resolve_powers(node: Any, declared: set[str]) -> Any:
    """
    Resolve mangled superscript identifiers into power expressions.

    We use `mangle_identifier` function to mangle the expression, for example
    `x²` gets converted into `x_sq` in generated pytorch code, but
    `mangle_identifier` mangles both declarations and expression.
    `resolve_powers` converts mangled name back to expression so that
    physika can evaluate `x²`.

    so if `x` exists and `x_sq` then it converts `x_sq` into actual
    `x²` expression.

    Parameters
    ----------
    node : Any
        The AST node.
    declared : set[str]
        declared variable names.

    Returns
    -------
    Any
        AST with mangled power identifiers replaced by power
        expressions when their base identifier is declared.

    Examples
    --------
    >>> from physika.utils.lexer_utils import resolve_powers
    >>> resolve_powers(("var", "r_sq"), {"r"})
    ('pow', ('var', 'r'), ('num', 2.0))
    >>> resolve_powers(("var", "r_sq"), {"r", "r_sq"})
    ('var', 'r_sq')
    >>> resolve_powers(("var", "r"), {"r"})
    ('var', 'r')
    """

    if isinstance(node, list):
        return [resolve_powers(n, declared) for n in node]
    if not isinstance(node, tuple) or not node:
        return node

    if node[0] == "var":
        name = node[1]
        for suffix, exponent in POWERS.values():
            base = name.removesuffix(suffix)
            if base != name and name not in declared and base in declared:
                # match the node your parser builds for `r**2`
                return ("pow", ("var", base), ("num", float(exponent)))
        return node

    # `field_access` is used in classes.
    if node[0] == "field_access":
        obj, name = node[1], node[2]
        if obj == ("var", "this"):
            for suffix, exponent in POWERS.values():
                base = name.removesuffix(suffix)
                if base != name and name not in declared and base in declared:
                    return (
                        "pow",
                        ("field_access", obj, base),
                        ("num", float(exponent)),
                    )

    return tuple(resolve_powers(n, declared) for n in node)


def resolve_superscript_names(unified_ast: dict) -> dict:
    """
    Resolve mangled superscript identifiers throughout a program.

    Applies `resolve_powers` in AST, it also keeps track of declared
    variable names so that it doesn't mistakenly interpret actual
    variable as power.

    For example,
    ```
    r = 2.0
    r_sq = 10.0
    result = r_sq
    ```
    Here `r_sq` is actual variable so it remains unchanged.

    Parameters
    ----------
    unified_ast : dict
        The unified AST containing the program, functions, and classes.

    Returns
    -------
    dict
        The unified AST with resolvable superscript identifiers converted
        into power expressions.

    Examples
    --------
    >>> from physika.utils.lexer_utils import resolve_superscript_names
    >>> resolve_superscript_names({
    ...     "program": [
    ...         ("decl", "r", ("num", 2.0)),
    ...         ("assign", "square", ("var", "r_sq"))
    ...     ],
    ...     "functions": {},
    ...     "classes": {}
    ... })
    {'program': [('decl', 'r', ('num', 2.0)), ('assign', 'square', ('pow', ('var', 'r'), ('num', 2.0)))], 'functions': {}, 'classes': {}}
    """  # noqa
    declared: set[str] = set()

    # handle top level AST
    for i, stmt in enumerate(unified_ast["program"]):
        unified_ast["program"][i] = resolve_powers(stmt, declared)

        if stmt[0] in ("decl", "assign"):
            declared.add(stmt[1])
        elif stmt[0] in (
                "stmt_tuple_unpack",
                "body_tuple_unpack",
                "loop_tuple_unpack",
        ):
            declared.update(
                item[0] if isinstance(item, (tuple, list)) else item
                for item in stmt[1])

    # handle function level AST
    for func in unified_ast["functions"].values():
        declared = {name for name, _ in func["params"]}

        for i, stmt in enumerate(func["statements"]):
            func["statements"][i] = resolve_powers(stmt, declared)

            if stmt[0] in ("body_decl", "body_assign"):
                declared.add(stmt[1])
            elif stmt[0] in ("body_tuple_unpack", "loop_tuple_unpack"):
                declared.update(
                    item[0] if isinstance(item, (tuple, list)) else item
                    for item in stmt[1])

        func["body"] = resolve_powers(func["body"], declared)

    # handle class level AST
    for cls in unified_ast["classes"].values():
        for method in cls["methods"]:
            declared = {name for name, _ in cls["class_params"]}
            declared.update(name for name, _ in method["params"])

            for i, stmt in enumerate(method["statements"]):
                method["statements"][i] = resolve_powers(stmt, declared)

                if stmt[0] in ("body_assign", "body_decl"):
                    declared.add(stmt[1])
                elif stmt[0] in ("body_tuple_unpack", "loop_tuple_unpack"):
                    declared.update(
                        item[0] if isinstance(item, (tuple, list)) else item
                        for item in stmt[1])

            method["body"] = resolve_powers(method["body"], declared)
    return unified_ast
