from __future__ import annotations

import re
from typing import Any, Callable, Collection, Literal, Union, cast, Optional
from physika.utils.print_utils import print_unified_ast
from physika.elf import REGISTRY
from physika.units import infer_unit, unit_to_str, UnitError
# AST TYPE DEFINITIONS
# The parser produces a tree of tagged tuples.  Every non-leaf node is a
# tuple whose first element is a string (tag) and whose remaining elements are
# other nodes, lists of nodes, or scalar leaves.
#
# The type aliases below make the tag vocabulary explicit so that mypy
# can flag typos, missing branches, and wrong argument types.

# Tag literals (every valid first element of an AST tuple)
ExprTag = Literal[
    "add",
    "sub",
    "mul",
    "div",
    "mod",
    "pow",
    "matmul",  # binary arithmetic
    "neg",  # unary arithmetic
    "num",
    "var",  # literals / references
    "string",
    "equation_string",  # string literals
    "array",  # [elem, ...]
    "index",
    "slice",  # arr[i], arr[a:b]
    "call",
    "call_index",  # f(x), f(x)[i]
    "imaginary",  # complex unit  i
]

StmtTag = Literal[
    "decl",  # x : R = expr          -> (tag, name, type, expr, lineno)
    "assign",  # x = expr              -> (tag, name, expr, lineno)
    "expr",  # expr                  -> (tag, expr, lineno)
    "func_def",  # def f(...)            -> (tag, name)
    "class_def",  # class C(...)          -> (tag, name)
    "for_loop",  # for i: ...          -> (tag, var, [body], [arrays], lineno)
    "for_loop_range",  # for i: ℕ(n) / ℕ(s,e): -> (tag, var, start, end,
    #                                                 [body], lineno)
]

BodyStmtTag = Literal[
    "body_assign",  # x = expr          inside function body
    "body_decl",  # x : T = expr      inside function body
    "body_tuple_unpack",  # a, b = expr       inside function body
    "body_for",  # for k: ...        for-loop inside function body
    "body_zeros_decl",  # C : ℝ[n,o]        type annotation for an accumulation
    #                                           target
    "body_for_map",
    "body_for_accum",  # for i j k: ...    accumulation loop. emits
    #                                          torch.stack
    #                                          per target
    "loop_assign",  # x = expr          inside for-loop body
    "loop_pluseq",  # x += expr         inside for-loop body
    "loop_index_pluseq",  # C[i,...] += expr  nD accumulation inside for-loop
    #                                             body
    "for_assign",  # x = expr          program-level for body
    "for_pluseq",  # x += expr         program-level for body
    "for_call",  # f(x)              program-level for body
]

TypeTag = Literal[
    "func_type",  # R -> R                -> (tag, input_type, output_type)
    "tangent",  # T_x M                -> (tag, point_id, manifold_type)
    "tensor",  # R[3,3]               -> (tag, [(dim, variance), ...])
]

ASTTag = Union[ExprTag, StmtTag, BodyStmtTag, TypeTag]

# Composite node type
ASTNode = Union[
    tuple[Any, ...],  # tagged nodes: ("add", left, right), ("num", 1.0), ...
    list["ASTNode"],  # child sequences: function args, loop bodies, ...
    str,  # identifiers, string literal values
    int,  # integer values (line numbers, dimension sizes)
    float,  # numeric literal values
    None,  # empty / no-op placeholder
]


def ast_uses_solve(node: ASTNode) -> bool:
    """Check whether an AST subtree contains a call to ``solve``.

    Recursively walks *node* looking for ``("call", "solve", ...)``.

    Parameters
    ----------
    node : ASTNode
        A tagged tuple, list, or scalar leaf of an AST.

    Returns
    -------
    bool
        ``True`` if a ``("call", "solve", ...)`` node exists anywhere
        in the subtree, ``False`` otherwise.

    Examples
    --------
    >>> from physika.utils.ast_utils import ast_uses_solve
    >>> ast_uses_solve(("call", "solve", [("var", "eq1"), ("var", "eq2")]))
    True
    >>> ast_uses_solve(("add", ("num", 1.0), ("var", "x")))
    False
    """
    if not isinstance(node, (tuple, list)):
        return False
    if isinstance(node, tuple) and len(node) >= 2:
        if node[0] == "call" and node[1] == "solve":
            return True
        return any(
            ast_uses_solve(child) for child in node[1:]
            if isinstance(child, (tuple, list)))
    if isinstance(node, list):
        return any(ast_uses_solve(item) for item in node)
    return False


def ast_uses_func(node: ASTNode, func_name: str) -> bool:
    """Check whether an AST subtree contains a call to *func_name*.

    Recursively walks *node* looking for both ``("call", func_name, ...)``
    and ``("call_index", func_name, ..., idx)`` nodes.  Used during calling of
    ``from_ast_to_torch`` to decide which runtime helpers need to be imported.

    Parameters
    ----------
    node : ASTNode
        A tagged tuple, list, or scalar leaf of an AST.
    func_name : str
        The function identifier to search for (e.g. ``"train"``,
        ``"grad"``, ``"simulate"``).

    Returns
    -------
    bool
        ``True`` if a matching call node exists anywhere in the
        subtree, ``False`` otherwise.

    Examples
    --------
    >>> from physika.utils.ast_utils import ast_uses_func
    >>> ast_uses_func(("call", "train", [("var", "model")]), "train")
    True
    >>> ast_uses_func(("call_index", "grad", [("var", "H")], ("num", 0.0)), "grad")  # noqa: E501
    True
    >>> ast_uses_func(("add", ("num", 1.0), ("num", 2.0)), "train")
    False
    """
    if not isinstance(node, (tuple, list)):
        return False
    if isinstance(node, tuple) and len(node) >= 2:
        if node[0] == "call" and node[1] == func_name:
            return True
        if node[0] == "call_index" and node[1] == func_name:
            return True
        return any(
            ast_uses_func(child, func_name) for child in node[1:]
            if isinstance(child, (tuple, list)))
    if isinstance(node, list):
        return any(ast_uses_func(item, func_name) for item in node)
    return False


def ast_uses_sympy(node: ASTNode) -> bool:
    """Check whether an AST subtree contains a Symbol or Function declaration.

    Recursively walks *node* looking for ``("symbol_decl", ...)``` or
    ``("function_decl", ...)`` nodes, which indicate that sympy is needed
    as a backed for symbolic math

    Parameters
    ----------
    node : ASTNode
        A tagged tuple, list, or scalar leaf of an AST.

    Returns
    -------
    bool
        ``True`` if a ``("symbol_decl", ...)``` or ```("function_decl", ...)``
        node exists anywhere in the subtree, ``False`` otherwise.

    Examples
    --------
    >>> from physika.utils.ast_utils import ast_uses_sympy
    >>> ast_uses_sympy(("symbol_decl", "x"))
    True
    >>> ast_uses_sympy(("function_decl", "u"))
    True
    >>> ast_uses_sympy(("num", "1.0"))
    False
    """
    if not isinstance(node, (tuple, list)):
        return False
    if isinstance(node, tuple) and len(node) >= 1:
        if node[0] in ("symbol_decl", "symbol_decl_multi", "function_decl",
                       "function_decl_multi"):
            return True
        return any(
            ast_uses_sympy(child) for child in node[1:]
            if isinstance(child, (tuple, list)))
    if isinstance(node, list):
        return any(ast_uses_sympy(item) for item in node)
    return False


def collect_grad_targets(node: ASTNode, targets: set[str]) -> None:
    """
    Collect variable names used as differentiation targets in ``grad()`` calls.

    Recursively walks *node* looking for ``("call", "grad", [output, input])``
    patterns and extracts the second argument (the differentiation variable)
    when it is a ``("var", name)`` node.  The collected names are added to
    *targets* so that ``generate_statement`` can initialise those variables
    with ``requires_grad=True``.

    Parameters
    ----------
    node : ASTNode
        A tagged tuple, list, or scalar leaf of an AST.
    targets : set[str]
        Mutable set to add target variable names into.  Modified in
        place; not returned.

    Examples
    --------
    >>> from physika.utils.ast_utils import collect_grad_targets
    >>> targets = set()
    >>> stmt = ("expr", ("call", "grad", [("var", "H"), ("var", "t")]))
    >>> collect_grad_targets(stmt, targets)
    >>> targets
    {'t'}
    """
    if not isinstance(node, (tuple, list)):
        return
    if isinstance(node, tuple) and len(node) >= 2:
        if node[0] in ("call",
                       "call_index") and node[1] == "grad" and len(node) >= 3:
            args = node[2]
            if len(args) >= 2 and isinstance(args[1],
                                             tuple) and args[1][0] == "var":
                targets.add(args[1][1])
        for child in node[1:]:
            if isinstance(child, (tuple, list)):
                collect_grad_targets(child, targets)
    elif isinstance(node, list):
        for item in node:
            collect_grad_targets(item, targets)


def replace_class_params(code: str, class_params: list[tuple[str,
                                                             ASTNode]]) -> str:
    """
    Replace class parameter references with ``self.param`` in generated code.

    Rewrites bare parameter names inside the generated ``forward`` and
    ``loss`` method bodies.  Applies regex substitutions for three
    contexts: function calls (``f(`` -> ``self.f(``), array indexing
    (``W[`` -> ``self.W[``), and standalone references inside
    parenthesised expressions.

    Parameters
    ----------
    code : str
        The generated Python source string to transform.
    class_params : list[tuple[str, ASTNode]]
        List of ``(name, type_spec)`` pairs from the class definition.
        Only the names are used; type specs are ignored.

    Returns
    -------
    str
        A new string with class parameter names prefixed by ``self.``
        in the appropriate syntactic contexts.

    Examples
    --------
    >>> from physika.utils.ast_utils import replace_class_params
    >>> replace_class_params("(W @ x + b)", [("W", "ℝ"), ("b", "ℝ")])
    '(self.W @ x + self.b)'
    """
    for cp_name, _ in class_params:
        # Replace function calls: f(...) -> self.f(...)
        code = re.sub(rf'\b{cp_name}\(', f'self.{cp_name}(', code)
        # Replace array indexing: W[...] -> self.W[...]
        code = re.sub(rf'\b{cp_name}\[', f'self.{cp_name}[', code)
        # Replace standalone references in expressions
        code = re.sub(rf'\(({cp_name})\s', r'(self.\1 ', code)
        code = re.sub(rf'\s({cp_name})\)', r' self.\1)', code)
        code = re.sub(rf'\(({cp_name})\)', r'(self.\1)', code)
        # Catch remaining word references not already prefixed
        code = re.sub(rf'(?<!self\.)\b{cp_name}\b', f'self.{cp_name}', code)
    return code


def _is_loop_var(expr: ASTNode, var: str) -> bool:
    """Return True if `expr` represents the loop variable.

    Handles both the ``("var", name)`` form and the special
    ``("imaginary",)`` form, which is used when the loop variable is
    named ``"i"`` (since the lexer emits ``IMAGINARY`` for the token ``i``).

    Parameters
    ----------
    expr : ASTNode
        An AST expression node to test.
    var : str
        The loop variable name to match against.

    Returns
    -------
    bool
        ``True`` if *expr* refers to the loop variable *var*.

    Examples
    --------
    from physika.utils.ast_utils import _is_loop_var
    >>> _is_loop_var(("var", "k"), "k")
    True
    >>> _is_loop_var(("imaginary",), "i")
    True
    >>> _is_loop_var(("var", "j"), "k")
    False
    """
    if isinstance(expr, tuple) and expr[0] == "index_item":
        expr = expr[1]
    return ((isinstance(expr, tuple) and expr[0] == "var" and expr[1] == var)
            or (var == "i" and isinstance(expr, tuple)
                and expr[0] == "imaginary"))


def _decompose_chain(expr: ASTNode) -> tuple[str | None, list[ASTNode]]:
    """Decompose a chain-index or 1-D index node into (array_name, [idx_expr, ...]).

    Recursively walks left-associative ``("chain_index", base, idx)``
    nodes back to the underlying array name and collects all index
    expressions in order. The base case is 1-D indexing ``("index", arr, idx)``.

    Parameters
    ----------
    expr : ASTNode
        A ``("chain_index", ...)`` or ``("index", ...)`` node, or any
        other node (returns ``(None, [])`` for unrecognised shapes).

    Returns
    -------
    array_name : str or None
        The name of the array being indexed, or ``None`` if the
        expression is not a recognised index form.
    idx_exprs : list of ASTNode
        Index expressions in outermost-to-innermost order, matching the
        dimension order of the underlying array.

    Examples
    --------
    >>> from physika.utils.ast_utils import _decompose_chain
    >>> _decompose_chain(("index", "A", ("var", "i")))
    ('A', [('var', 'i')])
    >>> _decompose_chain(("chain_index", ("index", "A", ("var", "i")), ("var", "k")))  # noqa: E501
    ('A', [('var', 'i'), ('var', 'k')])
    """
    if not isinstance(expr, tuple):
        return None, []
    if expr[0] == "index":
        _, arr, idx = expr
        if isinstance(arr, str):
            return arr, [idx]
        return None, []
    if expr[0] == "chain_index":
        base_name, base_idxs = _decompose_chain(expr[1])
        return base_name, base_idxs + [expr[2]]
    return None, []


def _infer_range(var: str, expr: ASTNode, skip: str) -> str | None:
    """Walk an AST expression and return a ``shape`` string for *var*.

    Searches the expression tree for array-index nodes where *var*
    appears as a subscript, then returns the corresponding
    shape as string.  The array named *skip* is excluded from
    the search as it is the accumulation target being defined.

    Handles ``("indexN", arr, [idx, ...])``,
    ``("index", arr, idx)`` (1-D indexing), and
    ``("chain_index", ...)`` (chained bracket indexing A[i][k]).

    Parameters
    ----------
    var : str
        The loop variable whose range we want to determine.
    expr : ASTNode
        The RHS AST expression to search.
    skip : str
        Name of the tensor being accumulated into.

    Returns
    -------
    str or None
        A Python expression such as ``"A.shape[0]"`` giving the loop
        range, or ``None`` if no suitable index access was found.

    Examples
    --------
    >>> from physika.utils.ast_utils import _infer_range
    >>> rhs = ("indexN", "A", [("var", "i"), ("var", "k")])
    >>> _infer_range("i", rhs, "C")
    'A.shape[0]'
    >>> _infer_range("k", rhs, "C")
    'A.shape[1]'
    """
    if not isinstance(expr, tuple):
        return None
    op = expr[0]
    if op == "indexN":
        arr = expr[1]
        if arr != skip:
            for dim, ie in enumerate(expr[2]):
                if _is_loop_var(ie, var):
                    return f"{arr}.shape[{dim}]"
    elif op == "index":
        _, arr, ie = expr
        if isinstance(arr, str) and arr != skip:
            if _is_loop_var(ie, var):
                return f"{arr}.shape[0]"
    elif op == "chain_index":
        base_name, idx_exprs = _decompose_chain(expr)
        if base_name and base_name != skip:
            for dim, ie in enumerate(idx_exprs):
                if _is_loop_var(ie, var):
                    return f"{base_name}.shape[{dim}]"
    for child in expr[1:]:
        if isinstance(child, tuple):
            r = _infer_range(var, child, skip)
            if r is not None:
                return r
    return None


def _lhs_var_name(expr: ASTNode) -> str | None:
    """Extract the loop-variable name from an LHS index expression.

    Used to classify which loop variables appear as output dimensions
    (LHS indices of ``T[i, j]``).

    Parameters
    ----------
    expr : ASTNode
        An index expression from the LHS of a ``loop_index_pluseq``
        node.

    Returns
    -------
    str or None
        The variable name, or
        ``None`` if the expression is not a plain variable reference.

    Examples
    --------
    >>> from physika.utils.ast_utils import _lhs_var_name
    >>> _lhs_var_name(("var", "j"))
    'j'
    >>> _lhs_var_name(("imaginary",))
    'i'
    >>> _lhs_var_name(("num", 0.0))
    """
    if isinstance(expr, tuple) and expr[0] == "index_item":
        expr = expr[1]
    if isinstance(expr, tuple) and expr[0] == "var":
        return expr[1]
    if isinstance(expr, tuple) and expr[0] == "imaginary":
        return "i"
    return None


def _has_complex(node: ASTNode) -> bool:
    """
    Recursively determine whether an AST subtree contains a complex literal.

    Parameters
    ----------
    node : ASTNode
        AST subtree.

    Returns
    -------
    bool
        True if subtree contains complex number else False.

    Examples
    --------
    >>> from physika.utils.ast_utils import _has_complex
    >>> _has_complex(("array", [("num", 1), ("num", 5)]))
    False
    >>> _has_complex(("array", [("complex", 3j), ("complex", 2j)]))
    True
    >>> _has_complex(("array", [('add', ('num', 1), ('complex', 3j,),), ('add', ('num', 2), ('complex', 5j,),)]))  # noqa
    True
    """
    if (isinstance(node, tuple) and len(node) >= 2 and node[0] == "complex"
            and isinstance(node[1], complex)):
        return True
    # recursively traverse tuples/lists (nested arrays)
    if isinstance(node, (tuple, list)):
        return any(_has_complex(child) for child in node)
    return False


def ast_to_torch_expr(node: ASTNode,
                      indent: int = 0,
                      current_loop_var: str | set[str] | None = None,
                      type_info: Optional[str] = None) -> str:
    """Convert an AST expression node to a PyTorch source code string.

    Recursively translates a Physika AST subtree into a valid
    Python/PyTorch expression string.  Handles arithmetic operators,
    array construction, indexing, slicing, function calls (mapping
    builtins like ``sin`` to ``torch.sin``), and complex numbers.

    This is the core of the string-codegen path used by
    ``generate_function``, and
    ``generate_statement``.

    Parameters
    ----------
    node : ASTNode
        AST expression node (tagged tuple) or a scalar leaf.
    indent : int, default 0
        Current indentation level.  Reserved for future use.
    current_loop_var : str or None, default None
        When set, an ``("imaginary",)`` node whose loop variable is
        ``"i"`` will emit the loop variable name instead of
        ``torch.tensor(1j)``, disambiguating the complex unit from
        the loop index.

    Returns
    -------
    str
        A torch Python expression string corresponding to the given ASTNode.

    Examples
    --------
    >>> from physika.utils.ast_utils import ast_to_torch_expr
    >>> ast_to_torch_expr(("add", ("num", 1.0), ("var", "x")))
    '(1.0 + x)'
    >>> expected = (
    ...     "torch.sin(theta if isinstance(theta, torch.Tensor) "
    ...     "else torch.tensor(float(theta)))"
    ... )
    >>> ast_to_torch_expr(("call", "sin", [("var", "theta")])) == expected
    True
    >>> ast_to_torch_expr(("array", [("num", 1.0), ("num", 2.0)]))
    'torch.tensor([1.0, 2.0], device=DEVICE)'
    """

    if not isinstance(node, tuple):
        return repr(node)
    op = node[0]
    call_fallback = None

    if op == "num":
        val = node[1]
        if isinstance(val, float) and val == int(val):
            return f"{val}"
        return repr(val)

    elif op == "complex":
        val = node[1]
        return repr(val)

    elif op == "var":
        return node[1]

    elif op == "index_item":
        return ast_to_torch_expr(node[1], indent, current_loop_var)

    elif op == "add":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} + {right})"

    elif op == "sub":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} - {right})"

    elif op == "mul":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} * {right})"

    elif op == "div":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} / {right})"

    elif op == "mod":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} % {right})"

    elif op == "matmul":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} @ {right})"

    elif op == "pow":
        left = ast_to_torch_expr(node[1], indent, current_loop_var)
        right = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"({left} ** {right})"

    elif op == "neg":
        val = ast_to_torch_expr(node[1], indent, current_loop_var)
        return f"(-{val})"

    elif op == "array" and type_info == "list":
        elements = node[1]

        # Check if any element in list contains complex number
        contains_complex = any(_has_complex(e) for e in elements)

        all_numeric = all(
            isinstance(e, tuple) and
            (e[0] == "num" or e[0] == "complex" or
             (e[0] == "neg" and isinstance(e[1], tuple) and e[1][0] == "num"))
            for e in elements)

        # Preserve list semantics for nested array literals.
        elem_strs = []
        for e in elements:
            if isinstance(e, tuple) and e[0] == "array":
                elem_strs.append(
                    ast_to_torch_expr(
                        e,
                        indent,
                        current_loop_var,
                        type_info="list",
                    ))
            else:
                elem_strs.append(
                    ast_to_torch_expr(
                        e,
                        indent,
                        current_loop_var,
                    ))

        if all_numeric:
            if contains_complex:
                return (f"torch.tensor([{', '.join(elem_strs)}], "
                        f"dtype=torch.complex64)")
            return (f"torch.tensor([{', '.join(elem_strs)}], "
                    f"device=DEVICE)")

        return f"[{', '.join(elem_strs)}]"

    elif op == "array":
        elements = node[1]
        # Check if this is a nested array (contains other arrays)
        has_nested = any(
            isinstance(e, tuple) and e[0] == "array" for e in elements)
        contains_complex = any(_has_complex(e) for e in elements)

        if has_nested:
            # For nested arrays, generate list-of-lists and wrap in
            # torch.tensor
            def array_to_list(arr_node):
                if isinstance(arr_node, tuple) and arr_node[0] == "array":
                    inner = [array_to_list(e) for e in arr_node[1]]
                    return f"[{', '.join(inner)}]"
                else:
                    return ast_to_torch_expr(arr_node, indent,
                                             current_loop_var)

            inner_lists = [array_to_list(e) for e in elements]
            if contains_complex:
                return f"torch.tensor([{', '.join(inner_lists)}], dtype=torch.complex64)"  # noqa
            return f"torch.tensor([{', '.join(inner_lists)}], device=DEVICE)"  # noqa
        else:
            all_numeric = all(
                isinstance(e, tuple) and (
                    e[0] == "num" or e[0] == "complex" or
                    (e[0] == "neg" and isinstance(e[1], tuple)
                     and e[1][0] == "num")) for e in elements)
            elem_strs = [
                ast_to_torch_expr(e, indent, current_loop_var)
                for e in elements
            ]
            if all_numeric:
                if contains_complex:
                    return f"torch.tensor([{', '.join(elem_strs)}], dtype=torch.complex64)"  # noqa
                return f"torch.tensor([{', '.join(elem_strs)}], device=DEVICE)"  # noqa
            else:
                if contains_complex:
                    wrapped = [
                        f"torch.as_tensor({s}, dtype=torch.complex64)"
                        for s in elem_strs
                    ]
                    return f"torch.stack([{', '.join(wrapped)}])"
                else:
                    # Elements may be tensors (e.g., x[1], sin(x[0]))
                    # use torch.stack
                    wrapped = [f"torch.as_tensor({s})" for s in elem_strs]
                    return f"torch.stack([{', '.join(wrapped)}])"

    elif op == "slice":
        var_name = node[1]
        start = ast_to_torch_expr(node[2], indent, current_loop_var)
        end = ast_to_torch_expr(node[3], indent, current_loop_var)
        # Convert to int if needed
        start_int = f"int({start})" if "." in start else start
        end_int = f"int({end})" if "." in end else end
        return f"{var_name}[{start_int}:{end_int}]"

    elif op == "chain_index":
        obj = ast_to_torch_expr(node[1], indent, current_loop_var)
        idx = ast_to_torch_expr(node[2], indent, current_loop_var)
        return f"{obj}[int({idx})]"

    elif op == "call":
        func_name = node[1]
        args = node[2]
        arg_strs = [
            ast_to_torch_expr(arg, indent, current_loop_var) for arg in args
        ]
        if arg_strs:
            arg = arg_strs[0]

        # Map built-in functions to PyTorch equivalents
        torch_funcs = {
            "exp": "torch.exp",
            "log": "torch.log",
            "sin": "torch.sin",
            "cos": "torch.cos",
            "sqrt": "torch.sqrt",
            "abs": "torch.abs",
            "sum": "torch.sum",
            "mean": "torch.mean",
            "real": "torch.real",
        }
        multi_arg_funcs = {
            "atan2": "torch.atan2",
            "roll": "torch.roll",
            "fft": "torch.fft.fft",
            "ifft": "torch.fft.ifft",
            "fft2": "torch.fft.fft2",
            "ifft2": "torch.fft.ifft2",
            "fftn": "torch.fft.fftn",
            "ifftn": "torch.fft.ifftn",
            "zeros": "torch.zeros",
            "rfft": "torch.fft.rfft",
            "irfft": "torch.fft.irfft",
            "gelu": "torch.nn.functional.gelu"
        }
        list_arg_funcs = {
            "concat": "torch.cat",
        }
        if func_name in torch_funcs:
            return f"{torch_funcs[func_name]}({arg} if isinstance({arg}, torch.Tensor) else torch.tensor(float({arg})))"  # noqa: E501

        elif func_name == "zeros":
            # Shape args must be ints
            return (f"torch.zeros("
                    f"{', '.join(f'int({a})' for a in arg_strs)}, "
                    f"device=DEVICE)")

        elif func_name == "reshape":
            # tensor node
            x = arg_strs[0]
            # dim node
            dim = arg_strs[1]
            return (f"torch.reshape({x}, "
                    f"({dim},) if isinstance({dim}, int) else {dim})")

        elif func_name in multi_arg_funcs:
            return f"{multi_arg_funcs[func_name]}({', '.join(arg_strs)})"

        elif func_name in list_arg_funcs:
            return f"{list_arg_funcs[func_name]}([{', '.join(arg_strs)}])"

        elif func_name == "grad":
            # grad(output, input) -> compute_grad(output, input)
            inner = args[0]
            diff_var_node = args[1]
            diff_var_name = (diff_var_node[1]
                             if isinstance(diff_var_node, tuple)
                             and diff_var_node[0] == "var" else None)

            if isinstance(inner,
                          tuple) and inner[0] == "call" and diff_var_name:
                # wrap in lambda so compute_grad evaluates on a fresh leaf
                inner_func = inner[1]
                inner_call_args = inner[2]
                lamb_var = f"_d{diff_var_name}"
                new_arg_strs = [
                    lamb_var if a == ("var", diff_var_name) else
                    ast_to_torch_expr(a, indent, current_loop_var)
                    for a in inner_call_args
                ]
                inner_call = f"{inner_func}({', '.join(new_arg_strs)})"
                return f"compute_grad(lambda {lamb_var}: {inner_call}, {arg_strs[1]})"  # noqa
            return f"compute_grad({', '.join(arg_strs)})"

        elif func_name == "sum":
            return f"torch.sum({arg} if isinstance({arg}, torch.Tensor) else torch.tensor(float({arg})))"  # noqa

        if func_name == "abs":
            return f"torch.abs({arg} if isinstance({arg}, torch.Tensor) else torch.tensor(float({arg})))"  # noqa

        elif func_name == "subs":
            # Substitution is used in mathematical expression which replace
            # all instances of something in expression with something else
            expr_code = arg_strs[0]
            sub_pairs = ", ".join(f"({arg_strs[i]}, {arg_strs[i+1]})"
                                  for i in range(1,
                                                 len(arg_strs) - 1, 2))
            return f"{expr_code}.subs([{sub_pairs}])"

        elif func_name == "diff":
            # diff is used to find derivative of expression w.r.t to variable
            if len(arg_strs) == 3:
                expr, var, order = arg_strs
                order = str(int(float(order)))
                return f"sp.diff({expr}, {var}, {order})"
            return f"sp.diff({', '.join(arg_strs)})"

        elif func_name == "lambdify":
            # lambdify converts sympy expression into expression which can be
            # evaluate numerically
            args0 = args[0]
            if isinstance(args0, tuple) and args0[0] == "array":
                sym_names = [e[1] for e in args0[1]]
                vars_code = "[" + ", ".join(sym_names) + "]"
            else:
                vars_code = arg_strs[0]
            expr_code = arg_strs[1]
            # lambda function to convert input to tensor if its not a tensor
            return ("(lambda *args: "
                    f"sp.lambdify({vars_code}, {expr_code}, modules='torch')"
                    "("
                    "*[torch.as_tensor(a).float() "
                    "if not isinstance(a, torch.Tensor) "
                    "else a "
                    "for a in args]"
                    "))")

        elif func_name == "symbolic_solve":
            # symbolic_solve is wrapper for solve which finds solution of an
            # equation or system of equations, or the roots of function
            return f"sp.solve({', '.join(arg_strs)})"

        else:
            op = f"call:{func_name}"
            call_fallback = f"{func_name}({', '.join(arg_strs)})"

    elif op == "call_index":
        # Indexed function call: func(args)[index]
        func_name = node[1]
        args = node[2]
        index_ast = node[3]
        arg_strs = [
            ast_to_torch_expr(arg, indent, current_loop_var) for arg in args
        ]
        idx = ast_to_torch_expr(index_ast, indent, current_loop_var)

        if func_name == "grad":
            # grad(output, input)[i] -> compute_grad(output, input)[i]
            return f"compute_grad({', '.join(arg_strs)})[int({idx})]"
        else:
            return f"{func_name}({', '.join(arg_strs)})[int({idx})]"

    elif op == "imaginary":
        # If we're inside a for-expr whose loop var is 'i', emit 'i'.
        # current_loop_var may be a string (single var) or set (nested vars).
        active = (current_loop_var if isinstance(current_loop_var, set) else
                  (set({current_loop_var}) if current_loop_var else set()))
        if "i" in active:
            return "i"
        # Use torch.tensor(1j) so it can be used with torch.exp
        return "torch.tensor(1j)"

    elif op == "for_expr":
        # active_vars accumulates all enclosing loop var names
        # to handle nested loops
        loop_var = node[1]
        size_expr = node[2]
        body_expr = node[3]
        outer_active = (
            current_loop_var if isinstance(current_loop_var, set) else
            (set({current_loop_var}) if current_loop_var else set()))
        active_vars = outer_active | set({loop_var})
        n_code = ast_to_torch_expr(size_expr, indent, outer_active or None)
        body_code = ast_to_torch_expr(body_expr, indent, active_vars)
        tmp = f"_fi_{loop_var}"
        return (
            f"torch.stack(["
            f"{body_code} "
            f"for {tmp} in range(int({n_code})) "
            f"for {loop_var} in [torch.tensor(float({tmp}), device=DEVICE)]])"  # noqa
        )

    elif op == "for_expr_range":
        # for i : ℕ(start, end) → body  — range(start, end), end-exclusive
        loop_var = node[1]
        start_expr = node[2]
        end_expr = node[3]
        body_expr = node[4]
        outer_active = (
            current_loop_var if isinstance(current_loop_var, set) else
            (set({current_loop_var}) if current_loop_var else set()))
        active_vars = outer_active | set({loop_var})
        start_code = ast_to_torch_expr(start_expr, indent, outer_active
                                       or None)
        end_code = ast_to_torch_expr(end_expr, indent, outer_active or None)
        body_code = ast_to_torch_expr(body_expr, indent, active_vars)
        tmp = f"_fi_{loop_var}"
        return (
            f"torch.stack(["
            f"{body_code} "
            f"for {tmp} in range(int({start_code}), int({end_code})) "
            f"for {loop_var} in [torch.tensor(float({tmp}), device=DEVICE)]])"  # noqa
        )

    elif op == "equation_string":
        return repr(node[1])

    elif op == "string":
        # Equation string literal
        return repr(node[1])

    # Adds expression tags from ELF features
    elf_result = REGISTRY.dispatch_forward(
        op,
        node,
        to_expr=lambda n: ast_to_torch_expr(n, indent, current_loop_var),
        loop_var=current_loop_var,
        indent=indent,
    )
    if elf_result is not None:
        return elf_result

    if call_fallback is not None:
        return call_fallback
    return f"/* unknown: {node} */"


def condition_to_expr(cond: ASTNode,
                      current_loop_var: str | set[str] | None = None) -> str:
    """Convert a condition AST node to a Python boolean expression string.

    Parameters
    ----------
    cond : tuple[str, ...]
        A condition tuple like ``("cond_eq", left, right)``.
    current_loop_var : str or set, optional
        Active loop variable(s) for disambiguating the imaginary token ``i``.

    Returns
    -------
    str
        A Python boolean expression (e.g. ``"n == 0.0"``).

    Examples
    --------
    >>> from physika.utils.ast_utils import condition_to_expr
    >>> condition_to_expr(("cond_eq", ("var", "n"), ("num", 0.0)))
    'n == 0.0'
    >>> condition_to_expr(("cond_lt", ("var", "x"), ("num", 1.0)))
    'x < 1.0'
    """
    op_map = {
        "cond_eq": "==",
        "cond_neq": "!=",
        "cond_lt": "<",
        "cond_gt": ">",
        "cond_leq": "<=",
        "cond_geq": ">=",
    }
    cond_t = cast(tuple[Any, ...], cond)
    op = cond_t[0]
    left = ast_to_torch_expr(cond_t[1], current_loop_var=current_loop_var)
    right = ast_to_torch_expr(cond_t[2], current_loop_var=current_loop_var)
    return f"{left} {op_map[op]} {right}"


def emit_func_loop_body(
    loop_body: list,
    indent_level: int,
    lines: list[str],
    loop_var,
) -> None:
    """Emit code lines for a list of ``func_loop_stmt`` AST nodes.

    Recurse for nested ``loop_for_range``, ``loop_if``, and ``loop_if_else``
    nodes, extending ``loop_var`` with each new inner variable.

    ``ast_to_torch_expr`` resolves the imaginary-unit token ``i`` to the
    correct Python name instead of ``torch.tensor(1j)``.

    Parameters
    ----------
    loop_body : list[ASTNode]
        ``func_loop_stmt`` nodes. ``None`` entries are skipped.
        Supported tags:
        - ``loop_assign``
        - ``loop_pluseq``
        - ``loop_index_pluseq``
        - ``loop_for_range``
        - ``loop_if``
        - ``loop_if_else``
    indent_level : int
        Current indentation depth. Each level adds 4 spaces.
    lines : list[str]
        Output list. Source lines are appended.
    loop_var : str or set[str]
        Active loop variable name(s).  Grows as inner loops are entered.
    """
    prefix = "    " * indent_level
    active = loop_var if isinstance(
        loop_var, set) else ({loop_var} if loop_var else set())
    for loop_stmt in loop_body:
        if loop_stmt is None:
            continue
        tag = loop_stmt[0]
        if tag == "loop_decl":
            _, var_name, _, expr = loop_stmt
            expr_code = ast_to_torch_expr(expr, current_loop_var=active)
            lines.append(f"{prefix}{var_name} = {expr_code}")
        elif tag == "loop_assign":
            _, var_name, expr = loop_stmt
            lines.append(
                f"{prefix}{var_name} = {ast_to_torch_expr(expr, current_loop_var=active)}"  # noqa: E501
            )
        elif tag == "loop_call":
            _, func_name, args = loop_stmt
            arg_strs = [ast_to_torch_expr(a) for a in args]
            lines.append(f"{prefix}{func_name}({', '.join(arg_strs)})")
        elif tag == "loop_pluseq":
            _, var_name, expr = loop_stmt
            lines.append(
                f"{prefix}{var_name} = {var_name} + {ast_to_torch_expr(expr, current_loop_var=active)}"  # noqa: E501
            )
        elif tag == "loop_for_range":
            _, inner_var, start_expr, end_expr, inner_body = loop_stmt
            start_code = ast_to_torch_expr(start_expr, current_loop_var=active)
            end_code = ast_to_torch_expr(end_expr, current_loop_var=active)
            lines.append(
                f"{prefix}for {inner_var} in range(int({start_code}), int({end_code})):"  # noqa: E501
            )
            emit_func_loop_body(inner_body, indent_level + 1, lines,
                                active | {inner_var})
        elif tag == "body_for_right_open":
            _, inner_var, start_expr, end_expr, inner_body = loop_stmt
            start_code = ast_to_torch_expr(start_expr, current_loop_var=active)
            end_code = ast_to_torch_expr(end_expr, current_loop_var=active)
            lines.append(
                f"{prefix}for {inner_var} in range(int({start_code}), int({end_code})):"  # noqa
            )
            emit_func_loop_body(inner_body, indent_level + 1, lines,
                                active | {inner_var})
        elif tag == "body_for_left_open":
            _, inner_var, start_expr, end_expr, inner_body = loop_stmt
            start_code = ast_to_torch_expr(start_expr, current_loop_var=active)
            end_code = ast_to_torch_expr(end_expr, current_loop_var=active)
            lines.append(
                f"{prefix}for {inner_var} in range(int({start_code}) + 1, int({end_code}) + 1):"  # noqa
            )
            emit_func_loop_body(inner_body, indent_level + 1, lines,
                                active | {inner_var})
        elif tag == "loop_if":
            _, cond, then_body = loop_stmt
            lines.append(
                f"{prefix}if {condition_to_expr(cond, current_loop_var=active)}:"  # noqa: E501
            )
            emit_func_loop_body(then_body, indent_level + 1, lines, active)
        elif tag == "loop_if_else":
            _, cond, then_body, else_body = loop_stmt
            lines.append(
                f"{prefix}if {condition_to_expr(cond, current_loop_var=active)}:"  # noqa: E501
            )
            emit_func_loop_body(then_body, indent_level + 1, lines, active)
            lines.append(f"{prefix}else:")
            emit_func_loop_body(else_body, indent_level + 1, lines, active)
        else:
            result = REGISTRY.dispatch_forward(
                tag,
                loop_stmt,
                to_expr=ast_to_torch_expr,
                current_loop_var=active,
            )
            if result is not None:
                lines.append(f"{prefix}{result}")


# Code generators (function / class / statement)
def var_names_used(node: Any) -> set[str]:
    """Names read as variables (``("var", name)``) anywhere in ``node``.

    Parameters
    ----------
    node : Any
        AST node, or list of nodes, to search.

    Examples
    --------
    >>> sorted(var_names_used([("body_assign", "y",
    ...                          ("mul", ("var", "m"), ("var", "x")))]))
    ['m', 'x']
    """
    names: set[str] = set()
    if isinstance(node, list):
        for n in node:
            names |= var_names_used(n)
    elif isinstance(node, tuple) and node:
        if node[0] == "var" and len(node) == 2 and isinstance(node[1], str):
            names.add(node[1])
        else:
            for n in node:
                names |= var_names_used(n)
    return names


def local_assigned_names(node: Any) -> set[str]:
    """Names a body declares or assigns including nested blocks.

    Parameters
    ----------
    node : Any
        Statement list, or a node, to search.

    Examples
    --------
    >>> sorted(local_assigned_names([("body_decl", "y", "ℝ", ("num", 1.0)),
    ...                              ("body_if", None,
    ...                               [("body_assign", "z", ("num", 2.0))])]))  # noqa: E501
    ['y', 'z']
    """
    names: set[str] = set()
    if isinstance(node, list):
        for n in node:
            names |= local_assigned_names(n)
    elif isinstance(node, tuple) and node:
        if isinstance(node[0], str) and ("decl" in node[0]
                                         or "assign" in node[0]) and \
                len(node) > 1 and isinstance(node[1], str):
            names.add(node[1])
        for n in node[1:]:
            if isinstance(n, (list, tuple)):
                names |= local_assigned_names(n)
    return names


def dim_var_preamble(statements: list[ASTNode], body: ASTNode,
                     sources: list[tuple[str, Any]], bound: set[str],
                     indent: str) -> list[str]:
    """Lines binding the dim vars a body uses, read from shapes.

    A dim var is used as a value (``for i : ℕ(m)``, ``m * n``).
    ``sources`` are function parameters (``("T", ℝ[m, n])``) or class
    fields (``("self.W", ℝ[m, n])``). Names in ``bound`` already
    have a value (parameters), and names the body
    declares are its own locals.

    Parameters
    ----------
    statements : list[ASTNode]
        Body statements.
    body : ASTNode
        Return expression.
    sources : list[tuple[str, Any]]
        ``(python_expr, type_spec)`` pairs the dims are read from.
    bound : set[str]
        Names that already have a value.
    indent : str
        Indentation of the emitted lines.

    Examples
    --------
    >>> body = ("for_expr", "i", ("var", "m"), ("var", "n"))
    >>> dim_var_preamble([], body, [("T", ("tensor", [("m", "invariant"),
    ...                  ("n", "invariant")]))], set(), "    ")
    ['    m = int(T.shape[0])', '    n = int(T.shape[1])']
    >>> dim_var_preamble([], ("mul", ("var", "n"), ("num", 2.0)),
    ...                  [("self.W", ("tensor", [("m", "invariant"),
    ...                   ("n", "invariant")]))], set(), "        ")
    ['        n = int(self.W.shape[1])']
    """
    from physika.core.torch_lowering import dim_var_name, dim_extraction_stmt

    wanted = (var_names_used([statements, body]) - bound -
              local_assigned_names(statements))
    lines = []
    for src, type_spec in sources:
        if isinstance(type_spec, tuple) and type_spec and \
                type_spec[0] == "unit_typed":
            type_spec = type_spec[1]
        if not (isinstance(type_spec, tuple) and type_spec
                and type_spec[0] == "tensor"):
            continue
        for axis, dim_entry in enumerate(type_spec[1]):
            dim_value = dim_entry[0] if (isinstance(dim_entry, tuple) and
                                         len(dim_entry) == 2) else dim_entry
            dim = dim_var_name(dim_value)
            if dim is None or dim not in wanted:
                continue
            extract_stmt = dim_extraction_stmt(dim_value, axis, src, indent)
            if extract_stmt is not None:
                lines.append(extract_stmt)
                wanted.discard(dim)
    return lines


def typespec_dim_names(type_spec: Any) -> list[str]:
    """Dim variable names in a declared type, in order.

    Parameters
    ----------
    type_spec : Any
        Declared Physika type.

    Examples
    --------
    >>> typespec_dim_names(("tensor", [(2, "invariant"),
    ...                                (("add_dim", "m", 1), "invariant")]))
    ['m']
    >>> typespec_dim_names("ℝ")
    []
    """
    from physika.core.torch_lowering import dim_var_name

    while isinstance(type_spec, tuple) and type_spec and \
            type_spec[0] == "unit_typed":
        type_spec = type_spec[1]
    if not (isinstance(type_spec, tuple) and type_spec
            and type_spec[0] == "tensor"):
        return []
    names = []
    for entry in type_spec[1]:
        dim = entry[0] if isinstance(entry, tuple) and len(entry) == 2 \
            else entry
        name = dim_var_name(dim)
        if name is not None:
            names.append(name)
    return names


def introduced_dims(func_def: dict[str, Any]) -> dict[str, list[str]]:
    """Dims each body declaration introduces, by declared variable.
    CIC solves it from the value's type.

    Parameters
    ----------
    func_def : dict
        Function definition of the unified AST.

    Examples
    --------
    >>> introduced_dims({
    ...     "params": [("θ", ("tensor", [(3, "invariant")]))],
    ...     "statements": [("body_decl", "states",
    ...                     ("tensor", [(2, "invariant"), ("m", "invariant")]),
    ...                     ("call", "solver", [("var", "θ")])),
    ...                    ("body_decl", "X", ("tensor", [("m", "invariant")]),
    ...                     ("index", "states", ("num", 0)))]})
    {'states': ['m']}
    """
    params = func_def.get("params", [])
    bound = {p[0] for p in params}
    for _, ptype in params:
        bound |= set(typespec_dim_names(ptype))
    introduced: dict[str, list[str]] = {}
    for stmt in func_def.get("statements", []):
        if not (isinstance(stmt, tuple) and stmt):
            continue
        if stmt[0] == "body_decl":
            new = [d for d in typespec_dim_names(stmt[2]) if d not in bound]
            if new:
                introduced[stmt[1]] = list(dict.fromkeys(new))
            bound |= set(new) | {stmt[1]}
        elif stmt[0] == "body_assign":
            bound.add(stmt[1])
    return introduced


def emit_body_stmts(
    stmts: list[ASTNode],
    indent_level: int,
    lines: list[str],
    known_vars: list[str],
    equation_vars: set[str],
    generate_solve_call: Callable[..., str],
    scalar_only: bool = False,
    expr_fn=ast_to_torch_expr,
    _equation_vars: set[str] | None = None,
    dim_lets: dict[str, list[str]] | None = None,
) -> None:
    """Recursively emit Python code lines for a function body.

    Converts a sequence of ``body_decl``, ``body_assign``,
    ``body_tuple_unpack``, ``body_if_return``,
    ``body_if_else_return``, ``body_if_else``, or
    ``body_if`` AST nodes into indented Python source lines
    and appends them to `lines`.


    Parameters
    ----------
    stmts: list[ASTNode]
        Sequence of ``body_decl``, ``body_assign``, ``body_tuple_unpack``,
        ``body_if_return``, ``body_if_else_return``, ``body_if_else``, or
        ``body_if`` AST tuples to emit.  ``None`` entries are skipped.
    indent_level: int
        Nesting depth. 1 if directly inside the function body,
        `indent_level` is 2 if inside an if/else branch, etc.).
        Each level adds four spaces.
    lines: list[str]
        Output list; generated source lines are appended here.
    known_vars: list[str]
        Running list of variable names in scope.
        Extended in place when new locals are declared.
    equation_vars: set[str]
        Set of variable names bound to equation strings (used to exclude
        them from ``solve()`` keyword arguments).  Updated in place.
    generate_solve_call: Callable[..., str],
        Callable that converts an expression AST to a Python string,
        expanding ``solve(...)`` calls with the current `known_vars`.
    expr_fn : callable, optional
        Expression code-generator; defaults to ``ast_to_torch_expr``.
    _equation_vars : set, optional
        Internal — tracks variables bound to equation strings so they are
        excluded from ``solve()`` keyword arguments.  Pass ``None`` (default)
        to create a fresh set for this call.

    Examples
    --------
    >>> from physika.utils.ast_utils import emit_body_stmts
    >>> from physika.utils.ast_utils import ast_to_torch_expr
    >>> lines = []
    >>> known_vars = ["x"]
    >>> equation_vars = set()
    >>> emit_body_stmts(
    ...     [("body_assign", "y", ("mul", ("var", "x"), ("num", 2.0)))],
    ...     1, lines, known_vars, equation_vars, ast_to_torch_expr,
    ... )
    >>> lines
    ['    y = (x * 2.0)']
    """
    if expr_fn is None:
        expr_fn = ast_to_torch_expr
    if _equation_vars is None:
        _equation_vars = set()

    prefix = "    " * indent_level
    for stmt in stmts:
        if not isinstance(stmt, tuple):
            continue
        stmt_op = stmt[0]
        if stmt_op == "body_decl":
            _, var_name, var_type, expr = stmt
            if isinstance(expr, tuple) and expr[0] == "string":
                equation_vars.add(var_name)
            expr_code = generate_solve_call(expr, type_info=var_type)
            lines.append(f"{prefix}{var_name} = {expr_code}")
            known_vars.append(var_name)
            # dims the declaration introduces, with their CIC solved values
            for dim_line in (dim_lets or {}).get(var_name, []):
                lines.append(f"{prefix}{dim_line}")
        elif stmt_op == "body_call":
            _, func_name, args = stmt
            arg_strs = [ast_to_torch_expr(a) for a in args]
            lines.append(f"{prefix}{func_name}({', '.join(arg_strs)})")
        elif stmt_op == "body_assign":
            _, var_name, expr = stmt
            expr_code = generate_solve_call(expr)
            lines.append(f"{prefix}{var_name} = {expr_code}")
            known_vars.append(var_name)
        elif stmt_op == "body_tuple_unpack":
            _, var_names, expr = stmt
            names = [n if isinstance(n, str) else n[0] for n in var_names]
            expr_code = generate_solve_call(expr)
            lines.append(f"{prefix}{', '.join(names)} = {expr_code}")
            known_vars.extend(names)
        elif stmt_op == "body_if_return":
            _, cond, return_expr = stmt
            cond_code = condition_to_expr(cond)
            return_code = ast_to_torch_expr(return_expr)
            lines.append(f"{prefix}if {cond_code}:")
            lines.append(f"{prefix}    return {return_code}")
        elif stmt_op == "body_if_else_return":
            _, cond, then_expr, else_expr = stmt
            cond_code = condition_to_expr(cond)
            then_code = ast_to_torch_expr(then_expr)
            else_code = ast_to_torch_expr(else_expr)
            if scalar_only:
                # Scalar functions: use Python if/else so recursion works
                lines.append(f"{prefix}if {cond_code}:")
                lines.append(f"{prefix}    return {then_code}")
                lines.append(f"{prefix}else:")
                lines.append(f"{prefix}    return {else_code}")
            else:
                # Vector functions: use torch.where for elementwise
                # differentiability
                lines.append(
                    f"{prefix}return torch.where(torch.as_tensor({cond_code}), {then_code}, {else_code})"  # noqa: E501
                )
        elif stmt_op == "body_if_else":
            _, cond, then_stmts, else_stmts = stmt
            cond_code = condition_to_expr(cond)
            lines.append(f"{prefix}if {cond_code}:")
            emit_body_stmts(then_stmts, indent_level + 1, lines, known_vars,
                            equation_vars, generate_solve_call, scalar_only)
            lines.append(f"{prefix}else:")
            emit_body_stmts(else_stmts, indent_level + 1, lines, known_vars,
                            equation_vars, generate_solve_call, scalar_only)
        elif stmt_op == "body_if":
            _, cond, then_stmts = stmt
            cond_code = condition_to_expr(cond)
            lines.append(f"{prefix}if {cond_code}:")
            emit_body_stmts(then_stmts, indent_level + 1, lines, known_vars,
                            equation_vars, generate_solve_call, scalar_only)
        elif stmt_op == "body_for":
            _, loop_var, loop_body, indexed_arrays = stmt
            if indexed_arrays:
                lines.append(
                    f"{prefix}for {loop_var} in range(len({indexed_arrays[0]})):"  # noqa: E501
                )
            else:
                lines.append(f"{prefix}for {loop_var} in range(n):")
            emit_func_loop_body(loop_body, indent_level + 1, lines, loop_var)
        elif stmt_op == "body_for_range":
            _, loop_var, start_expr, end_expr, loop_body = stmt
            start_code = ast_to_torch_expr(start_expr)
            end_code = ast_to_torch_expr(end_expr)
            lines.append(
                f"{prefix}for {loop_var} in range(int({start_code}), int({end_code})):"  # noqa: E501
            )
            emit_func_loop_body(loop_body, indent_level + 1, lines, loop_var)
        elif stmt_op == "body_for_right_open":
            _, loop_var, start_expr, end_expr, loop_body = stmt
            start_code = ast_to_torch_expr(start_expr)
            end_code = ast_to_torch_expr(end_expr)
            lines.append(
                f"{prefix}for {loop_var} in range(int({start_code}), int({end_code})):"  # noqa
            )
            emit_func_loop_body(loop_body, indent_level + 1, lines, loop_var)
        elif stmt_op == "body_for_left_open":
            _, loop_var, start_expr, end_expr, loop_body = stmt
            start_code = ast_to_torch_expr(start_expr)
            end_code = ast_to_torch_expr(end_expr)

            lines.append(
                f"{prefix}for {loop_var} in range(int({start_code}) + 1, int({end_code}) + 1):"  # noqa
            )

            emit_func_loop_body(loop_body, indent_level + 1, lines, loop_var)
        elif stmt_op == "body_zeros_decl":
            # Type annotation for an accumulation target.
            # The paired body_for_accum emits the `torch.stack` expression that
            # defines the tensor.
            pass

        elif stmt_op == "body_for_map":
            _, loop_vars, loop_body = stmt
            assign_stmt = loop_body[0]
            _, tensor_name, lhs_idx_exprs, rhs_expr = assign_stmt

            ranges = {
                v:
                _infer_range(v, rhs_expr, tensor_name)
                or f"# range unknown for {v}"
                for v in loop_vars
            }

            rhs_code = ast_to_torch_expr(rhs_expr,
                                         current_loop_var=set(loop_vars))

            inner_expr = rhs_code

            for v in reversed(loop_vars):
                inner_expr = (f"torch.stack([{inner_expr}"
                              f" for {v} in range({ranges[v]})])")

            lines.append(f"{prefix}{tensor_name} = {inner_expr}")

        elif stmt_op == "body_for_accum":
            # Generates one differentiable torch.stack per += target.
            # Emits one `name = torch.stack(...)`
            # line per unique += target tensor.
            _, loop_vars, loop_body = stmt
            active = set(loop_vars)

            # Collect all unique accumulation targets
            accums: dict = {}
            for s in loop_body:
                if s and s[0] == "loop_index_pluseq":
                    _, name, idx_list, rhs = s
                    if name not in accums:
                        accums[name] = (idx_list, rhs)

            if not accums:
                raise ValueError(
                    "body_for_accum has no loop_index_pluseq statement")

            # Generate one differentiable torch.stack expression per target
            # tensor
            for tensor_name, (lhs_idx_exprs, rhs_expr) in accums.items():
                ranges = {
                    v:
                    _infer_range(v, rhs_expr, tensor_name)
                    or f"# range unknown for {v}"
                    for v in loop_vars
                }
                lhs_vars = [
                    n for n in (_lhs_var_name(e) for e in lhs_idx_exprs) if n
                ]
                reduction_vars = [v for v in loop_vars if v not in lhs_vars]
                rhs_code = ast_to_torch_expr(rhs_expr, current_loop_var=active)
                inner_expr = rhs_code
                for rv in reversed(reduction_vars):
                    inner_expr = (f"torch.sum(torch.stack([{inner_expr}"
                                  f" for {rv} in range({ranges[rv]})]))")
                for ov in reversed(lhs_vars):
                    inner_expr = (f"torch.stack([{inner_expr}"
                                  f" for {ov} in range({ranges[ov]})])")
                lines.append(f"{prefix}{tensor_name} = {inner_expr}")
        else:
            elf_line = REGISTRY.dispatch_forward(
                stmt_op,
                stmt,
                to_expr=expr_fn,
            )
            if elf_line is not None:
                for sub_line in elf_line.split("\n"):
                    lines.append(f"{prefix}{sub_line}")
                var_name = stmt[1] if len(stmt) > 1 and isinstance(
                    stmt[1], str) else None
                if var_name:
                    known_vars.append(var_name)


def generate_function(
    name: str,
    func_def: dict[str, Any],
    resolved: Optional[tuple] = None,
    resolved_names: Collection[str] = (),
    dim_lets: Optional[dict[str, list[str]]] = None,
) -> str:
    """
    Generate a Python/PyTorch function definition from a function AST.

    Translates a Physika function (params, body statements, return
    expression) into a valid Python function definition string.

    If the function body contains a ``solve()`` call, local known-variable
    tracking is used to pass all in-scope variables as keyword
    arguments to ``solve``.

    ``resolved`` is an optional argument that contains CIC elaborated and
    verified function's body terms. Then, ``name`` function is generated
    by lowering that verified term to torch code.

    Parameters
    ----------
    name : str
        The function identifier (e.g. ``"sigma"``, ``"U"``).
    func_def : dict[str, ASTNode]
        A dict from ``unified_ast["functions"]`` with keys
        ``"params"`` (list of ``(name, type)`` pairs), ``"body"``
        (return expression AST), and optionally ``"statements"``
        (list of body statement ASTs).
    resolved: tuple[Expr, dict[FVarId, str], list, list[str], Environment]
        When give, the return expression (including its body) is generated
        by lowering to torch code instead deriving it from ``statements`` or
        ``body``
    resolved_names: Collection[str]
        Function and method names that contains ``dim_var=None`` parameter.
    dim_lets: dict[str, list[str]], optional
        Lines binding the dims a declaration introduces by declared variable.

    Returns
    -------
    str
        A multi-line Python source string containing the complete
        function definition.

    Examples
    --------
    >>> from physika.utils.ast_utils import generate_function
    >>> func_def = {
    ...     "params": [("x", "ℝ")],
    ...     "body": ("call", "exp", [("var", "x")]),
    ...     "statements": [],
    ... }
    >>> print(generate_function("f", func_def)) # noqa: E501
    def f(x):
        return torch.exp(x if isinstance(x, torch.Tensor) else torch.tensor(float(x)))
    """
    from physika.core.torch_lowering import (
        lower_function_body,
        dim_var_name,
        dim_extraction_stmt,
        apply_dim_rename,
    )

    params = func_def["params"]
    body = func_def["body"]
    statements = func_def.get("statements", [])

    # Build parameter list
    param_strs = []
    param_names = []
    for param_name, param_type in params:
        param_strs.append(f"{param_name}")
        param_names.append(param_name)

    if resolved is not None:
        body_expr, fvar_names, local_decls, param_order, dim_rename, cic_env = resolved  # noqa: E501
        n_dim_vars = len(param_order) - len(params)
        dim_vars = param_order[:n_dim_vars]
        explicit_from_order = param_order[n_dim_vars:]
        all_args = explicit_from_order + [f"{d}=None" for d in dim_vars]

        lines = [f"def {name}({', '.join(all_args)}):"]

        if dim_vars:
            bound_dim_vars: set[str] = set()
            for pname, ptype in params:
                # unit declaration for tensors
                if (isinstance(ptype, tuple) and ptype
                        and ptype[0] == "unit_typed"):
                    ptype = ptype[1]
                if not (isinstance(ptype, tuple) and ptype
                        and ptype[0] == "tensor"):
                    continue
                for axis, dim_entry in enumerate(ptype[1]):
                    dim_value = dim_entry[0] if (
                        isinstance(dim_entry, tuple)
                        and len(dim_entry) == 2) else dim_entry

                    raw_var_name = dim_var_name(dim_value)
                    var_name = (dim_rename.get(raw_var_name, raw_var_name)
                                if raw_var_name is not None else None)
                    if (var_name is None or var_name in bound_dim_vars
                            or var_name not in dim_vars):
                        continue
                    extract_stmt = dim_extraction_stmt(apply_dim_rename(
                        dim_value, dim_rename),
                                                       axis,
                                                       pname,
                                                       indent="        ")
                    if extract_stmt is not None:
                        lines.append(f"    if {var_name} is None:")
                        lines.append(extract_stmt)
                        bound_dim_vars.add(var_name)

        lines.append(
            lower_function_body(body_expr,
                                fvar_names,
                                cic_env,
                                local_decls=local_decls,
                                indent="    ",
                                resolved_names=resolved_names))
        return "\n".join(lines)

    lines = [f"def {name}({', '.join(param_strs)}):"]

    # Dim vars the body uses as values
    lines += dim_var_preamble(statements, body, list(params), set(param_names),
                              "    ")

    # Track known variables (params + locals)
    known_vars = list(param_names)

    # Track equation string variable names
    equation_vars: set[str] = set()

    # Helper to generate solve call with known variables
    # (kept local: it accumulates known_vars/equation_vars as statements
    # are processed)
    def generate_solve_call(expr, type_info=None):
        if isinstance(expr,
                      tuple) and expr[0] == "call" and expr[1] == "solve":
            args = expr[2]
            arg_strs = [ast_to_torch_expr(arg) for arg in args]
            # Add known variables as keyword arguments (exclude equation vars)
            return f"solve({', '.join(arg_strs)})"
        return ast_to_torch_expr(expr, type_info=type_info)

    # Use if/else (not torch.where) when all params are scalars
    # — allows recursion
    scalar_only = all(pt == "\u211d" for _, pt in params)

    # Generate body statements
    emit_body_stmts(statements,
                    1,
                    lines,
                    known_vars,
                    equation_vars,
                    generate_solve_call,
                    scalar_only,
                    dim_lets=dim_lets)

    # Generate for-loop body
    if func_def.get("has_loop"):
        init_stmts = func_def.get("init_stmts", [])
        loop_var = func_def.get("loop_var", "k")
        indexed_arrays = func_def.get("loop_indexed_arrays", [])
        loop_body = func_def.get("loop_body", [])

        # Emit pre-loop initialisation
        for stmt in init_stmts:
            if stmt is None:
                continue
            if stmt[0] == "init_assign":
                _, var_name, expr = stmt
                expr_code = ast_to_torch_expr(expr)
                lines.append(f"    {var_name} = {expr_code}")

        # Emit loop header — range inferred from the first indexed array
        if indexed_arrays:
            lines.append(
                f"    for {loop_var} in range(len({indexed_arrays[0]})):")
        else:
            lines.append(f"    for {loop_var} in range(n):")

        # Emit loop body statements
        for stmt in loop_body:
            if stmt is None:
                continue
            if stmt[0] == "loop_assign":
                _, var_name, expr = stmt
                expr_code = ast_to_torch_expr(expr, current_loop_var=loop_var)
                lines.append(f"        {var_name} = {expr_code}")
            elif stmt[0] == "loop_pluseq":
                _, var_name, expr = stmt
                expr_code = ast_to_torch_expr(expr, current_loop_var=loop_var)
                lines.append(f"        {var_name} = {var_name} + {expr_code}")

    # Generate return statement only when there is a final expression
    if body is not None:
        body_code = ast_to_torch_expr(body)
        lines.append(f"    return {body_code}")

    return "\n".join(lines)


def emit_for_stmts(
    stmts: list[ASTNode],
    indent: int = 4,
    loop_var: str | set[str] | None = None,
) -> list[str]:
    """Emit Python code for a top-level for-loop or if-else branch body.

    Handles ``for_assign``, ``for_pluseq``, ``for_index_assign``,
    ``for_call``, and nested ``for_loop`` / ``for_loop_range`` nodes.
    Recurses for nested loops, increasing indentation by 4 spaces per level.

    Parameters
    ----------
    stmts: list[ASTNode]
        List of ``for_assign``, ``for_pluseq``, ``for_index_assign``,
        ``for_call``, ``for_loop`` or ``for_loop_range``  AST nodes.
    indent: int
        Integer representing the whitespace in emitted line.
    loop_var: str or None
        Enclosing loop variable name, forwarded to ``ast_to_torch_expr``.

    Returns
    -------
    list[str]
        Python code lines .

    Examples
    --------
    >>> from physika.utils.ast_utils import emit_for_stmts
    >>> stmts = [("for_assign", "z", ("mul", ("var", "a"), ("var", "b")))]
    >>> emit_for_stmts(stmts, 4)
    ['    z = (a * b)']
    """
    prefix = " " * indent
    result = []
    for s in stmts:
        if not isinstance(s, tuple):
            continue
        body_op = s[0]
        if body_op == "for_decl":
            _, var_name, _, expr = s
            result.append(
                f"{prefix}{var_name} = "
                f"{ast_to_torch_expr(expr, current_loop_var=loop_var)}")
        elif body_op == "for_assign":
            _, var_name, expr = s
            result.append(
                f"{prefix}{var_name} = {ast_to_torch_expr(expr, current_loop_var=loop_var)}"  # noqa: E501
            )
        elif body_op == "for_pluseq":
            _, var_name, expr = s
            result.append(
                f"{prefix}{var_name} = {var_name} + {ast_to_torch_expr(expr, current_loop_var=loop_var)}"  # noqa: E501
            )
        elif body_op == "for_call":
            _, func_name, arg_asts = s
            arg_strs = [
                ast_to_torch_expr(arg, current_loop_var=loop_var)
                for arg in arg_asts
            ]
            result.append(f"{prefix}{func_name}({', '.join(arg_strs)})")
        elif body_op == "for_loop_range":
            inner_var = s[1]
            start_code = ast_to_torch_expr(s[2], current_loop_var=loop_var)
            end_code = ast_to_torch_expr(s[3], current_loop_var=loop_var)
            inner_body = s[4]
            result.append(
                f"{prefix}for {inner_var} in range(int({start_code}), int({end_code})):"  # noqa: E501
            )
            # Accumulate all active loop vars so inner body can reference
            # outer vars (e.g. 'i')
            outer_vars = loop_var if isinstance(
                loop_var, set) else ({loop_var} if loop_var else set())
            inner_loop_var = outer_vars | {inner_var}
            result.extend(
                emit_for_stmts(inner_body, indent + 4, inner_loop_var))

        elif body_op == "for_loop_right_open":
            inner_var = s[1]
            start_code = ast_to_torch_expr(s[2], current_loop_var=loop_var)
            end_code = ast_to_torch_expr(s[3], current_loop_var=loop_var)
            inner_body = s[4]

            result.append(
                f"{prefix}for {inner_var} in range(int({start_code}), int({end_code})):"  # noqa
            )

            outer_vars = loop_var if isinstance(
                loop_var, set) else ({loop_var} if loop_var else set())

            inner_loop_var = outer_vars | {inner_var}
            result.extend(
                emit_for_stmts(inner_body, indent + 4, inner_loop_var))

        elif body_op == "for_loop_left_open":
            inner_var = s[1]
            start_code = ast_to_torch_expr(s[2], current_loop_var=loop_var)
            end_code = ast_to_torch_expr(s[3], current_loop_var=loop_var)
            inner_body = s[4]

            result.append(
                f"{prefix}for {inner_var} in range(int({start_code}) + 1, int({end_code}) + 1):"  # noqa
            )

            outer_vars = loop_var if isinstance(
                loop_var, set) else ({loop_var} if loop_var else set())

            inner_loop_var = outer_vars | {inner_var}
            result.extend(
                emit_for_stmts(inner_body, indent + 4, inner_loop_var))

        elif body_op == "for_loop":
            inner_var = s[1]
            inner_body = s[2]
            indexed_arrays = s[3]
            if indexed_arrays:
                result.append(
                    f"{prefix}for {inner_var} in range(len({indexed_arrays[0]})):"  # noqa: E501
                )
            else:
                result.append(f"{prefix}for {inner_var} in range(n):")
            outer_vars = loop_var if isinstance(
                loop_var, set) else ({loop_var} if loop_var else set())
            result.extend(
                emit_for_stmts(inner_body, indent + 4,
                               outer_vars | {inner_var}))
        elif body_op == "for_if":
            _, cond, then_body = s
            cond_code = condition_to_expr(cond, current_loop_var=loop_var)
            result.append(f"{prefix}if {cond_code}:")
            result.extend(emit_for_stmts(then_body, indent + 4, loop_var))
        elif body_op == "for_if_else":
            _, cond, then_body, else_body = s
            cond_code = condition_to_expr(cond, current_loop_var=loop_var)
            result.append(f"{prefix}if {cond_code}:")
            result.extend(emit_for_stmts(then_body, indent + 4, loop_var))
            result.append(f"{prefix}else:")
            result.extend(emit_for_stmts(else_body, indent + 4, loop_var))
        else:
            elf_line = REGISTRY.dispatch_forward(
                body_op,
                s,
                to_expr=lambda n: ast_to_torch_expr(n,
                                                    current_loop_var=loop_var),
                indent=indent,
            )
            if elf_line is not None:
                result.append(f"{prefix}{elf_line}")
    return result


def generate_statement(stmt: ASTNode,
                       grad_target_vars: set[str],
                       resolved_expr_code: str | None = None,
                       unit_env: dict | None = None,
                       func_sigs: dict | None = None,
                       solve_bindings: dict | None = None) -> str | None:
    """Generate a PyTorch code string for a program-level statement.

    Handles ``decl`` (variable declaration), ``unit_decl`` (for dimensional
    analysis), ``assign`` (reassignment), ``expr`` (bare expression —
    wrapped in ``print`` unless it is a side-effect call like ``simulate``
    /``animate``), ``for_loop``, and skips ``func_def``/``class_def``
    (already emitted by ``from_ast_to_torch``).

    Variables whose names appear in *grad_target_vars* are initialised
    with ``requires_grad=True`` so that ``grad()`` can differentiate
    through them.

    Parameters
    ----------
    stmt : ASTNode
        An AST statement tuple (e.g.
        ``("decl", name, type, expr, lineno)``) or ``None``.
    grad_target_vars : set[str]
        Variable names used as differentiation targets in ``grad()``
        calls.  Collected by ``collect_grad_targets`` during the
        analysis pass.
    resolved_expr_code : Optional[str]
        CIC elaborated and verified statement expression.
    unit_env : dict
        Unit environment mapping variabl names to AST unit exprssions
    func_sigs : dict
        Function name to ``(param units, return units)`` mapping.
    solve_bindings : dict
        ``{name: physika-AST}`` of unambiguous ``Solve`` closed forms, from
        ``physika.solver.solve_bindings``.  A ``solve_decl`` naming one of
        these variables emits a real assignment instead of being skipped.

    Returns
    -------
    str or None
        A Python source string for the statement, or ``None`` if the
        statement should be skipped (``func_def``, ``class_def``, or
        ``None`` input).

    Examples
    --------
    >>> from physika.utils.ast_utils import generate_statement
    >>> generate_statement(("decl", "x", "ℝ", ("num", 3.0), 1), set())
    'x = 3.0'
    >>> generate_statement(("decl", "t", "ℝ", ("num", 0.0), 2), {"t"})
    't = torch.tensor(0.0, requires_grad=True)'
    >>> generate_statement(("expr", ("var", "x"), 0), set())
    'print(x)'
    """
    if not isinstance(stmt, tuple):
        return None

    op = stmt[0]

    if op == "unit_decl":
        # handle unit declarations as variable declarations
        stmt = ("decl", stmt[1], stmt[2], stmt[4], stmt[5])
        op = "decl"

    if op == "decl":
        name = stmt[1]
        type_spec = stmt[2]
        expr = stmt[3]
        expr_code = (resolved_expr_code if resolved_expr_code is not None else
                     ast_to_torch_expr(expr, type_info=type_spec))

        # Class instance
        if (isinstance(type_spec, tuple) and type_spec[0] == "struct_type"
                and isinstance(expr, tuple) and expr[0] == "call"
                and expr[1] == type_spec[1]):
            expr_code = ast_to_torch_expr(expr)
            return f"{name} = {expr_code}.to(DEVICE)"

        # Variables used as grad targets need to be tensors with requires_grad
        if name in grad_target_vars:
            if type_spec == "\u211d":
                return f"{name} = torch.tensor({expr_code}, requires_grad=True)"  # noqa: E501
            if isinstance(type_spec, tuple) and type_spec[0] == "tensor":
                return f"{name} = torch.as_tensor({expr_code}).requires_grad_(True).to(DEVICE)"  # noqa: E501

        # Tensor value
        if isinstance(type_spec, tuple) and type_spec[0] == "tensor":
            dtype = type_spec[1]
            if dtype == "ℂ":
                return (f"{name} = "
                        f"torch.as_tensor({expr_code}, dtype=torch.complex64)")
            if dtype == "ℝ":
                return (f"{name} = "
                        f"torch.as_tensor({expr_code}, dtype=torch.float32)")

        # Scalar value
        if type_spec == "\u2124":
            return f"{name} = int({expr_code})"
        if type_spec == "\u2102":
            return f"{name} = torch.tensor({expr_code}, dtype=torch.complex64)"

        return f"{name} = {expr_code}"

    elif op == "assign":
        name = stmt[1]
        expr = stmt[2]
        expr_code = (resolved_expr_code if resolved_expr_code is not None else
                     ast_to_torch_expr(expr))
        return f"{name} = {expr_code}"

    elif op == "expr":
        expr = stmt[1]
        expr_code = (resolved_expr_code if resolved_expr_code is not None else
                     ast_to_torch_expr(expr))
        # Don't wrap side-effect-only calls in print
        if isinstance(expr,
                      tuple) and expr[0] == "call" and expr[1] in ("simulate",
                                                                   "animate"):
            return expr_code
        if unit_env or func_sigs:
            try:
                unit = infer_unit(expr, unit_env or {}, func_sigs)
            except UnitError:
                unit = None
            if unit:
                return (f"print({expr_code}, "
                        f"unit_str={unit_to_str(unit)!r})")
        return f"print({expr_code})"

    elif op == "symbol_decl":
        name = stmt[1]
        return f"{name} = sp.Symbol('{name}')"

    elif op == "symbol_decl_multi":
        return "\n".join(f"{name} = sp.Symbol('{name}')" for name in stmt[1])

    elif op == "function_decl":
        name = stmt[1]
        return f"{name} = sp.Function('{name}')"

    elif op == "function_decl_multi":
        return "\n".join(f"{name} = sp.Function('{name}')" for name in stmt[1])

    elif op == "equation_decl":
        name = stmt[1]
        lhs = ast_to_torch_expr(stmt[2])
        rhs = ast_to_torch_expr(stmt[3])
        return f"{name} = sp.Eq({lhs}, {rhs})"

    elif op == "func_def":
        return None  # Already generated

    elif op == "class_def":
        return None  # Already generated

    elif op == "solve_decl":
        # Kernel-verified symbolic equations
        variables = stmt[1]
        if not solve_bindings:
            return None
        lines = [
            f"{v} = {ast_to_torch_expr(solve_bindings[v])}" for v in variables
            if v in solve_bindings
        ]
        return "\n".join(lines) if lines else None

    elif op == "for_loop":
        # For loop: ("for_loop", loop_var, body_statements,
        # indexed_arrays[, lineno])
        loop_var = stmt[1]
        body_statements = stmt[2]
        indexed_arrays = stmt[3]
        if indexed_arrays:
            header = f"for {loop_var} in range(len({indexed_arrays[0]})):"
        else:
            header = f"for {loop_var} in range(n):  # TODO: determine n"
        lines = [header] + emit_for_stmts(body_statements, 4, loop_var)
        return "\n".join(lines)

    elif op == "for_loop_range":
        # Explicit-range for loop: ("for_loop_range", loop_var, start_expr,
        # end_expr, body_stmts, lineno)
        loop_var = stmt[1]
        start_code = ast_to_torch_expr(stmt[2])
        end_code = ast_to_torch_expr(stmt[3])
        body_statements = stmt[4]
        lines = [
            f"for {loop_var} in range(int({start_code}), int({end_code})):"
        ]
        lines += emit_for_stmts(body_statements, 4, loop_var)
        return "\n".join(lines)

    elif op in ("if_else", "if_only"):
        cond = stmt[1]
        then_stmts = stmt[2]
        cond_code = condition_to_expr(cond)

        branch_lines = [f"if {cond_code}:"]
        branch_lines.extend(emit_for_stmts(then_stmts))

        if op == "if_else":
            else_stmts = stmt[3]
            branch_lines.append("else:")
            branch_lines.extend(emit_for_stmts(else_stmts))

        return "\n".join(branch_lines)

    # Adds ELF features statement tags
    elf_result = REGISTRY.dispatch_forward(
        op,
        stmt,
        to_expr=lambda n: ast_to_torch_expr(n),
        indent=0,
    )
    if elf_result is not None:
        return elf_result
    return f"# Unknown: {stmt}"


def build_unified_ast(
    program_ast: list[ASTNode],
    symbol_table: dict[str, dict[str, Any]],
    print_ast: bool = False,
) -> dict[str, Any]:
    """Build a unified AST combining definitions and program statements.

    Merges the flat ``program_ast`` (list of statement tuples produced
    by the parser) with the ``symbol_table`` (function and class
    definitions accumulated during parsing) into a single dict with
    three sections: ``"functions"``, ``"classes"``, and ``"program"``.

    Parameters
    ----------
    program_ast : list[ASTNode]
        The list of top-level statement AST tuples returned by
        ``parser.parse()``.
    symbol_table : dict[str, dict[str, Any]]
        The parser's symbol table mapping names to
        ``{"type": "function"|"class", "value": ...}`` entries.
    print_ast : bool, default False
        If ``True``, print the unified AST to stdout for debugging.

    Returns
    -------
    dict[str, dict[str, ASTNode] | list[ASTNode]]
        A dict with keys:

        * ``"functions"`` — ``{name: func_def, ...}``
        * ``"classes"`` — ``{name: class_def, ...}``
        * ``"program"`` — ``[stmt, ...]``

    Examples
    --------
    >>> from physika.utils.ast_utils import build_unified_ast
    >>> ast = [("expr", ("num", 42.0), 1)]
    >>> sym = {}
    >>> unified = build_unified_ast(ast, sym)
    >>> unified["program"]
    [('expr', ('num', 42.0), 1)]
    >>> unified["functions"]
    {}
    """
    unified: dict[str, Any] = {"functions": {}, "classes": {}, "program": []}

    # Extract functions and classes from symbol table
    for name, entry in symbol_table.items():
        if entry["type"] == "function":
            unified["functions"][name] = entry["value"]
        elif entry["type"] == "class":
            unified["classes"][name] = with_implicit_this_calls(entry["value"])

    # Add program statements
    for stmt in program_ast:
        if stmt is not None:
            unified["program"].append(stmt)

    if print_ast:
        print("\n=== UNIFIED AST ===")
        print(print_unified_ast(unified))

    return unified


def implicit_this_calls(node: Any, methods: Collection[str]) -> Any:
    """
    Rewrite calls to a class methods by their name to
    ``this.method_name`` calls (implicit ``this``).

    Parameters
    ----------
    node : Any
        AST node, statement or list of them inside a method.
    methods : Collection[str]
        Names of the class's methods.

    Example
    -------
    >>> from physika.utils.ast_utils import implicit_this_calls
    >>> implicit_this_calls(("add", ("call", "g", []), ("num", 1.0)), {"g"})
    ('add', ('method_call', ('var', 'this'), 'g', []), ('num', 1.0))
    >>> implicit_this_calls(("body_call", "g", []), {"g"})
    ('body_expr', ('method_call', ('var', 'this'), 'g', []))
    """
    if isinstance(node, list):
        return [implicit_this_calls(n, methods) for n in node]
    if not isinstance(node, tuple):
        return node
    if (len(node) == 3 and node[0] in ("call", "body_call", "loop_call")
            and node[1] in methods):
        call = ("method_call", ("var", "this"), node[1],
                implicit_this_calls(node[2], methods))
        return call if node[0] == "call" else ("body_expr", call)
    return tuple(implicit_this_calls(n, methods) for n in node)


def with_implicit_this_calls(class_def: dict) -> dict:
    """
    Class definition dictionary with methods calls transofmred to
    explicit `this.method` calls

    Parameters
    ----------
    class_def : dict
        Class definition of the unified AST.

    Example
    -------
    >>> from physika.utils.ast_utils import with_implicit_this_calls
    >>> g = {"name": "g", "params": [], "statements": [],
    ...      "body": ("num", 1.0)}
    >>> h = {"name": "h", "params": [], "statements": [],
    ...      "body": ("call", "g", [])}
    >>> with_implicit_this_calls({"methods": [g, h]})["methods"][1]["body"]
    ('method_call', ('var', 'this'), 'g', [])
    """
    methods = class_def.get("methods", [])
    names = {m["name"] for m in methods}
    return {
        **class_def, "methods": [{
            **m, "statements":
            implicit_this_calls(m.get("statements", []), names),
            "body":
            implicit_this_calls(m.get("body"), names)
        } for m in methods]
    }
