from __future__ import annotations

from typing import Any, Callable, List, Tuple, Union, Optional
from physika.utils.types import (Type, TTensor, TScalar, TFunc, TInstance,
                                 TVar, TDim, T_REAL, T_NAT, T_COMPLEX,
                                 T_STRING, TList, Substitution)

# Type aliases used throughout this module.
TypeSpec = Any  # "ℝ", "ℕ", ("tensor", [...]), ("func_type", ...), None
ASTExpr = Any  # tagged tuple, scalar, or None
ErrorFn = Callable[[str], None]
InferFn = Callable[..., TypeSpec]


def type_to_str(t: TypeSpec) -> str:
    """Convert a Physika type spec to a readable string.

    Parameters
    ----------
    t : TypeSpec
        A Physika type: ``"ℝ"``, ``"ℕ"``, ``"ℂ"``,
        ``("tensor", [(dim, variance), ...])``,
        ``("func_type", input, output)``, or ``None``.

    Returns
    -------
    str
        A readable representation, e.g. ``"ℝ"``, ``"ℝ[3]"``,
        ``"ℝ[2,3]"``, ``"(ℝ) → ℝ"``, or ``"unknown"`` for ``None``.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import type_to_str
    >>> type_to_str("ℝ")
    'ℝ'
    >>> type_to_str(("tensor", [(3, "invariant")]))
    'ℝ[3]'
    >>> type_to_str(("tensor", [(2, "invariant"), (3, "invariant")]))
    'ℝ[2,3]'
    >>> type_to_str(None)
    'unknown'
    """
    if t is None:
        return "unknown"
    if isinstance(t, str):
        return t
    if isinstance(t, tuple):
        if t[0] == "tensor":
            dims = t[1]
            if len(dims) == 1:
                return f"ℝ[{dims[0][0]}]"
            else:
                dim_strs = [str(d[0]) for d in dims]
                return f"ℝ[{','.join(dim_strs)}]"
        elif t[0] == "func_type":
            return f"({t[1]}) → {type_to_str(t[2])}"
    return str(t)


def get_tensor_shape(t: TypeSpec) -> List[int] | None:
    """
    Extract the dimension list from a ``TTensor``, or ``None`` if not a tensor.

    Parameters
    ----------
    t : Optional[Type]
        Any ``Type``.

    Returns
    -------
    Optional[list]
        List of dimension entries ``[d0, d1, ...]`` for a ``TTensor``,
        or ``None`` for scalars, functions, instances, and ``None`` input.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import get_tensor_shape
    >>> from physika.utils.types import TTensor, TDim, T_REAL
    >>> get_tensor_shape(TTensor(((3, "invariant"),)))
    [3]
    >>> get_tensor_shape(TTensor(((2, "invariant"), (4, "invariant"))))
    [2, 4]
    >>> get_tensor_shape(TTensor(((TDim("n"), "invariant"), (3, "invariant"))))
    [n, 3]
    >>> get_tensor_shape(T_REAL) is None
    True
    >>> get_tensor_shape(None) is None
    True
    """
    if t is None:
        return None
    if isinstance(t, TTensor):
        return [d for d, _ in t.dims]
    return None


def make_tensor_type(shape: list[int] | None) -> TypeSpec:
    """Build a tensor type spec from a shape list.

    Parameters
    ----------
    shape : list[int] or None
        Dimension sizes.  ``None`` or empty list produces ``"ℝ"``
        (scalar).

    Returns
    -------
    TypeSpec
        ``"ℝ"`` for scalars, or ``("tensor", [(d, "invariant"), ...])``
        for tensors.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import make_tensor_type
    >>> make_tensor_type(None)
    'ℝ'
    >>> make_tensor_type([3])
    ('tensor', [(3, 'invariant')])
    >>> make_tensor_type([2, 3])
    ('tensor', [(2, 'invariant'), (3, 'invariant')])
    """
    if shape is None or len(shape) == 0:
        return "ℝ"
    return ("tensor", [(d, "invariant") for d in shape])


def dims_compatible(d1: int | str, d2: int | str) -> bool:
    """Check if two dimension values are compatible.

    Two dimensions are compatible if is a symbolic string (e.g. "M", "N")
    or if they are equal integers.

    Parameters
    ----------
    d1 : int or str
        First dimension.
    d2 : int or str
        Second dimension.

    Returns
    -------
    bool
        ``True`` if the dimensions are compatible.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import dims_compatible
    >>> dims_compatible(3, 3)
    True
    >>> dims_compatible("M", 16)
    True
    >>> dims_compatible("M", "M")
    True
    >>> dims_compatible("M", "N")
    True
    >>> dims_compatible(3, 4)
    False
    """
    if isinstance(d1, str) or isinstance(d2, str):
        return True  # at least one symbolic — accept any pairing
    return d1 == d2


def types_compatible(t1: TypeSpec, t2: TypeSpec) -> bool:
    """Check whether two Physika types are compatible.

    Two types are compatible if either is ``None`` (unknown), they are
    equal, both are numeric scalars (``"ℝ"`` / ``"ℕ"``), or they are
    tensors with the same shape.

    Parameters
    ----------
    t1 : TypeSpec
        First type.
    t2 : TypeSpec
        Second type.

    Returns
    -------
    bool
        ``True`` if the types are compatible, ``False`` otherwise.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import types_compatible
    >>> types_compatible("ℝ", "ℝ")
    True
    >>> types_compatible("ℝ", "ℕ")
    True
    >>> types_compatible("ℝ", ("tensor", [(3, "invariant")]))
    True
    >>> types_compatible(None, "ℝ")
    True
    """
    if t1 is None or t2 is None:
        return True
    if t1 == t2:
        return True
    if t1 in ("ℝ", "ℕ") and t2 in ("ℝ", "ℕ"):
        return True
    s1 = get_tensor_shape(t1)
    s2 = get_tensor_shape(t2)
    if s1 is None or s2 is None:
        return s1 is None and s2 is None
    if len(s1) != len(s2):
        return False
    return all(dims_compatible(d1, d2) for d1, d2 in zip(s1, s2))


def shapes_broadcast_compatible(
    s1: Union[List[int] | None],
    s2: Union[List[int] | None],
    allow_scalar_broadcast: bool = False,
) -> Union[Tuple[List[int] | None, bool]]:
    """Check whether two shapes are broadcast-compatible.

    Parameters
    ----------
    s1 : list[int] or None
        Shape of the left operand (``None`` means scalar).
    s2 : list[int] or None
        Shape of the right operand (``None`` means scalar).
    allow_scalar_broadcast : bool, default False
        If ``True``, a scalar (``None``) is compatible with any
        tensor shape, and the tensor shape is returned as the result.

    Returns
    -------
    tuple[list[int] | None, bool]
        A ``(result_shape, ok)`` pair.  ``ok`` is ``True`` if the
        shapes are compatible; ``result_shape`` is the broadcasted
        shape, or ``None`` if incompatible.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import shapes_broadcast_compatible  # noqa: E501
    >>> shapes_broadcast_compatible([3], [3])
    ([3], True)
    >>> shapes_broadcast_compatible(None, [3], allow_scalar_broadcast=True)
    ([3], True)
    >>> shapes_broadcast_compatible([2], [3])
    (None, False)
    """
    if s1 is None and s2 is None:
        return None, True

    if s1 == s2:
        return s1, True

    if allow_scalar_broadcast:
        if s1 is None:
            return s2, True
        if s2 is None:
            return s1, True

    # Allow shapes that differ only in symbolic vs concrete dimensions
    if s1 is not None and s2 is not None and len(s1) == len(s2):
        if all(dims_compatible(d1, d2) for d1, d2 in zip(s1, s2)):
            return s1, True  # Return first shape (may contain symbolic dims)

    return None, False


def get_line_info(stmt: ASTExpr) -> int | None:
    """Extract the source line number from a statement AST node.

    Each statement type stores the line number at a different index.
    This function knows the layout for ``decl``, ``assign``, ``expr``,
    and ``for_loop``.

    Parameters
    ----------
    stmt : ASTExpr
        A program-level statement tuple, or ``None``.

    Returns
    -------
    int or None
        The source line number, or ``None`` if it cannot be
        determined.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import get_line_info
    >>> get_line_info(("decl", "x", "ℝ", ("num", 3.0), 7))
    7
    >>> get_line_info(("expr", ("num", 1.0), 3))
    3
    >>> get_line_info(None) is None
    True
    """
    if stmt is None:
        return None
    op = stmt[0]
    if op == "decl" and len(stmt) >= 5:
        return stmt[4]
    elif op == "assign" and len(stmt) >= 4:
        return stmt[3]
    elif op == "expr" and len(stmt) >= 3:
        return stmt[2]
    elif op == "for_loop" and len(stmt) >= 5:
        return stmt[4]
    return None


def type_infer(
    op: str,
    expr: ASTExpr,
    type_env: dict[str, TypeSpec],
    local_env: dict[str, TypeSpec] | None,
    add_error: ErrorFn,
    infer_type: InferFn,
    func_env: dict[str, tuple[list[TypeSpec], TypeSpec | None]],
    class_env: dict[str, dict[str, Any]],
) -> TypeSpec:
    """Infer the Physika type of an AST expression by its tag.

    This is the main dispatch function called by
    ``TypeChecker.infer_type``.  It pattern-matches on the expression
    tag (*op*) and recursively infers operand types using *infer_type*
    (which is ``TypeChecker.infer_type`` itself, passed as a callback).

    Handles: ``num``, ``var``, ``array``, ``index``, ``slice``,
    ``add``/``sub``, ``mul``, ``div``, ``matmul``, ``pow``, ``neg``,
    ``call``, ``call_index``, ``string``, ``imaginary``.

    Parameters
    ----------
    op : str
        The expression tag (first element of the AST tuple).
    expr : ASTExpr
        The full AST expression tuple.
    type_env : dict[str, TypeSpec]
        Program-level variable type environment.
    local_env : dict[str, TypeSpec] or None
        Local (function-scope) type environment.
    add_error : ErrorFn
        Callback to record a type error message.
    infer_type : InferFn
        Recursive type inference callback (``TypeChecker.infer_type``).
    func_env : dict[str, tuple[list[TypeSpec], TypeSpec | None]]
        Registered function signatures ``{name: (param_types, return_type)}``.
    class_env : dict[str, dict[str, Any]]
        Registered class AST definitions.

    Returns
    -------
    TypeSpec
        The inferred type, or ``None`` if it cannot be determined.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import type_infer
    >>> type_infer("num", ("num", 3.0), {}, {}, lambda m: None,
    ...            lambda e, le=None: "ℝ", {}, {})
    'ℝ'
    """
    if local_env is None:
        local_env = {}

    if op == "num":
        return "ℝ"

    elif op == "complex":
        return "ℂ"

    elif op == "var":
        var_name = expr[1]
        if var_name in local_env:
            return local_env[var_name]
        if var_name in type_env:
            return type_env[var_name]
        return None

    elif op == "array":
        elements = expr[1]
        if not elements:
            return ("tensor", [(0, "invariant")])

        def infer_array_shape(arr_node):
            """Recursively infer the shape of a nested array."""
            if not isinstance(arr_node, tuple) or arr_node[0] != "array":
                return []  # Scalar element

            elems = arr_node[1]
            if not elems:
                return [0]

            outer_dim = len(elems)

            # Check if elements are nested arrays
            first_elem = elems[0]
            if isinstance(first_elem, tuple) and first_elem[0] == "array":
                # Get inner shape from first element
                inner_shape = infer_array_shape(first_elem)

                # Verify all elements have the same shape
                for i, elem in enumerate(elems):
                    if not isinstance(elem, tuple) or elem[0] != "array":
                        add_error(
                            f"Inconsistent array shape at index {i}: {elem} vs {inner_shape}"  # noqa: E501
                        )
                        return None

                return [outer_dim] + inner_shape
            else:
                # Leaf level - all elements should be scalars
                for i, elem in enumerate(elems):
                    if isinstance(elem, tuple) and elem[0] == "array":
                        add_error(
                            f"Inconsistent nesting at index {i}: expected scalar, got array"  # noqa: E501
                        )
                        return None
                return [outer_dim]

        shape = infer_array_shape(expr)
        if shape is None:
            return None
        return ("tensor", [(d, "invariant") for d in shape])

    elif op == "index":
        var_name = expr[1]
        var_type = local_env.get(var_name) or type_env.get(var_name)
        if var_type is None:
            return None
        shape = get_tensor_shape(var_type)
        if shape is None:
            add_error(f"Cannot index scalar '{var_name}'")
            return None
        if len(shape) == 1:
            return "ℝ"  # Indexing 1D array gives scalar
        else:
            # Indexing multi-dim array gives sub-array
            return make_tensor_type(shape[1:])

    elif op == "slice":
        var_name = expr[1]
        start_expr = expr[2]
        end_expr = expr[3]
        var_type = local_env.get(var_name) or type_env.get(var_name)
        if var_type is None:
            return None
        shape = get_tensor_shape(var_type)
        if shape is None:
            add_error(f"Cannot slice scalar '{var_name}'")
            return None

        # Try to compute slice length
        start_val = None
        end_val = None
        if isinstance(start_expr, tuple) and start_expr[0] == "num":
            start_val = int(start_expr[1])
        if isinstance(end_expr, tuple) and end_expr[0] == "num":
            end_val = int(end_expr[1])

        if start_val is not None and end_val is not None:
            # Physika uses inclusive end, so length is end - start + 1
            slice_len = end_val - start_val + 1
            if len(shape) == 1:
                return ("tensor", [(slice_len, "invariant")])
            else:
                new_shape = [slice_len] + shape[1:]
                return make_tensor_type(new_shape)
        return None  # Cannot determine slice length

    elif op in ("add", "sub"):
        left_type = infer_type(expr[1], local_env)
        right_type = infer_type(expr[2], local_env)
        left_shape = get_tensor_shape(left_type)
        right_shape = get_tensor_shape(right_type)

        # Allow scalar broadcasting for add/sub (e.g. tensor + 1.0)
        result_shape, ok = shapes_broadcast_compatible(
            left_shape, right_shape, allow_scalar_broadcast=True)
        if not ok:
            add_error(
                f"Shape mismatch in {op}: {type_to_str(left_type)} vs {type_to_str(right_type)}"  # noqa: E501
            )
            return None
        return make_tensor_type(result_shape)

    elif op == "mul":
        left_type = infer_type(expr[1], local_env)
        right_type = infer_type(expr[2], local_env)
        left_shape = get_tensor_shape(left_type)
        right_shape = get_tensor_shape(right_type)

        # Allow scalar multiplication with tensors
        result_shape, ok = shapes_broadcast_compatible(
            left_shape, right_shape, allow_scalar_broadcast=True)
        if not ok:
            add_error(
                f"Shape mismatch in multiplication: {type_to_str(left_type)} vs {type_to_str(right_type)}"  # noqa: E501
            )
            return None
        return make_tensor_type(result_shape)

    elif op == "div":
        left_type = infer_type(expr[1], local_env)
        right_type = infer_type(expr[2], local_env)
        # Division by scalar is always ok
        right_shape = get_tensor_shape(right_type)
        if right_shape is not None:
            left_shape = get_tensor_shape(left_type)
            if left_shape != right_shape:
                add_error(
                    f"Element-wise division requires matching shapes: {type_to_str(left_type)} vs {type_to_str(right_type)}"  # noqa: E501
                )
        return left_type

    elif op == "matmul":
        left_type = infer_type(expr[1], local_env)
        right_type = infer_type(expr[2], local_env)
        left_shape = get_tensor_shape(left_type)
        right_shape = get_tensor_shape(right_type)

        if left_shape is None or right_shape is None:
            # Scalar matmul - treat as regular mul
            return left_type if right_shape is None else right_type

        # Matrix multiplication dimension check
        if len(left_shape) == 1 and len(right_shape) == 1:
            # Vector dot product: (n,) @ (n,) -> scalar
            if not dims_compatible(left_shape[0], right_shape[0]):
                add_error(
                    f"Vector dot product dimension mismatch: {left_shape[0]} vs {right_shape[0]}"  # noqa: E501
                )
            return "ℝ"
        elif len(left_shape) == 2 and len(right_shape) == 1:
            # Matrix-vector: (m,n) @ (n,) -> (m,)
            if not dims_compatible(left_shape[1], right_shape[0]):
                add_error(
                    f"Matrix-vector multiplication dimension mismatch: {left_shape[1]} vs {right_shape[0]}"  # noqa: E501
                )
            return make_tensor_type([left_shape[0]])
        elif len(left_shape) == 1 and len(right_shape) == 2:
            # Vector-matrix: (m,) @ (m,n) -> (n,)
            if not dims_compatible(left_shape[0], right_shape[0]):
                add_error(
                    f"Vector-matrix multiplication dimension mismatch: {left_shape[0]} vs {right_shape[0]}"  # noqa: E501
                )
            return make_tensor_type([right_shape[1]])
        elif len(left_shape) == 2 and len(right_shape) == 2:
            # Matrix-matrix: (m,k) @ (k,n) -> (m,n)
            if not dims_compatible(left_shape[1], right_shape[0]):
                add_error(
                    f"Matrix multiplication dimension mismatch: {left_shape[1]} vs {right_shape[0]}"  # noqa: E501
                )
            return make_tensor_type([left_shape[0], right_shape[1]])

        return None

    elif op == "pow":
        left_type = infer_type(expr[1], local_env)
        # Power typically returns same shape as base
        return left_type

    elif op == "neg":
        return infer_type(expr[1], local_env)

    elif op == "call":
        func_name = expr[1]
        args = expr[2]

        # Built-in functions
        if func_name in ("exp", "log", "sin", "cos", "sqrt", "abs", "tanh"):
            if args:
                return infer_type(args[0], local_env)
            return "ℝ"
        elif func_name == "sum":
            return "ℝ"  # Sum reduces to scalar
        elif func_name in ("real", "imag"):
            return "ℝ"
        elif func_name == "grad":
            # grad returns gradient with same shape as input
            if len(args) >= 2:
                return infer_type(args[1], local_env)
            return None
        elif func_name == "solve":
            return None  # Solve returns tuple, type depends on equations
        elif func_name == "train":
            # train returns the same instance type as its first argument
            if args:
                return infer_type(args[0], local_env)
            return None
        elif func_name == "evaluate":
            return "ℝ"  # evaluate returns a scalar loss

        # User-defined function
        if func_name in func_env:
            _, return_type = func_env[func_name]
            return return_type

        # Class constructor
        if func_name in class_env:
            class_def = class_env[func_name]
            class_params = class_def["class_params"]
            # Check argument count
            if len(args) != len(class_params):
                add_error(
                    f"Class '{func_name}' expects {len(class_params)} arguments, got {len(args)}"  # noqa: E501
                )
            else:
                # Check each argument type against the declared parameter type
                for i, ((param_name, param_type),
                        arg_expr) in enumerate(zip(class_params, args)):
                    arg_type = infer_type(arg_expr, local_env)
                    if arg_type is not None and param_type is not None:
                        if not types_compatible(param_type, arg_type):
                            add_error(
                                f"Type mismatch for parameter '{param_name}' of class '{func_name}': "  # noqa: E501
                                f"expected {type_to_str(param_type)}, got {type_to_str(arg_type)}"  # noqa: E501
                            )
            return ("instance", func_name)

        # Instance call (e.g., net2([1.0, 2.0]) where net2 is an instance)
        var_type = type_env.get(func_name) or (local_env.get(func_name)
                                               if local_env else None)
        if isinstance(var_type, tuple) and var_type[0] == "instance":
            class_name = var_type[1]
            if class_name in class_env:
                class_def = class_env[class_name]
                lambda_params = class_def["lambda_params"]
                return_type = class_def.get("return_type")
                # Check argument count
                if len(args) != len(lambda_params):
                    add_error(
                        f"Instance of '{class_name}' expects {len(lambda_params)} argument(s), got {len(args)}"  # noqa: E501
                    )
                else:
                    # Check each argument type against the lambda parameter
                    # type
                    for (param_name,
                         param_type), arg_expr in zip(lambda_params, args):
                        arg_type = infer_type(arg_expr, local_env)
                        if arg_type is not None and param_type is not None:
                            if not types_compatible(param_type, arg_type):
                                add_error(
                                    f"Type mismatch for parameter '{param_name}' of '{class_name}': "  # noqa: E501
                                    f"expected {type_to_str(param_type)}, got {type_to_str(arg_type)}"  # noqa: E501
                                )
                return return_type

        return None

    elif op == "call_index":
        func_name = expr[1]
        args = expr[2]

        if func_name == "grad":
            # grad returns gradient vector, indexing gives scalar
            return "ℝ"

        return None

    elif op == "string":
        return "string"

    elif op == "imaginary":
        return "ℂ"  # Complex type

    return None


def statement_check(
    op: str,
    stmt: ASTExpr,
    infer_type: InferFn,
    add_error: ErrorFn,
    type_env: dict[str, TypeSpec],
    check_statement: Callable[[ASTExpr], None],
) -> None:
    """Check a single program-level statement for type errors.

    Dispatches on the statement tag (*op*) and validates declared
    types against inferred types.  Called by
    ``TypeChecker.check_statement``.

    Parameters
    ----------
    op : str
        The statement tag: ``"decl"``, ``"assign"``, ``"expr"``,
        or ``"for_loop"``.
    stmt : ASTExpr
        The full statement AST tuple.
    infer_type : InferFn
        Type inference callback (``TypeChecker.infer_type``).
    add_error : ErrorFn
        Callback to record a type error message.
    type_env : dict[str, TypeSpec]
        Program-level variable type environment (mutated for
        ``decl`` and ``assign``).
    check_statement : Callable[[ASTExpr], None]
        Recursive callback for checking nested statements
        (e.g. ``for_loop`` bodies).

    Examples
    --------
    >>> from physika.utils.type_checker_utils import statement_check
    >>> env = {}
    >>> statement_check("decl", ("decl", "x", "ℝ", ("num", 3.0), 1),
    ...                 lambda e, le=None: "ℝ", lambda m: None, env,
    ...                 lambda s: None)
    >>> env["x"]
    'ℝ'
    """
    if op == "decl":
        name = stmt[1]
        type_spec = stmt[2]
        expr = stmt[3]
        inferred = infer_type(expr)
        if type_spec and inferred and not types_compatible(
                type_spec, inferred):
            add_error(
                f"Type mismatch for '{name}': declared as {type_to_str(type_spec)}, "  # noqa: E501
                f"got {type_to_str(inferred)}")
        type_env[name] = type_spec if type_spec else inferred

    elif op == "assign":
        name = stmt[1]
        expr = stmt[2]
        inferred = infer_type(expr)
        type_env[name] = inferred

    elif op == "expr":
        expr = stmt[1]
        infer_type(expr)

    elif op == "for_loop":
        loop_var = stmt[1]
        body_stmts = stmt[2]
        type_env[loop_var] = "ℕ"
        for body_stmt in body_stmts:
            if body_stmt is None:
                continue
            check_statement(body_stmt)


def from_typespec(ts: Any) -> Optional[Type]:
    """
    Convert a type value from AST to a valid ``Type`` value.

    Called between the parser and the type checker to translate
    the annotation stored in the AST into the typed objects that
    will be used at the inference step.  Returns ``None`` for any
    annotation that cannot be mapped.

    Parameters
    ----------
    ts : Any
        A parser type-spec: ``None``, ``"ℝ"``/``"R"``, ``"ℕ"``/``"N"``,
        ``"ℂ"``, or ``"string"``, ``("tensor", [(dim, variance), ...])``,
        ``("func_type", param_types, ret_type)``, ``("instance", name)``.

    Returns
    -------
    Optional[Type]
        The corresponding ``Type``, or ``None`` if the spec is unrecognised.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import from_typespec
    >>> from physika.utils.types import T_REAL, TTensor
    >>> from_typespec("ℝ")
    ℝ
    >>> from_typespec(("tensor", [(3, "invariant"), (4, "invariant")]))
    ℝ[3,4]
    >>> from_typespec(None) is None
    True
    """
    if ts is None:
        return None
    if ts in ("ℝ", "R"):
        return T_REAL
    if ts in ("ℕ", "N"):
        return T_NAT
    if ts == "ℂ":
        return T_COMPLEX
    if ts == "string":
        return T_STRING
    if ts == "list":
        return TList(())
    if isinstance(ts, tuple):
        if ts[0] == "tensor":
            # Converts dimensions to TDim
            dims = tuple(
                (TDim(d) if isinstance(d, str) else d, v) for d, v in ts[1])
            dtype = "ℂ" if len(ts) > 2 and ts[2] == "ℂ" else "ℝ"
            return TTensor(dims, dtype)
        if ts[0] == "func_type":
            # Recursively convert parameter and return type specs
            return TFunc((from_typespec(ts[1]), ), from_typespec(ts[2]))
        if ts[0] == "struct_type":
            return TInstance(ts[1])
        if ts[0] == "instance":
            return TInstance(ts[1])
        if ts[0] == "tuple_type":
            return ("tuple_type", [from_typespec(t) for t in ts[1]]
                    )  # type: ignore[return-value]
    return None


def occurs_in(var: Union[TVar, TDim], t: Type) -> bool:
    """
    Check whether variable ``var`` appears anywhere inside type ``t: Type`` to
    prevent creating infinite types.

    Before binding ``α0 = some_type``, the unification step
    calls ``occurs_in(α0, some_type)``. if it returns ``True``, the binding
    would create a circular structure (e.g. ``α0 = ℝ[α0]``) and a
    ``TypeError`` is raised instead.

    Parameters
    ----------
    var : Union[TVar, TDim]
        The variable to search for.
    t : Type
        The type to search within.

    Returns
    -------
    bool
        ``True`` if ``var`` appears in ``t``, ``False`` otherwise.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import occurs_in
    >>> from physika.utils.types import TVar, TDim, TTensor, T_REAL
    >>> occurs_in(TVar("α0"), TVar("α0"))
    True
    >>> occurs_in(TVar("α0"), T_REAL)
    False
    >>> occurs_in(TDim("δ0"), TTensor(((TDim("δ0"), "invariant"),)))
    True
    """
    if isinstance(t, (TVar, TDim)):
        return t.name == var.name
    if isinstance(t, TTensor):
        return any(
            occurs_in(var, d) for d, _ in t.dims
            if isinstance(d, (TVar, TDim, TScalar, TTensor, TFunc, TInstance)))
    if isinstance(t, TFunc):
        return any(occurs_in(var, p)
                   for p in t.params) or occurs_in(var, t.ret)
    return False


def make_tensor(dims: list) -> TTensor:
    """
    Construct a ``TTensor`` from a list of dimension values.

    Wwrapper used by helper functions to avoid
    repeating the ``(d, "invariant")`` tuple each time a tensor is contructed
    during type checker.

    Parameters
    ----------
    dims : list
        Dimension inputs. Each entry may be an ``int``, a symbolic ``str``,
        or a ``TDim`` variable.

    Returns
    -------
    TTensor
        A tensor type with each dimension tagged as ``"invariant"``.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import make_tensor
    >>> make_tensor([2, 3])
    ℝ[2,3]
    """
    return TTensor(tuple((d, "invariant") for d in dims))


def unify(t1: Type, t2: Type, s: Substitution) -> Substitution:
    """
    Return an extended ``Substitution`` that makes ``t1`` equal to ``t2``.

    Unification step is used at type checker inference. Both types, ``t1``
    and ``t2``, are resolved through ``s: Substitution`` so that known
    equalities are applied before comparing.  The function then dispatches
    on the structural shape of the two types and either returns ``s``
    unchanged (already equal), extends ``s`` with a new binding (one side
    is a variable), or recurses into sub-types (tensors, functions).
    A ``TypeError`` is raised for any mismatch.

    Parameters
    ----------
    t1 : Type
        First type to unify.
    t2 : Type
        Second type to unify.
    s : Substitution
        Current substitution accumulator.  Both ``t1`` and ``t2`` are
        resolved through ``s`` before comparison.

    Returns
    -------
    Substitution
        An extended substitution of ``s``.

    Raises
    ------
    TypeError
        If ``t1`` and ``t2`` cannot be made equal. For example, scalar with
        tensor types, tensor types with rank mismatch, concrete dimension
        mismatch, or incompatible class instances.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import unify
    >>> from physika.utils.types import Substitution, TVar, T_REAL, T_NAT
    >>> s = unify(TVar("α0"), T_REAL, Substitution()) # binds α0 to ℝ
    >>> s
    {'α0': ℝ}
    >>> s.apply(TVar("α0"))
    ℝ
    >>> unify(T_REAL, T_REAL, Substitution()) # no new bindings, already equal
    {}
    >>> unify(T_REAL, T_NAT, Substitution())  # ℕ ⊂ ℝ — no new bindings needed
    {}
    """
    # Resolve both types through current substitution
    t1 = s.apply(t1)
    t2 = s.apply(t2)

    if t1 == t2:
        return s

    if isinstance(t1, (TVar, TDim)):
        if occurs_in(t1, t2):
            raise TypeError(f"Occurs check failed: {t1} ∈ {type_to_str(t2)}")
        new_s = Substitution({t1.name: t2})
        return new_s.compose(s)

    if isinstance(t2, (TVar, TDim)):
        return unify(t2, t1, s)

    if isinstance(t1, TScalar) and isinstance(t2, TScalar):
        if {t1.name, t2.name} <= {"ℝ", "ℕ"}:
            return s
        raise TypeError(f"Scalar mismatch: {t1.name} ≠ {t2.name}")

    if isinstance(t1, TScalar) and isinstance(t2, TTensor):
        raise TypeError(f"Cannot unify scalar {t1.name} with tensor {t2!r}")
    if isinstance(t1, TTensor) and isinstance(t2, TScalar):
        raise TypeError(f"Cannot unify tensor {t1!r} with scalar {t2.name}")

    if isinstance(t1, TTensor) and isinstance(t2, TTensor):
        if len(t1.dims) != len(t2.dims):
            raise TypeError(f"Rank mismatch: {t1!r} vs {t2!r}")
        cur = s
        for (d1, _), (d2, _) in zip(t1.dims, t2.dims):
            cur = unify_dim(d1, d2, cur)
        return cur

    if isinstance(t1, TFunc) and isinstance(t2, TFunc):
        if len(t1.params) != len(t2.params):
            raise TypeError(
                f"Function's parameter count mismatch: {len(t1.params)} vs {len(t2.params)}"  # noqa: E501
            )
        cur = s
        for p1, p2 in zip(t1.params, t2.params):
            cur = unify(p1, p2, cur)
        return unify(t1.ret, t2.ret,
                     cur)  # Unify return types after parameters

    if isinstance(t1, TInstance) and isinstance(t2, TInstance):
        if t1.class_name != t2.class_name:
            raise TypeError(f"Instance mismatch: {t1} vs {t2}")
        return s

    if isinstance(t1, TList) and isinstance(t2, TList):
        return s

    raise TypeError(f"Cannot unify {type_to_str(t1)} with {type_to_str(t2)}")


def unify_dim(d1: Any, d2: Any, s: Substitution) -> Substitution:
    """
    Unify two tensor dimension entries and return an extended substitution.

    Similar to ``unify`` but at dimension level, used when two ``TTensor``
    types are unified.  Dimension entries may be concrete integers (``3``)
    , symbolic strings (``"n"``), or unresolved variables
    (``TVar`` / ``TDim``).

    Parameters
    ----------
    d1 : Any
        First dimension entry: ``int``, ``str``, ``TVar``, or ``TDim``.
    d2 : Any
        Second dimension entry: ``int``, ``str``, ``TVar``, or ``TDim``.
    s : Substitution
        Current substitution accumulator; both entries are resolved through
        it before comparison.

    Returns
    -------
    Substitution
        An extended substitution under which ``d1`` and ``d2`` are equal.

    Raises
    ------
    TypeError
        If both entries are concrete values (int or str) that differ.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import unify_dim
    >>> from physika.utils.types import Substitution, TDim
    >>> s = unify_dim(TDim("δ0"), 4, Substitution())
    >>> s
    {'δ0': 4}
    >>> s.apply_dim(TDim("δ0"))
    4
    >>> unify_dim(3, 3, Substitution())  # same concrete size, no new bindings
    {}
    """
    # Resolve dimensions through current substitution
    d1 = s.apply_dim(d1)
    d2 = s.apply_dim(d2)

    if d1 == d2:
        return s
    if isinstance(d1, (TVar, TDim)):
        ns = Substitution({d1.name: d2})
        return ns.compose(s)
    if isinstance(d2, (TVar, TDim)):
        ns = Substitution({d2.name: d1})
        return ns.compose(s)

    # symbolic dimensions
    if isinstance(d1, str) and isinstance(d2, str):
        if d1 != d2:
            raise TypeError(f"Dimension mismatch: {d1} ≠ {d2}")
        return s

    if isinstance(d1, str) or isinstance(d2, str):
        return s

    if isinstance(d1, int) and isinstance(d2, int):
        if d1 != d2:
            raise TypeError(f"Dimension mismatch: {d1} ≠ {d2}")
    return s


def type_promotion(t1: TScalar, t2: TScalar) -> Optional[TScalar]:
    """
    Promote two scalar numeric types to correct output type.

    Parameters
    ----------
    t1 : Type
        First scalar type.
    t2 : Type
        Second scalar type.

    Returns
    -------
    Type
        The promoted type with highest numeric priority.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import type_promotion
    >>> from physika.utils.types import T_REAL, T_COMPLEX, T_NAT
    >>> type_promotion(T_REAL, T_COMPLEX)
    ℂ
    >>> type_promotion(T_REAL, T_NAT)
    ℝ
    >>> type_promotion(T_NAT, T_COMPLEX)
    ℂ
    """
    priority = {
        T_NAT: 0,
        T_REAL: 1,
        T_COMPLEX: 2,
    }
    if t1 not in priority or t2 not in priority:
        return None

    return t1 if priority[t1] >= priority[t2] else t2


def broadcast_op(t1: Optional[Type], t2: Optional[Type]) -> Optional[Type]:
    """
    Return the result type of a broadcast operation.

    Used at ``infer_expr`` for ``+``, ``-``, ``*``, and ``/`` to determine
    the output type.  The shape of the result follows PyTorch broadcast.
    Tensor/Tensor shape compatibility is checked via ``unify``.

    Parameters
    ----------
    t1 : Optional[Type]
        Type of the left operand. ``t1`` can be ``None`` when
        unknown.
    t2 : Optional[Type]
        Type of the right operand. ``t2`` can be ``None`` when
        unknown.

    Returns
    -------
    Optional[Type]
        - ``t1`` if ``t2`` is ``None`` and viceversa.
        - ``TTensor`` operand if exactly one side is a tensor.
        - ``TScalar`` when both operands are scalars.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import broadcast_op
    >>> from physika.utils.types import T_REAL, TTensor
    >>> broadcast_op(T_REAL, T_REAL)
    ℝ
    >>> broadcast_op(T_REAL, TTensor(((3, "invariant"),)))
    ℝ[3]
    """
    if t1 is None or t2 is None:
        return t1 or t2
    if isinstance(t1, TTensor):
        return t1
    if isinstance(t2, TTensor):
        return t2
    if isinstance(t1, TScalar) and isinstance(t2, TScalar):
        return type_promotion(t1, t2)
    return t1


def matmul_op(t1: Optional[Type], t2: Optional[Type],
              add_error: Callable) -> Optional[Type]:
    """
    Return the result type of ``t1 @ t2``.

    Valid rank combinations:

    - ``ℝ[n] @ ℝ[n]`` → ``ℝ``
    - ``ℝ[..., m, n] @ ℝ[..., n, p]`` → ``ℝ[..., m, p]``

    Mixed-rank operands are rejected.  Use an explicit
    2D shape. For example, ``ℝ[1,n] @ ℝ[n,p]`` instead of ``ℝ[n] @ ℝ[n,p]``.
    ``add_error`` is called for any shape error.

    Parameters
    ----------
    t1 : Optional[Type]
        Type of the left operand.
    t2 : Optional[Type]
        Type of the right operand.
    add_error : Callable
        Receives a human-readable error string on mismatch.

    Returns
    -------
    Optional[Type]
        The inferred result type, or ``None`` if an operand type is unknown
        or the rank combination is invalid.

    Examples
    --------
    >>> from physika.utils.type_checker_utils import matmul_op
    >>> from physika.utils.types import TTensor, T_REAL
    >>> errors = []
    >>> matmul_op(TTensor(((2,"invariant"),(3,"invariant"))), TTensor(((3,"invariant"),(4,"invariant"))), errors.append)
    ℝ[2,4]
    >>> matmul_op(TTensor(((3,"invariant"),)), TTensor(((3,"invariant"),)), errors.append)
    ℝ
    >>> # batched: ℝ[5,2,3] @ ℝ[5,3,4] → ℝ[5,2,4]
    >>> matmul_op(TTensor(((5,"invariant"),(2,"invariant"),(3,"invariant"))), TTensor(((5,"invariant"),(3,"invariant"),(4,"invariant"))), errors.append)
    ℝ[5,2,4]
    >>> errors  # no errors yet
    []
    >>> matmul_op(TTensor(((3,"invariant"),)), TTensor(((4,"invariant"),)), errors.append)  # noqa: E501
    ℝ
    >>> errors
    ['Matmul inner dimension mismatch: ℝ[3] @ ℝ[4]; different dims 3 ≠ 4']
    """
    if t1 is None or t2 is None:
        return None
    s1 = get_tensor_shape(t1)
    s2 = get_tensor_shape(t2)
    if s1 is None or s2 is None:
        return t1 if s2 is None else t2

    r1, r2 = len(s1), len(s2)
    lhs = "ℝ[" + ",".join(str(d) for d in s1) + "]"
    rhs = "ℝ[" + ",".join(str(d) for d in s2) + "]"

    # Case both tensors are rank 1, which returns a scalar
    # if dims are compatible.
    if r1 == 1 and r2 == 1:
        if not dims_compatible(s1[0], s2[0]):
            add_error(f"Matmul inner dimension mismatch: {lhs} @ {rhs}"
                      f"; different dims {s1[0]} ≠ {s2[0]}")
        return T_REAL

    # Matrix-vector multiplication
    # ℝ[m,n] @ ℝ[n] -> ℝ[m]
    if r1 == 2 and r2 == 1:
        if not dims_compatible(s1[1], s2[0]):
            add_error(f"Matmul inner dimension mismatch: {lhs} @ {rhs}"
                      f"; different dims {s1[1]} ≠ {s2[0]}")
        return make_tensor([s1[0]])

    # Vector-matrix multiplication
    # ℝ[n] @ ℝ[n,m] -> ℝ[m]
    if r1 == 1 and r2 == 2:
        if not dims_compatible(s1[0], s2[0]):
            add_error(f"Matmul inner dimension mismatch: {lhs} @ {rhs}"
                      f"; different dims {s1[0]} ≠ {s2[0]}")
        return make_tensor([s2[1]])

    # Mixed rank:
    # if one 1D and one 3D or higher, returns error.
    # suggest explicit 2D form
    if r1 == 1 or r2 == 1:
        if r1 == 1:
            ones = ",".join(["1"] * (r2 - 1))
            suggestion = f"ℝ[{ones},{s1[0]}] @ {rhs}"
        else:
            ones = ",".join(["1"] * (r1 - 1))
            suggestion = f"{lhs} @ ℝ[{s2[0]},{ones}]"
        add_error(f"Matmul rank mismatch: {lhs} @ {rhs}"
                  f"; use {suggestion} for an explicit matrix form")
        return None

    # Case both ranks are 2 or higher.
    inner1, inner2 = s1[-1], s2[-2]
    # checks that last dim of left matches second last dim of right
    if not dims_compatible(inner1, inner2):
        add_error(f"Matmul inner dimension mismatch: {lhs} @ {rhs}"
                  f"; different dims {inner1} ≠ {inner2}")

    # Drop last two dims and check batch dimensions for broadcast compatibility
    b1, b2 = list(s1[:-2]), list(s2[:-2])
    if len(b1) != len(b2):
        add_error(
            f"Matmul batch rank mismatch: {lhs} @ {rhs}"
            f"; {len(b1)} vs {len(b2)} batch dims, use explicit 1s to broadcast"  # noqa: E501
        )
        return None

    result_batch = []
    for d1, d2 in zip(b1, b2):
        if isinstance(d1, int) and isinstance(d2, int):
            if d1 == d2 or d2 == 1:
                result_batch.append(d1)
            elif d1 == 1:
                result_batch.append(d2)
            else:
                add_error(
                    f"Matmul batch dimension mismatch: {lhs} @ {rhs}"
                    f"; batch dims {d1} and {d2} are not broadcast-compatible")
                result_batch.append(d1)
        else:
            # for symbolic or variable dims
            result_batch.append(d1 if not isinstance(d1, int) else d2)

    return make_tensor(result_batch + [s1[-2], s2[-1]])
