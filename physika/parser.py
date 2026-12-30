import ply.yacc as yacc
from physika.lexer import tokens  # noqa: F401
from physika.utils.parser_utils import find_indexed_arrays
import sys
from pathlib import Path
from physika.elf import REGISTRY
import physika.lexer as lexer_mod
try:
    # At import time registers ELF defined at physika.features.__init__.py
    import physika.features as _  # noqa: F401
except ImportError:
    pass

symbol_table: dict[str, dict] = {}
print_separator: bool = False


def define_symbol(name: str, kind: str, value: dict) -> None:
    """Add a function, class or macro to ``symbol_table``.

    A name can't be both a macro and a function or class, a later
    definition would silently replace the earlier one. Raises ``NameError``,
    PLY would take a ``SyntaxError`` raised in a grammar rule for a parse
    error to recover from.

    Examples
    --------
    >>> from physika.parser import define_symbol, symbol_table
    >>> symbol_table.clear()
    >>> define_symbol("twice", "macro", {"params": [], "template": None})
    >>> symbol_table.clear()
    """
    old = symbol_table.get(name)
    if old is not None and (old["type"] == "macro") != (kind == "macro"):
        raise NameError(
            f"'{name}' is defined both as a {old['type']} and as a {kind}")
    symbol_table[name] = {"type": kind, "value": value}


# PARSER
precedence = (
    ("left", "PLUS", "MINUS"),
    ("left", "TIMES", "DIVIDE", "MOD"),
    ("left", "MATMUL"),
    ("right", "POWER"),
    (
        "left", "LBRACKET"
    ),  # parse [ before doing arithmetic operations for multiple iter indexing
    ("right", "EQUALS"),
)

start = "program"


# Program
def p_program(p):
    """program : statements"""
    p[0] = p[1]


def p_statements_multi(p):
    """statements : statements statement"""
    p[0] = p[1] + ([] if p[2] is None else [p[2]])


def p_statements_single(p):
    """statements : statement"""
    p[0] = [] if p[1] is None else [p[1]]


# Types
def p_type_scalar(p):
    """type_spec : TYPE"""
    if p[1] == "ℤ":
        p[0] = "ℤ"
    elif p[1] == "ℕ":
        p[0] = "ℕ"
    elif p[1] == "ℂ":
        p[0] = "ℂ"
    elif p[1] == "list":
        p[0] = "list"
    elif p[1] == "string":
        p[0] = "string"
    else:
        p[0] = "ℝ"


def p_type_function(p):
    """type_spec : TYPE ARROW TYPE"""
    # Function type: R → R
    p[0] = ("func_type", p[1], p[3])


def p_type_tangent(p):
    """type_spec : TANGENT ID TYPE"""
    # T_x M notation for tangent space at point x of manifold M
    p[0] = ("tangent", p[2], p[3])


def p_type_tensor(p):
    """type_spec : TYPE LBRACKET dimension_list RBRACKET"""
    if p[1] in ("ℂ", "C"):
        p[0] = ("tensor", p[3], "ℂ")
    else:
        p[0] = ("tensor", p[3])


def p_type_with_unit(p):
    """type_spec : type_spec LARROW LBRACKET unit_list RBRACKET"""
    # A type annotated with a dimensional (SI) unit:
    #   ℝ ← [kg]
    # Parameters:
    #   p[1] - base type spec (e.g. "ℝ", "ℝ[m, n]", etc.)
    #   p[4] - List of units
    # Returns:
    #   ("unit_typed", base_type_spec, unit_ast)
    p[0] = ("unit_typed", p[1], p[4])


def p_type_with_unit_dimensionless(p):
    """type_spec : type_spec LARROW LBRACKET RBRACKET"""
    # An dimensionless value:
    #   ℝ ← []
    # For wrriting programs with dimensionless values.
    # Parameters:
    #   p[1] - base type spec (e.g. "ℝ", "ℝ[m, n]", etc.)
    p[0] = ("unit_typed", p[1], [])


def p_dimension_list_single(p):
    """dimension_list : dimension_spec"""
    p[0] = [p[1]]


def p_dimension_list_multi(p):
    """dimension_list : dimension_spec COMMA dimension_list"""
    p[0] = [p[1]] + p[3]


def p_dimension_contravariant(p):
    """dimension_spec : PLUS NUMBER"""
    p[0] = (int(p[2]), "contravariant")


def p_dimension_covariant(p):
    """dimension_spec : MINUS NUMBER"""
    p[0] = (int(p[2]), "covariant")


def p_dimension_invariant(p):
    """dimension_spec : NUMBER"""
    p[0] = (int(p[1]), "invariant")


def p_dimension_invariant_id(p):
    """dimension_spec : ID"""
    # Symbolic dimension variable (e.g. M, K, hidden) — kept as string
    p[0] = (p[1], "invariant")


def p_dimension_type_as_symbol(p):
    """dimension_spec : TYPE"""
    # N lexes as TYPE(ℕ); map back to the ASCII letter so user intent is
    # preserved
    mapping = {"ℕ": "N", "ℝ": "R", "ℤ": "Z", "ℂ": "C"}
    p[0] = (mapping.get(p[1], p[1]), "invariant")


def p_module_path_single(p):
    """module_path : ID"""
    # base case: Single instance of module path
    p[0] = p[1]


def p_module_path_multiple(p):
    """module_path : module_path DOT ID"""
    # recursive case: Import from different directories using `.` keyword.
    p[0] = f"{p[1]}.{p[3]}"


# parser rules for computing with dependent types
def p_dimension_num_times_id(p):
    """dimension_spec : NUMBER TIMES ID"""
    # Axis scaled by a constant, constant first.
    # Example:
    #   x: ℝ[2*k]
    # Parameters:
    # p[1] - scale factor
    # p[3] - dimension variable
    # Returns:
    #   (("mul_dim", var, factor), "invariant")
    p[0] = (("mul_dim", p[3], int(p[1])), "invariant")


def p_dimension_id_times_num(p):
    """dimension_spec : ID TIMES NUMBER"""
    # Axis scaled by a constant
    # Example:
    #   x: ℝ[k*2]
    # Parameters:
    # p[1] - dimension variable name
    # p[3] - scale factor
    # Returns:
    #   (("mul_dim", var, factor), "invariant")
    p[0] = (("mul_dim", p[1], int(p[3])), "invariant")


def p_dimension_id_plus_num(p):
    """dimension_spec : ID PLUS NUMBER"""
    # Adding with dim variables, variable first.
    # Example:
    #   def append(u: ℝ[n], v: ℝ): ℝ[n+1]
    # Parameters:
    # p[1] - dimension variable name
    # p[3] - integer offset
    # Returns:
    #   (("add_dim", var, offset), "invariant")
    p[0] = (("add_dim", p[1], int(p[3])), "invariant")


def p_dimension_num_plus_id(p):
    """dimension_spec : NUMBER PLUS ID"""
    # Adding with dim variables, constant first.
    # Example:
    #   x: ℝ[1+n]
    # Parameters:
    # p[1] - int value to add
    # p[3] - dimension variable name
    # Returns:
    #   (("add_dim", var, offset), "invariant")
    p[0] = (("add_dim", p[3], int(p[1])), "invariant")


def p_dimension_id_minus_num(p):
    """dimension_spec : ID MINUS NUMBER"""
    # Substract from a dimension variable
    # Example:
    #   x: ℝ[n-1]
    # Parameters:
    # p[1] - dimension variable name
    # p[3] - integer amount removed
    # Returns:
    #   (("sub_dim", var, amount), "invariant")
    p[0] = (("sub_dim", p[1], int(p[3])), "invariant")


def p_dimension_id_plus_id(p):
    """dimension_spec : ID PLUS ID"""
    # Addition betwen dimension vairables
    #   def cat(u: ℝ[m], v: ℝ[n]): ℝ[m+n]
    # Parameters:
    # p[1] - first dimension variable
    # p[3] - second dimension variable
    # Returns:
    #   (("add_dim_id", v1, v2), "invariant")
    p[0] = (("add_dim_id", p[1], p[3]), "invariant")


def p_dimension_id_minus_id(p):
    """dimension_spec : ID MINUS ID"""
    # substraction betwen dimension vairables
    # Example:
    #   x: ℝ[m-n]
    # Parameters:
    # p[1] - dimension variable subtracted from
    # p[3] - dimension variable subtracted
    # Returns:
    #   (("sub_dim_id", v1, v2), "invariant")
    p[0] = (("sub_dim_id", p[1], p[3]), "invariant")


def p_dimension_id_times_id(p):
    """dimension_spec : ID TIMES ID"""
    # Product of dimension vairables.
    # Example:
    #   def outer(u: ℝ[m], v: ℝ[n]): ℝ[m*n]
    # Parameters:
    # p[1] - first dimension variable
    # p[3] - second dimension variable
    # Returns:
    #   (("mul_dim_id", v1, v2), "invariant")
    p[0] = (("mul_dim_id", p[1], p[3]), "invariant")


def p_statement_import(p):
    """statement : FROM module_path IMPORT import_list NEWLINE"""
    # import statement basic syntax
    # Example:
    #   from factorial import fact
    #   fact(1.0)
    # Parameters:
    # p[2] — module name
    # p[4] — array of imported symbols
    # Returns:
    #   ("import", module_name, [symbols])
    p[0] = ("import", p[2], p[4])


def p_import_list_single(p):
    """import_list : ID"""
    # import statement with single symbol
    # Example:
    #   from factorial import fact
    #   fact(1.0)
    # Parameters:
    # p[1] — imported symbol name
    # Returns:
    #   ["symbol"]
    p[0] = [p[1]]


def p_import_list_multiple(p):
    """import_list : import_list COMMA ID"""
    # import statement with multiple symbols
    # Example:
    #   from diff_functions import f, torch_funcs_with_scalar_R
    #   f(1.0)
    #   torch_funcs_with_scalar_R(1.0)
    # Parameters:
    # p[1] — existing imported symbol list
    # p[3] — next imported symbol
    # Returns:
    #   ["symbols"]
    p[0] = p[1] + [p[3]]


# Statements
def p_statement_function(p):
    """statement : DEF ID LPAREN params RPAREN COLON type_spec COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT
       statement : DEF ID LPAREN params RPAREN COLON type_spec COLON NEWLINE INDENT func_expr NEWLINE DEDENT"""  # noqa: E501
    if len(p) == 15:
        name, params, return_type, body = p[2], p[4], p[7], p[12]
    else:
        name, params, return_type, body = p[2], p[4], p[7], p[11]

    func_def = {
        "params": params,
        "return_type": return_type,
        "body": body,
        "has_loop": False,
        "statements": []
    }

    define_symbol(name, "function", func_def)
    p[0] = ("func_def", name)


def p_statement_function_with_body(p):
    """statement : DEF ID LPAREN params RPAREN COLON type_spec COLON NEWLINE INDENT func_body_stmts RETURN func_expr NEWLINE DEDENT
       statement : DEF ID LPAREN params RPAREN COLON type_spec COLON NEWLINE INDENT func_body_stmts func_expr NEWLINE DEDENT"""  # noqa: E501
    # def funcname(params): return_type:
    #     stmt1
    #     stmt2
    #     return expr
    if len(p) == 16:
        name, params, return_type, body_stmts, final_expr = p[2], p[4], p[
            7], p[11], p[13]
    else:
        name, params, return_type, body_stmts, final_expr = p[2], p[4], p[
            7], p[11], p[12]

    func_def = {
        "params": params,
        "return_type": return_type,
        "body": final_expr,
        "has_loop": False,
        "statements": body_stmts
    }

    define_symbol(name, "function", func_def)
    p[0] = ("func_def", name)


def p_statement_function_body_only(p):
    """statement : DEF ID LPAREN params RPAREN COLON type_spec COLON NEWLINE INDENT func_body_stmts DEDENT"""  # noqa: E501
    # Function with return statements that live inside if/else branches.
    # Used when every code path ends with a return inside a conditional
    # Example:
    #   def f(x: ℝ) : ℝ:
    #       if x > 0:
    #           return x
    #       else:
    #           return -x

    # Parameters:
    # p[2]  — function name (ID)
    # p[4]  — parameter list [(name, type)]
    # p[7]  — return type
    # p[11] — list of func_body_stmt nodes
    # (body_assign, body_if_else_return, etc.)
    # Returns:
    #  ("func_def", name) + symbol_table entry

    name = p[2]
    params = p[4]
    return_type = p[7]
    body_stmts = p[11]

    func_def = {
        "params": params,
        "return_type": return_type,
        "body":
        None,  # No final return expression; returns are inside body stmts
        "has_loop": False,
        "statements": body_stmts
    }

    define_symbol(name, "function", func_def)
    p[0] = ("func_def", name)


def p_statement_syntax_notation(p):
    """statement : DEF_SYNTAX SYNTAX_PATTERN COLON NEWLINE INDENT syntax_template DEDENT"""  # noqa: E501
    # Notation macro, its uses are rewritten as calls by the lexer, which
    # also reads the header into one SYNTAX_PATTERN token
    # Example:
    #   def-syntax iterate {step} from {x} while {c}:
    #       phyk_while({c}, {step}, {x})
    # Returns:
    #   ("syntax_def", name) marking where the macro is defined, and a
    #   symbol_table entry {"type": "macro", ...} under the name
    #   "iterate from while", which no user identifier can collide with
    p[0] = define_notation(p[2], p[6])


def define_notation(pattern: list, template: tuple) -> tuple:
    """Define the notation macro of ``pattern``, its uses are rewritten as
    calls by the lexer.

    The macro is stored in ``symbol_table`` under its call name, the
    pattern's fixed words joined by spaces (``"twice on"``). Its params are
    the pattern's holes and block, in order.

    Parameters
    ----------
    pattern : list
        ``("word", w)``, ``("hole", name)`` and a last ``("block", name)``
        items, as ``parse_syntax_pattern`` reads them from the header.
    template : tuple
        AST of the macro's body, with ``("hole", name)`` nodes where the
        holes go.

    Examples
    --------
    >>> from physika.parser import define_notation, symbol_table
    >>> symbol_table.clear()
    >>> pattern = [("word", "twice"), ("hole", "f"), ("word", "on"),
    ...            ("hole", "x")]
    >>> define_notation(pattern, ("hole", "x"))
    ('syntax_def', 'twice on')
    >>> symbol_table["twice on"]
    {'type': 'macro', 'value': {'params': ['f', 'x'], 'template': ('hole', 'x')}}
    >>> symbol_table.clear()
    """  # noqa: E501
    name = lexer_mod.syntax_name(pattern)
    params = [w for kind, w in pattern if kind in ("hole", "block")]
    define_symbol(name, "macro", {"params": params, "template": template})
    return ("syntax_def", name)


def check_rule_set_keyword(keyword: str, lineno: int) -> None:
    """A rule set is written with ``def-syntax`` and/or ``syntax-rule`` that
    defines a single rule.

    Raises ``ValueError`` when a rule set starts with ``syntax-rule``.

    Parameters
    ----------
    keyword : str
        The keyword starting the rule set, ``"def-syntax"`` or
        ``"syntax-rule"``.
    lineno : int
        Line of the keyword, for the error message.

    Examples
    --------
    >>> from physika.parser import check_rule_set_keyword
    >>> check_rule_set_keyword("def-syntax", 1)
    """  # noqa: E501
    if keyword == "syntax-rule":
        # not SyntaxError, which PLY takes for a parse error to recover from
        raise ValueError(
            f"Line {lineno}: syntax-rule defines one rule, name({{x}}): "
            "template; write a rule set as def-syntax name: with a "
            "syntax-rules: block")


def p_statement_syntax_call(p):
    """statement : DEF_SYNTAX ID LPAREN syntax_holes RPAREN COLON NEWLINE INDENT syntax_template DEDENT
                 | DEF_SYNTAX ID LPAREN RPAREN COLON NEWLINE INDENT syntax_template DEDENT"""  # noqa: E501
    # Call shaped macro. Defining the name again adds a rule, rules are
    # tried in order (Racket's syntax-rules), and a last {x}... hole takes
    # the rest of the arguments
    # Example:
    #   def-syntax twice({f}, {x}):
    #       {f}({f}({x}))
    #   def-syntax zeros():
    #       0.0
    #   def-syntax zeros({n}, {m}...):
    #       for i : ℕ({n}) → zeros({m}...)
    holes = p[4] if len(p) == 11 else []
    template = p[9] if len(p) == 11 else p[8]
    add_macro_rule(p[2], holes, template)
    p[0] = ("syntax_def", p[2])


def p_statement_syntax_rules(p):
    """statement : DEF_SYNTAX ID COLON NEWLINE INDENT SYNTAX_RULES COLON NEWLINE INDENT syntax_rules DEDENT DEDENT"""  # noqa: E501
    # Rule set, like Racket's (define-syntax zeros (syntax-rules () ...)):
    # def-syntax binds the name, syntax-rules builds the macro from rules
    # tried in order
    # Example:
    #   def-syntax zeros:
    #       syntax-rules:
    #           () → 0.0
    #           ({n}, {m}...) → for k : ℕ({n}) → zeros({m}...)
    check_rule_set_keyword(p[1], p.lineno(1))
    for holes, template in p[10]:
        add_macro_rule(p[2], holes, template)
    p[0] = ("syntax_def", p[2])


def p_syntax_rules(p):
    """syntax_rules : syntax_rule
                    | syntax_rules syntax_rule"""
    p[0] = [p[1]] if len(p) == 2 else p[1] + [p[2]]


def p_syntax_rule(p):
    """syntax_rule : LPAREN RPAREN ARROW func_expr NEWLINE
                   | LPAREN syntax_holes RPAREN ARROW func_expr NEWLINE"""
    # One rule, (holes) → template
    # Returns:
    #   (holes, template)
    p[0] = ([], p[4]) if len(p) == 6 else (p[2], p[5])


def add_macro_rule(name: str, holes: list, template) -> None:
    """Define the call shaped macro ``name``, or add a rule to it.

    ``holes`` are hole names, the last one may be ``("rest", name)``.

    Examples
    --------
    >>> symbol_table.clear()
    >>> add_macro_rule("zeros", [], ("num", 0.0))
    >>> add_macro_rule("zeros", ["n", ("rest", "m")], ("var", "n"))
    >>> [(r["params"], r["rest"]) for r in symbol_table["zeros"]["value"]["clauses"]]
    [([], None), (['n'], 'm')]
    >>> symbol_table.clear()
    """  # noqa: E501
    rest = holes[-1][1] if holes and isinstance(holes[-1], tuple) else None
    params = holes[:-1] if rest is not None else holes
    if any(isinstance(h, tuple) for h in params):
        raise NameError(f"Macro '{name}': only its last hole can take the "
                        "rest of the arguments ({x}...)")
    rule = {"params": params, "rest": rest, "template": template}
    old = symbol_table.get(name)
    if old is not None and old["type"] == "macro" and \
            "rest" in old["value"]:
        old["value"].setdefault("clauses", [dict(old["value"])])
        old["value"]["clauses"].append(rule)
        return
    define_symbol(name, "macro", rule)


def p_syntax_template(p):
    """syntax_template : func_expr NEWLINE
                       | RETURN func_expr NEWLINE"""
    # Expression macro, its body is one expression
    p[0] = p[1] if len(p) == 3 else p[2]


def p_syntax_template_stmts(p):
    """syntax_template : syntax_stmts"""
    # Statement macro, a list of statements used on its own line
    # Example:
    #   def-syntax swap({x}, {y}):
    #       tmp = {x}
    #       {x} = {y}
    #       {y} = tmp
    p[0] = p[1]


def p_syntax_stmts_single(p):
    """syntax_stmts : syntax_stmt"""
    # First statement of a statement macro
    p[0] = [p[1]]


def p_syntax_stmts_multi(p):
    """syntax_stmts : syntax_stmts syntax_stmt"""
    # Each further statement
    p[0] = p[1] + [p[2]]


def p_syntax_stmt_assign(p):
    """syntax_stmt : ID EQUALS func_expr NEWLINE"""
    # Assignment in a template: tmp = {x}
    p[0] = ("macro_assign", p[1], p[3])


def p_syntax_stmt_hole_assign(p):
    """syntax_stmt : LBRACE ID RBRACE EQUALS func_expr NEWLINE"""
    # Assigning to the caller's variable passed in a hole
    p[0] = ("macro_assign", ("hole", p[2]), p[5])


def p_syntax_stmt_decl(p):
    """syntax_stmt : ID COLON type_spec EQUALS func_expr NEWLINE"""
    # Declaration in a template: running : ℝ = 1.0
    p[0] = ("macro_decl", p[1], p[3], p[5])


def p_syntax_stmt_for(p):
    """syntax_stmt : FOR ID COLON TYPE LPAREN func_expr RPAREN COLON NEWLINE INDENT syntax_stmts DEDENT"""  # noqa: E501
    # For loop in a template: for k : ℕ(1000):
    p[0] = ("macro_for", p[2], p[6], p[11])


def p_syntax_stmt_if(p):
    """syntax_stmt : IF syntax_cond COLON NEWLINE INDENT syntax_stmts DEDENT"""
    # If in a template, no else
    p[0] = ("macro_if", p[2], p[6], [])


def p_syntax_stmt_if_else(p):
    """syntax_stmt : IF syntax_cond COLON NEWLINE INDENT syntax_stmts DEDENT ELSE COLON NEWLINE INDENT syntax_stmts DEDENT"""  # noqa: E501
    # If with else in a template
    p[0] = ("macro_if", p[2], p[6], p[12])


def p_syntax_cond(p):
    """syntax_cond : condition"""
    # Condition written in the template: running > 0.0
    p[0] = p[1]


def p_syntax_cond_hole(p):
    """syntax_cond : LBRACE ID RBRACE"""
    # Condition passed by the caller: if {cond}:
    p[0] = ("hole", p[2])


def p_syntax_stmt_splice(p):
    """syntax_stmt : LBRACE ID RBRACE ELLIPSIS NEWLINE"""
    # The caller's block, spliced in: {body}...
    p[0] = ("macro_splice", p[2])


def p_syntax_stmt_param(p):
    """syntax_stmt : ID COLON NEWLINE INDENT syntax_stmts DEDENT"""
    # What a word means inside the caller's block, like Racket's
    # syntax-parameterize
    # Example:
    #   break:
    #       running = 0.0
    p[0] = ("macro_param", p[1], p[5])


def p_statement_macro_block(p):
    """statement : MACRO_BLOCK LPAREN macro_args RPAREN COLON NEWLINE INDENT for_body DEDENT"""  # noqa: E501
    # Use of a macro taking a block, the lexer rewrites while x < 3.0: as
    # while(x < 3.0):
    # Returns:
    #   ("macro_block", name, args + [block], lineno)
    p[0] = ("macro_block", p[1], p[3] + [p[8]], p.lineno(1))


def p_for_statement_macro_block(p):
    """for_statement : MACRO_BLOCK LPAREN macro_args RPAREN COLON NEWLINE INDENT for_body DEDENT"""  # noqa: E501
    # A block macro inside a top level for loop's body
    p[0] = ("for_macro_block", p[1], p[3] + [p[8]], p.lineno(1))


def p_func_body_stmt_macro_block(p):
    """func_body_stmt : MACRO_BLOCK LPAREN macro_args RPAREN COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # A block macro in a function body (while), its block a loop body
    p[0] = ("body_macro_block", p[1], p[3] + [p[8]])


def p_func_loop_stmt_macro_block(p):
    """func_loop_stmt : MACRO_BLOCK LPAREN macro_args RPAREN COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # A block macro inside a loop in a function body
    p[0] = ("loop_macro_block", p[1], p[3] + [p[8]])


def p_func_loop_stmt_word(p):
    """func_loop_stmt : ID NEWLINE"""
    # A word alone in a function's loop body (break)
    p[0] = ("for_word", p[1])


def p_macro_args_empty(p):
    """macro_args : """
    # Block macro use with no arguments
    p[0] = []


def p_macro_args_single(p):
    """macro_args : macro_arg"""
    # First argument of a block macro use
    p[0] = [p[1]]


def p_macro_args_multi(p):
    """macro_args : macro_args COMMA macro_arg"""
    # Each further argument
    p[0] = p[1] + [p[3]]


def p_macro_arg(p):
    """macro_arg : func_expr
                 | condition"""
    # An argument, an expression or a condition (x < 3.0)
    p[0] = p[1]


def p_for_statement_word(p):
    """for_statement : ID NEWLINE"""
    # A word alone, given a meaning by an enclosing block macro (break)
    p[0] = ("for_word", p[1])


def p_syntax_holes_single(p):
    """syntax_holes : LBRACE ID RBRACE"""
    # First hole of a call shaped macro: {f}
    p[0] = [p[2]]


def p_syntax_holes_multi(p):
    """syntax_holes : syntax_holes COMMA LBRACE ID RBRACE"""
    # Each further hole: , {x}
    p[0] = p[1] + [p[4]]


def p_syntax_holes_rest(p):
    """syntax_holes : LBRACE ID RBRACE ELLIPSIS
                    | syntax_holes COMMA LBRACE ID RBRACE ELLIPSIS"""
    # A last hole taking the rest of the arguments: {m}...
    if len(p) == 5:
        p[0] = [("rest", p[2])]
    else:
        p[0] = p[1] + [("rest", p[4])]


def p_factor_hole(p):
    """factor      : LBRACE ID RBRACE
       func_factor : LBRACE ID RBRACE"""
    # Macro hole, filled in by expand_macros
    p[0] = ("hole", p[2])


def p_factor_hole_for(p):
    """factor      : FOR LBRACE ID RBRACE COLON TYPE LPAREN func_expr RPAREN ARROW func_expr
       func_factor : FOR LBRACE ID RBRACE COLON TYPE LPAREN func_expr RPAREN ARROW func_expr"""  # noqa: E501
    # Loop variable given by the macro caller: for {i} : ℕ({n}) → {body}
    p[0] = ("for_expr", ("hole", p[3]), p[8], p[11])


def p_factor_hole_index(p):
    """factor      : LBRACE ID RBRACE LBRACKET multi_index_list RBRACKET
       func_factor : LBRACE ID RBRACE LBRACKET multi_index_list RBRACKET"""
    # Indexing a macro hole: {A}[0], {A}[k, j]
    items = p[5]
    if len(items) == 1 and items[0][0] == "index_item":
        p[0] = ("index", ("hole", p[2]), items[0][1])
    else:
        p[0] = ("indexN", ("hole", p[2]), items)


def p_factor_hole_call(p):
    """factor      : LBRACE ID RBRACE LPAREN func_args RPAREN
       func_factor : LBRACE ID RBRACE LPAREN func_args RPAREN"""
    # Calling a macro hole: {f}(x)
    p[0] = ("call", ("hole", p[2]), p[5])


def p_func_body_stmts_single(p):
    """func_body_stmts : func_body_stmt"""
    p[0] = [p[1]] if p[1] else []


def p_func_body_stmts_multi(p):
    """func_body_stmts : func_body_stmts func_body_stmt"""
    p[0] = p[1] + ([p[2]] if p[2] else [])


def p_func_body_stmt_assign(p):
    """func_body_stmt : ID EQUALS func_expr NEWLINE"""
    # Simple assignment: x = expr
    p[0] = ("body_assign", p[1], p[3])


def p_func_body_stmt_decl(p):
    """func_body_stmt : ID COLON type_spec EQUALS func_expr NEWLINE"""
    # Typed declaration: x : R = expr
    p[0] = ("body_decl", p[1], p[3], p[5])


def p_func_body_stmt_zeros_decl(p):
    """func_body_stmt : ID COLON type_spec NEWLINE"""
    # Type annotation for an accumulation target.
    # Example:
    # A : ℝ[m, n]

    p[0] = ("body_zeros_decl", p[1], p[3])


def p_func_body_stmt_empty(p):
    """func_body_stmt : NEWLINE"""
    p[0] = None


def p_func_body_stmt_call(p):
    """func_body_stmt : ID LPAREN func_args RPAREN NEWLINE"""
    # Standalone function call inside a function body.
    # Examples:
    #   print(x)
    # Parameters:
    #   p[1] — function name
    #   p[3] — list of argument expressions
    # Returns:
    #   ("body_call", function_name, arguments)
    p[0] = ("body_call", p[1], p[3])


def p_func_body_stmt_if_return(p):
    """func_body_stmt : IF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT"""  # noqa: E501
    # Early-return, no else branch.
    # if cond:
    #   return expr

    # Parameters:
    # p[2]  — condition node (cond_gt, cond_lt, …)
    # p[7]  — return expression
    # Returns:
    #  ("body_if_return", cond, return_expr)
    p[0] = ("body_if_return", p[2], p[7])


def p_func_body_stmt_if_else_return(p):
    """func_body_stmt : IF condition COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT ELSE COLON NEWLINE INDENT RETURN func_expr NEWLINE DEDENT"""  # noqa: E501
    # Both branches return immediately.

    # Parameters:
    # p[2]  — condition node
    # p[7]  — then-branch return expression
    # p[15] — else-branch return expression
    # Returns:
    #  ("body_if_else_return", cond, then_expr, else_expr)
    p[0] = ("body_if_else_return", p[2], p[7], p[15])


def p_func_body_stmt_if_else(p):
    """func_body_stmt : IF condition COLON NEWLINE INDENT func_body_stmts DEDENT ELSE COLON NEWLINE INDENT func_body_stmts DEDENT"""  # noqa: E501
    # if/else block with statements in both branches.
    # Used when branches assign to a variable and the return is at the end of
    # the function.
    # Example:
    #   if x > 0:
    #       y = x * x
    #   else:
    #       y = -x

    # Parameters:
    # p[2]  — condition node
    # p[6]  — then-branch statement list
    # p[12] — else-branch statement list
    # Returns:
    #  ("body_if_else", cond, then_stmts, else_stmts)
    p[0] = ("body_if_else", p[2], p[6], p[12])


def p_func_body_stmt_if_only(p):
    """func_body_stmt : IF condition COLON NEWLINE INDENT func_body_stmts DEDENT"""  # noqa: E501
    # One-sided conditional: executes then_stmts only when cond is True.
    # Example:
    #   if y < -1:
    #       y = -1
    # Parameters:
    # p[2] — condition node
    # p[6] — then-branch statement list
    # Returns:
    #  ("body_if", cond, then_stmts)
    p[0] = ("body_if", p[2], p[6])


# Conditions:
#   Boolean comparisons between two func_expr values.
#   Each rule produces a 3-tuple: (tag, left_expr, right_expr).
#   condition_to_expr() in ast_utils.py converts these to Python
#   operator strings.

# Parameters:
#   p[1] — left-hand expression
#   p[3] — right-hand expression.


def p_loop_var_list_single(p):
    """loop_var_list : ID"""
    # Single loop variable: for i.
    # Parameters:
    # p[1] — loop variable name
    # Returns:
    #  [name]
    p[0] = [p[1]]


def p_loop_var_list_multi(p):
    """loop_var_list : loop_var_list ID"""
    # Append next loop variable: for i j k.
    # Parameters:
    # p[1] — existing variable list
    # p[2] — next variable name
    # Returns:
    #  [name, ...]
    p[0] = p[1] + [p[2]]


def p_func_body_stmt_for_implicit(p):
    """func_body_stmt : FOR loop_var_list COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # Implicit for loop with multiple loop variables.
    # Example 1 (+=):
    # A : ℝ[2, 2] = [[1, 2], [3, 4]]
    # B : ℝ[2, 2] = [[0, 1], [1, 0]]
    # C : ℝ[2, 2]
    # for i j k:
    #     C[i, j] += A[i, k] * B[k, j]
    #
    # Example 2 (=):
    # x: R[4] = [1, 2, 3, 4]
    # y: R[4] = [0, 5, 6, 7]
    # results : ℝ[n, m]
    # for i j:
    #    results[i, j] = u[i] * v[j]
    #
    # Parameters:
    # p[2] — loop variable list [i, j, k]
    # p[6] — loop body statements
    #
    # Returns:
    #  if body_for_accum:
    #       ("body_for_accum", loop_vars, loop_body)
    #  if body_for_map:
    #       ("body_for_map", loop_vars, loop_body)
    loop_vars = p[2]
    loop_body = p[6]

    has_pluseq = any(stmt and stmt[0] == "loop_index_pluseq"
                     for stmt in loop_body)
    has_assign = any(stmt and stmt[0] == "loop_index_assign_nd"
                     for stmt in loop_body)
    if has_pluseq:
        p[0] = ("body_for_accum", loop_vars, loop_body)
    if has_assign:
        p[0] = ("body_for_map", loop_vars, loop_body)


def p_func_body_stmt_for_range(p):
    """func_body_stmt : FOR ID COLON TYPE LPAREN func_expr RPAREN NEWLINE INDENT func_loop_body DEDENT
                      | FOR ID COLON TYPE LPAREN func_expr RPAREN COLON NEWLINE INDENT func_loop_body DEDENT
                      | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN NEWLINE INDENT func_loop_body DEDENT
                      | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # Explicit range for loop in a function body.
    # for i: ℕ(end) or for i: ℕ(start, end)
    # Example:
    #   for i: ℕ(n): implicit start of 0.
    #       total += i
    #   for i: ℕ(low, high):
    #       total += arr[i]
    # Parameters:
    # p[2] — loop variable name
    # p[6] — end expression (1-arg form) or start expression (2-arg form)
    # p[8] — end expression (2-arg form only)
    # p[10..13] — func_loop_body statements
    #             (position shifts with each alternative)
    # Returns:
    #   ("body_for_range", var, start_expr, end_expr, loop_body)
    zero = ("num", 0)
    n = len(p)
    if n == 12:
        p[0] = ("body_for_range", p[2], zero, p[6], p[10])
    elif n == 13:
        p[0] = ("body_for_range", p[2], zero, p[6], p[11])
    elif n == 14:
        p[0] = ("body_for_range", p[2], p[6], p[8], p[12])
    else:
        p[0] = ("body_for_range", p[2], p[6], p[8], p[13])


def p_func_body_stmt_for(p):
    """func_body_stmt : FOR ID COLON NEWLINE INDENT func_loop_body DEDENT"""
    # for k:
    #     loop_body
    loop_var = p[2]
    loop_body = p[6]
    indexed_arrays = []
    for stmt in loop_body:
        if stmt:
            indexed_arrays.extend(find_indexed_arrays(stmt, loop_var))
    p[0] = ("body_for", loop_var, loop_body, indexed_arrays)


def p_condition_eq(p):
    """condition : func_expr EQEQ func_expr"""
    # Example:
    # left == right
    # Returns:
    #   ("cond_eq", left, right)
    p[0] = ("cond_eq", p[1], p[3])


def p_condition_neq(p):
    """condition : func_expr NEQ func_expr"""
    # Example:
    # left != right
    # Returns:
    #   ("cond_neq", left, right)
    p[0] = ("cond_neq", p[1], p[3])


def p_condition_lt(p):
    """condition : func_expr LT func_expr"""
    # Example:
    # left < right
    # Returns:
    #   ("cond_lt", left, right)
    p[0] = ("cond_lt", p[1], p[3])


def p_condition_gt(p):
    """condition : func_expr GT func_expr"""
    # Example:
    # left > right
    # Returns:
    #   ("cond_gt", left, right)
    p[0] = ("cond_gt", p[1], p[3])


def p_condition_leq(p):
    """condition : func_expr LEQ func_expr"""
    # Example:
    # left <= right
    # Returns:
    #   ("cond_leq", left, right)
    p[0] = ("cond_leq", p[1], p[3])


def p_condition_geq(p):
    """condition : func_expr GEQ func_expr"""
    # Example:
    # left >= right
    # Returns:
    #   ("cond_geq", left, right)
    p[0] = ("cond_geq", p[1], p[3])


def p_statement_function_with_loop(p):
    """statement : DEF ID LPAREN params RPAREN COLON type_spec COLON NEWLINE INDENT func_init FOR ID COLON NEWLINE INDENT func_loop_body DEDENT NEWLINE RETURN func_expr DEDENT"""  # noqa: E501
    # def funcname(params): return_type:
    #     init_stmts
    #     for i:
    #         loop_body
    #     return expr
    name = p[2]
    params = p[4]
    return_type = p[7]
    init_stmts = p[11]  # After first INDENT
    loop_var = p[13]  # FOR ID
    loop_body = p[17]  # After second INDENT
    final_expr = p[21]  # After RETURN

    # Find arrays indexed by loop var to determine iteration count at runtime
    indexed_arrays = []
    for stmt in loop_body:
        if stmt:
            indexed_arrays.extend(find_indexed_arrays(stmt, loop_var))

    func_def = {
        "params": params,
        "return_type": return_type,
        "has_loop": True,
        "init_stmts": init_stmts,
        "loop_var": loop_var,
        "loop_indexed_arrays": indexed_arrays,  # Store for runtime inference
        "loop_body": loop_body,
        "body": final_expr
    }

    define_symbol(name, "function", func_def)
    p[0] = ("func_def", name)


def p_func_init_empty(p):
    """func_init : """
    p[0] = []


def p_func_init_multi(p):
    """func_init : func_init func_init_stmt"""
    p[0] = p[1] + ([p[2]] if p[2] else [])


def p_func_init_stmt_assign(p):
    """func_init_stmt : ID EQUALS func_expr NEWLINE"""
    p[0] = ("init_assign", p[1], p[3])


def p_func_init_stmt_empty(p):
    """func_init_stmt : NEWLINE"""
    p[0] = None


def p_func_loop_body_empty(p):
    """func_loop_body : """
    p[0] = []


def p_func_loop_body_multi(p):
    """func_loop_body : func_loop_body func_loop_stmt"""
    p[0] = p[1] + ([p[2]] if p[2] else [])


def p_func_loop_stmt_decl(p):
    """func_loop_stmt : ID COLON type_spec EQUALS func_expr NEWLINE"""
    # Declaration inside a function loop body
    # Example:
    # for i:
    #   curr: ℝ = arr[i]
    # Parameters:
    #   p[1] - variable name
    #   p[3] - data type
    #   p[5] - right hand side expression
    # Returns:
    #   ("loop_decl", name, type_spec, rhs)
    p[0] = ("loop_decl", p[1], p[3], p[5])


def p_func_loop_stmt_assign(p):
    """func_loop_stmt : ID EQUALS func_expr NEWLINE"""
    # Assignment inside a loop body
    # Example:
    # for i:
    #   cur = arr[i]
    # Parameters:
    # p[1] — variable name
    # p[3] — right hand side expression
    # Returns:
    #   ("loop_assign", name, rhs)
    p[0] = ("loop_assign", p[1], p[3])


def p_func_loop_stmt_pluseq(p):
    """func_loop_stmt : ID PLUSEQ func_expr NEWLINE"""
    # Accumulation inside a loop body.
    # Example:
    #   total += arr[i]
    # Parameters:
    # p[1] — variable name
    # p[3] — right hand side expression
    # Returns:
    #   ("loop_pluseq", name, rhs)
    p[0] = ("loop_pluseq", p[1], p[3])


def p_func_loop_stmt_if(p):
    """func_loop_stmt : IF condition COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # One side conditional inside a loop body.
    # Example:
    # for i:
    #   if arr[i] > 0.0:
    #       total += arr[i]
    # Parameters:
    # p[2] — condition expression
    # p[6] — then branch in loop body
    # Returns:
    #   ("loop_if", condition, then_body)
    p[0] = ("loop_if", p[2], p[6])


def p_func_loop_stmt_if_else(p):
    """func_loop_stmt : IF condition COLON NEWLINE INDENT func_loop_body DEDENT ELSE COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # If-else conditional inside a loop body.
    # Example:
    # for i:
    #   if arr[i] > 0.0:
    #       total += arr[i]
    #   else:
    #       total += 0.0 - arr[i]
    # Parameters:
    # p[2]  — condition expression
    # p[6]  — then-branch loop body
    # p[12] — else-branch loop body
    # Returns:
    #   ("loop_if_else", condition, then_body, else_body)
    p[0] = ("loop_if_else", p[2], p[6], p[12])


def p_func_loop_stmt_for_range(p):
    """func_loop_stmt : FOR ID COLON TYPE LPAREN func_expr RPAREN NEWLINE INDENT func_loop_body DEDENT
                      | FOR ID COLON TYPE LPAREN func_expr RPAREN COLON NEWLINE INDENT func_loop_body DEDENT
                      | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN NEWLINE INDENT func_loop_body DEDENT
                      | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN COLON NEWLINE INDENT func_loop_body DEDENT"""  # noqa: E501
    # Explicit range nested for loop inside a loop body.
    # Inner loop iterates over an explicit/variable range.
    # Example:
    # for i: ℕ(n):
    #   for j: ℕ(i, 10):
    #       total += j
    # Parameters:
    # p[2] — loop variable name
    # p[6] — end expression (1-arg form) or start expression (2-arg form)
    # p[8] — end expression (2-arg form only)
    # p[10..13] — func_loop_body statements
    #             (position shifts with each alternative)
    # Returns:
    #   ("loop_for_range", var, start_expr, end_expr, loop_body)
    zero = ("num", 0)
    n = len(p)
    if n == 12:
        p[0] = ("loop_for_range", p[2], zero, p[6], p[10])
    elif n == 13:
        p[0] = ("loop_for_range", p[2], zero, p[6], p[11])
    elif n == 14:
        p[0] = ("loop_for_range", p[2], p[6], p[8], p[12])
    else:
        p[0] = ("loop_for_range", p[2], p[6], p[8], p[13])


def p_func_loop_stmt_empty(p):
    """func_loop_stmt : NEWLINE"""
    p[0] = None


def p_func_loop_stmt_call(p):
    """func_loop_stmt : ID LPAREN func_args RPAREN NEWLINE"""
    # Standalone function call inside a loop body.
    # Examples:
    #   arr: ℝ[2] = [1, 2]
    #   for i:ℕ(2):
    #       print(arr[i])
    # Parameters:
    #   p[1] — function name
    #   p[3] — list of argument expressions
    # Returns:
    #   ("loop_call", function_name, arguments)
    p[0] = ("loop_call", p[1], p[3])


def p_statement_decl(p):
    """statement : ID COLON type_spec EQUALS expr NEWLINE"""
    # NEWLINE forces to parse the full expression on one line before reducing
    # the statement.
    name = p[1]
    type_spec = p[3]
    expr_ast = p[5]  # This is now an AST, not an evaluated value

    if isinstance(type_spec, tuple) and type_spec[0] == "unit_typed":
        # Dimensional declaration:
        # x : T ← [unit] = expr
        base_type, unit_ast = type_spec[1], type_spec[2]
        p[0] = ("unit_decl", name, base_type, unit_ast, expr_ast, p.lineno(1))
        return

    # Return AST node for declaration (evaluation happens later)
    # Include line number for error reporting
    p[0] = ("decl", name, type_spec, expr_ast, p.lineno(1))


def p_unit_list_single(p):
    """unit_list : unit_term"""
    # Unit list inside a dim decl ``← [...]``
    # Example:
    #   [kg]
    # Parameters:
    #   p[1] - one ("base", exponent) pair
    # Returns:
    #   [("kg", 1)]
    p[0] = [p[1]]


def p_unit_list_multi(p):
    """unit_list : unit_list COMMA unit_term"""
    # Left recursive accumulation of comma separated unit terms.
    #   [m, kg, s**-2]   (i.e. m · kg · s⁻²)
    # Parameters:
    #   p[1] - unit list parsed starting from left.
    #   p[3] - next ("base", exponent) pair to append
    # Returns:
    #   [("m", 1), ("kg", 1), ("s", -2)]
    p[0] = p[1] + [p[3]]


def p_unit_term_base(p):
    """unit_term : ID"""
    # Base unit (exponent value is 1).
    # Example:
    #   [kg]
    # Parameters:
    #   p[1] - Unit name
    # Returns:
    #   ("kg", 1)
    p[0] = (p[1], 1)


def p_unit_term_pow(p):
    """unit_term : ID POWER NUMBER"""
    # Base unit with an explicit positive integer power.
    # Example:
    #   m**2
    # Parameters:
    #   p[1] - Unit name
    #   p[3] - Integer exponent
    # Returns:
    #   ("m", 2)
    p[0] = (p[1], int(p[3]))


def p_unit_term_pow_neg(p):
    """unit_term : ID POWER MINUS NUMBER"""
    # Base unit with an explicit negative integer power.
    # Example:
    #   s**-2
    # Parameters:
    #   p[1] - the unit name
    #   p[4] - the exponent magnitude (NUMBER token, coerced to int)
    # Returns:
    #   ("s", -2)
    p[0] = (p[1], -int(p[4]))


def p_statement_assign(p):
    """statement : ID EQUALS expr"""
    name = p[1]
    expr_ast = p[3]  # This is now an AST

    # Return AST node for assignment (evaluation happens later)
    # Include line number for error reporting
    p[0] = ("assign", name, expr_ast, p.lineno(1))


def p_statement_expr(p):
    """statement : expr"""
    # Return AST node for standalone expression (evaluation happens later)
    # Include line number for error reporting
    p[0] = ("expr", p[1], p.lineno(1))


def p_statement_empty(p):
    """statement : NEWLINE"""
    global print_separator
    if p[1] >= 2:
        print_separator = True
    p[0] = None


def p_statement_if_else(p):
    """statement : IF condition COLON NEWLINE INDENT for_body DEDENT ELSE COLON NEWLINE INDENT for_body DEDENT"""  # noqa: E501
    # Program-level if/else (body uses for_statement rules)
    p[0] = ("if_else", p[2], p[6], p[12])


def p_statement_if_only(p):
    """statement : IF condition COLON NEWLINE INDENT for_body DEDENT"""
    # Program-level if without else
    p[0] = ("if_only", p[2], p[6])


def p_statement_for_range(p):
    """statement : FOR ID COLON TYPE LPAREN func_expr RPAREN NEWLINE INDENT for_body DEDENT
                 | FOR ID COLON TYPE LPAREN func_expr RPAREN COLON NEWLINE INDENT for_body DEDENT
                 | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN NEWLINE INDENT for_body DEDENT
                 | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN COLON NEWLINE INDENT for_body DEDENT"""  # noqa: E501
    # Top-level for loop with explicit range: for i: ℕ(end) or
    # for i: ℕ(start, end).
    # Example:
    #   for i: ℕ(10):
    #       total += i
    #   for i: ℕ(start, end):
    #       total += i
    # Parameters:
    # p[2]        — loop variable name
    # p[6]        — end expression (1-arg form) or start expression
    #             (2-arg form)
    # p[8]        — end expression (2-arg form only)
    # p[10..13]   — for_body statements
    # p.lineno(1) — source line number of the FOR keyword, for error reporting
    # Returns:
    #   ("for_loop_range", var, start_expr, end_expr, body_stmts, lineno)
    zero = ("num", 0)
    n = len(p)
    if n == 12:  # ℕ(n) no colon
        p[0] = ("for_loop_range", p[2], zero, p[6], p[10], p.lineno(1))
    elif n == 13:  # ℕ(n):
        p[0] = ("for_loop_range", p[2], zero, p[6], p[11], p.lineno(1))
    elif n == 14:  # ℕ(start, end) no colon
        p[0] = ("for_loop_range", p[2], p[6], p[8], p[12], p.lineno(1))
    else:  # ℕ(start, end):
        p[0] = ("for_loop_range", p[2], p[6], p[8], p[13], p.lineno(1))


def p_statement_for(p):
    """statement : FOR ID COLON NEWLINE INDENT for_body DEDENT"""
    # Top-level for loop over a single variable.
    # The iteration count is inferred when generating torch code from array
    # usage inside the body.
    # Example:
    #   for i:
    #       total += arr[i]
    # Parameters:
    # p[2] — loop variable name
    # p[6] — list of for_statement nodes inside the loop body
    # Returns:
    #   ("for_loop", loop_var, body_statements, indexed_arrays, lineno)
    loop_var = p[2]
    body_statements = p[6]

    # Arrays length determines the iteration count.
    indexed_arrays = []
    for stmt in body_statements:
        if stmt:

            # lhs of indexed-assignment statements (b[i] = expr) added directly
            if stmt[0] == "for_index_assign":
                indexed_arrays.append(stmt[1])
            # Arrays read via loop variable (arr[i]) found recursively
            indexed_arrays.extend(find_indexed_arrays(stmt, loop_var))

    # Return AST node - iteration count will be determined during evaluation
    # Include line number for error reporting
    p[0] = ("for_loop", loop_var, body_statements, indexed_arrays, p.lineno(1))


def p_for_body_empty(p):
    """for_body : """
    p[0] = []


def p_for_body_multi(p):
    """for_body : for_body for_statement"""
    p[0] = p[1] + ([p[2]] if p[2] is not None else [])


def p_for_statement_decl(p):
    """for_statement : ID COLON type_spec EQUALS func_expr NEWLINE"""
    # Declaration inside a loop body
    # Example:
    # for i:
    #   curr: ℝ = arr[i]
    # Parameters:
    #   p[1] - variable name
    #   p[3] - data type
    #   p[5] - right hand side expression
    # Returns:
    #   ("for_decl", name, type_spec, rhs)
    p[0] = ("for_decl", p[1], p[3], p[5])


def p_for_statement_assign(p):
    """for_statement : ID EQUALS func_expr NEWLINE"""
    # Store as AST to be evaluated later
    p[0] = ("for_assign", p[1], p[3])


def p_for_statement_pluseq(p):
    """for_statement : ID PLUSEQ func_expr NEWLINE"""
    # Store as AST: x += expr becomes x = x + expr
    p[0] = ("for_pluseq", p[1], p[3])


def p_for_statement_call(p):
    """for_statement : ID LPAREN func_args RPAREN NEWLINE"""
    # Store function call as AST
    p[0] = ("for_call", p[1], p[3])


def p_for_statement_for_range(p):
    """for_statement : FOR ID COLON TYPE LPAREN func_expr RPAREN NEWLINE INDENT for_body DEDENT
                     | FOR ID COLON TYPE LPAREN func_expr RPAREN COLON NEWLINE INDENT for_body DEDENT
                     | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN NEWLINE INDENT for_body DEDENT
                     | FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN COLON NEWLINE INDENT for_body DEDENT"""  # noqa: E501
    # Explicit range for loop nested inside a top level for body.
    # Same four variants as p_statement_for_range.
    # Example:
    # for i: ℕ(10):
    #   for j: ℕ(i, 10):
    #       total += j
    # Parameters:
    # p[2]        — loop variable name
    # p[6]        — end expression (1-arg form) or start expression
    #             (2-arg form)
    # p[8]        — end expression (2-arg form only)
    # p[10..13]   — for_body statements
    # p.lineno(1) — source line number of the FOR keyword, for error reporting
    # Returns:
    #   ("for_loop_range", var, start_expr, end_expr, body_stmts, lineno)
    zero = ("num", 0)
    n = len(p)
    if n == 12:
        p[0] = ("for_loop_range", p[2], zero, p[6], p[10], p.lineno(1))
    elif n == 13:
        p[0] = ("for_loop_range", p[2], zero, p[6], p[11], p.lineno(1))
    elif n == 14:
        p[0] = ("for_loop_range", p[2], p[6], p[8], p[12], p.lineno(1))
    else:
        p[0] = ("for_loop_range", p[2], p[6], p[8], p[13], p.lineno(1))


def p_for_statement_if_only(p):
    """for_statement : IF condition COLON NEWLINE INDENT for_body DEDENT"""
    # One-sided if inside a top-level for body or if branch.
    # Example:
    #   for i:
    #       if arr[i] > 0.0:
    #           total += arr[i]
    # Parameters:
    # p[2] — condition node
    # p[6] — then-branch for_body statements
    # Returns:
    #   ("for_if", condition, then_body)
    p[0] = ("for_if", p[2], p[6])


def p_for_statement_if_else(p):
    """for_statement : IF condition COLON NEWLINE INDENT for_body DEDENT ELSE COLON NEWLINE INDENT for_body DEDENT"""  # noqa: E501
    # If-else inside a top-level for body or if branch.
    # Example:
    #   for i:
    #       if arr[i] > 0.0:
    #           total += arr[i]
    #       else:
    #           total += 0.0 - arr[i]
    # Parameters:
    # p[2]  — condition node
    # p[6]  — then-branch for_body statements
    # p[12] — else-branch for_body statements
    # Returns:
    #   ("for_if_else", condition, then_body, else_body)
    p[0] = ("for_if_else", p[2], p[6], p[12])


def p_for_statement_for(p):
    """for_statement : FOR ID COLON NEWLINE INDENT for_body DEDENT"""
    # Implicit-range for loop nested inside a for_body.
    # Range is inferred from arrays indexed by loop_var in the body.
    # Example:
    #   for i:
    #       for j:
    #           total += arr[j]
    # Parameters:
    # p[2] — loop variable name
    # p[6] — for_body statements
    # Returns:
    #   ("for_loop", loop_var, body_stmts, indexed_arrays, lineno)
    loop_var = p[2]
    body_stmts = p[6]
    indexed_arrays = []
    for stmt in body_stmts:
        if stmt:
            if stmt[0] == "for_index_assign":
                indexed_arrays.append(stmt[1])
            indexed_arrays.extend(find_indexed_arrays(stmt, loop_var))
    p[0] = ("for_loop", loop_var, body_stmts, indexed_arrays, p.lineno(1))


def p_for_statement_empty(p):
    """for_statement : NEWLINE"""
    p[0] = None


# Parameters
def p_params_empty(p):
    """params : """
    p[0] = []


def p_params_single(p):
    """params : ID COLON type_spec"""
    p[0] = [(p[1], p[3])]


def p_params_multi(p):
    """params : ID COLON type_spec COMMA params"""
    p[0] = [(p[1], p[3])] + p[5]


# Function Expression (AST nodes)
def p_func_expr_plus(p):
    """func_expr : func_expr PLUS func_term"""
    p[0] = ("add", p[1], p[3])


def p_func_expr_minus(p):
    """func_expr : func_expr MINUS func_term"""
    p[0] = ("sub", p[1], p[3])


def p_func_expr_term(p):
    """func_expr : func_term"""
    p[0] = p[1]


def p_func_term_times(p):
    """func_term : func_term TIMES func_power
                 | func_term DIVIDE func_power
                 | func_term INTDIV func_power
                 | func_term MOD func_power
                 | func_term MATMUL func_power"""
    if p[2] == "*":
        p[0] = ("mul", p[1], p[3])
    elif p[2] == "/":
        p[0] = ("div", p[1], p[3])
    elif p[2] == "//":
        p[0] = ("intdiv", p[1], p[3])
    elif p[2] == "%":
        p[0] = ("mod", p[1], p[3])
    else:  # @
        p[0] = ("matmul", p[1], p[3])


def p_func_term_power(p):
    """func_term : func_power"""
    p[0] = p[1]


def p_func_power_pow(p):
    """func_power : func_factor POWER func_power"""
    p[0] = ("pow", p[1], p[3])


def p_func_power_neg(p):
    """func_power : MINUS func_power"""
    p[0] = ("neg", p[2])


def p_func_power_factor(p):
    """func_power : func_factor"""
    p[0] = p[1]


def p_func_factor_number(p):
    """func_factor : NUMBER"""
    p[0] = ("num", p[1])


def p_func_factor_complex(p):
    """func_factor : COMPLEX"""
    p[0] = ("complex", p[1])


def p_func_factor_id(p):
    """func_factor : ID"""
    p[0] = ("var", p[1])


def p_func_factor_group(p):
    """func_factor : LPAREN func_expr RPAREN"""
    p[0] = p[2]


def p_func_factor_call(p):
    """func_factor : ID LPAREN func_args RPAREN"""
    p[0] = ("call", p[1], p[3])


def p_func_factor_call_index(p):
    """func_factor : ID LPAREN func_args RPAREN LBRACKET func_expr RBRACKET"""
    # Indexing a function call result: grad(H, x)[0]
    p[0] = ("call_index", p[1], p[3], p[6])


def p_func_factor_chain_index(p):
    """func_factor : func_factor LBRACKET func_expr RBRACKET"""
    # Chain indexing: A[i][k], B[k][j], etc.
    p[0] = ("chain_index", p[1], p[3])


def p_func_factor_array(p):
    """func_factor : LBRACKET func_elements RBRACKET"""
    # Array literal in function body: [1.0, 2.0, 3.0]
    p[0] = ("array", p[2])


def p_func_factor_imaginary(p):
    """func_factor : IMAGINARY"""
    # Imaginary unit i
    p[0] = ("imaginary", )


def p_func_factor_for_expr_range(p):
    """func_factor : FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN ARROW func_expr"""  # noqa: E501
    # Ranged for inside a function body with explicit start and end.
    # Iterates the loop variable over range(start, end) with exclusive end.
    # Example:
    #   for i : ℕ(1, n) -> cos(i * 0.5)
    # Parameters:
    # p[2]  — loop variable name
    # p[6]  — start expression (inclusive)
    # p[8]  — end expression (exclusive)
    # p[11] — body expression evaluated for each i
    # Returns:
    #   ("for_expr_range", var, start_expr, end_expr, body_expr)
    p[0] = ("for_expr_range", p[2], p[6], p[8], p[11])


def p_func_factor_for_expr(p):
    """func_factor : FOR ID COLON TYPE LPAREN func_expr RPAREN ARROW func_expr"""  # noqa: E501
    # Explicit size for-expression inside a function body.
    # Example:
    #   for i : ℕ(n)
    # Parameters:
    # p[2] — loop variable name
    # p[6] — size expression (n)
    # p[9] — body expression
    # Returns:
    #  ("for_expr", var, size_expr, body_expr)
    p[0] = ("for_expr", p[2], p[6], p[9])


def p_func_factor_for_expr_auto(p):
    """func_factor : FOR ID ARROW func_expr"""
    # Infer size for-expression inside a function body.
    # Example:
    #   for i -> arr[i] * 2.0
    loop_var = p[2]
    body_expr = p[4]
    indexed = find_indexed_arrays(body_expr, loop_var)
    if not indexed:
        raise SyntaxError(
            f"'for {loop_var} ->' body has no '{loop_var}'-indexed array to infer size from"  # noqa: E501
        )
    p[0] = ("for_expr", loop_var, ("call", "len", [("var", indexed[0])]),
            body_expr)


def p_func_elements_single(p):
    """func_elements : func_expr"""
    p[0] = [p[1]]


def p_func_elements_multi(p):
    """func_elements : func_expr COMMA func_elements"""
    p[0] = [p[1]] + p[3]


def p_func_args_empty(p):
    """func_args : """
    p[0] = []


def p_func_args_single(p):
    """func_args : func_expr"""
    p[0] = [p[1]]


def p_func_args_multi(p):
    """func_args : func_expr COMMA func_args"""
    p[0] = [p[1]] + p[3]


def p_func_args_splice(p):
    """func_args : LBRACE ID RBRACE ELLIPSIS
                 | LBRACE ID RBRACE ELLIPSIS COMMA func_args"""
    # In a macro template, the arguments a {m}... hole took
    # Example:
    #   zeros({m}...)
    p[0] = [("arg_splice", p[2])] + (p[6] if len(p) == 7 else [])


def p_expr_plus(p):
    """expr : expr PLUS term"""
    # Build AST node instead of immediate evaluation
    p[0] = ("add", p[1], p[3])


def p_expr_minus(p):
    """expr : expr MINUS term"""
    p[0] = ("sub", p[1], p[3])


def p_expr_term(p):
    """expr : term"""
    p[0] = p[1]


def p_term_binop(p):
    """term : term TIMES power
            | term DIVIDE power
            | term MOD power
            | term MATMUL power"""
    # Binary operations using ``*``, ``/``, ``%``, ``@`` symbols,
    # all left-associative at the same precedence level.
    # Example:
    #   a * b / c   ->   (a * b) / c
    #   a % b * c   ->   (a % b) * c
    # Parameters:
    #   p[1] - left term
    #   p[2] - operator token ("*", "/", "%", "@")
    #   p[3] - right factor
    # Returns:
    #   ("mul" | "div" | "mod" | "matmul" , left, right)
    if p[2] == "*":
        p[0] = ("mul", p[1], p[3])
    elif p[2] == "/":
        p[0] = ("div", p[1], p[3])
    elif p[2] == "%":
        p[0] = ("mod", p[1], p[3])
    else:  # @
        p[0] = ("matmul", p[1], p[3])


def p_term_power(p):
    """term : power"""
    p[0] = p[1]


def p_power_pow(p):
    """power : factor POWER power"""
    p[0] = ("pow", p[1], p[3])


def p_power_neg(p):
    """power : MINUS power"""
    p[0] = ("neg", p[2])


def p_power_factor(p):
    """power : factor"""
    p[0] = p[1]


# Factors
def p_term_factor(p):
    """term : factor"""
    # A term that is a single factor. No new AST node is created.
    p[0] = p[1]


def p_factor_nabla_call(p):
    """factor      : NABLA LPAREN args RPAREN
       func_factor : NABLA LPAREN func_args RPAREN"""
    # AST node for ``grad`` function call
    args = p[3]
    p[0] = ("call", "grad", args)


def p_factor_summation_call(p):
    """factor      : SUMMATION LPAREN args RPAREN
       func_factor : SUMMATION LPAREN func_args RPAREN"""
    # AST node for ``sum`` function call
    args = p[3]
    p[0] = ("call", "sum", args)


def p_factor_abs(p):
    """factor      : PIPE expr PIPE
       func_factor : PIPE func_expr PIPE"""
    # AST node for ``abs`` function call
    p[0] = ("call", "abs", [p[2]])


def p_factor_call(p):
    """factor : ID LPAREN args RPAREN"""
    # Return AST node for function call
    func_name = p[1]
    args = p[3]
    p[0] = ("call", func_name, args)


def p_factor_complex(p):
    """factor : COMPLEX"""
    # Return AST node for complex literal
    p[0] = ("complex", p[1])


def p_factor_number(p):
    """factor : NUMBER"""
    # Return AST node for number literal
    p[0] = ("num", p[1])


def p_factor_neg(p):
    """factor : MINUS factor"""
    # Return AST node for unary minus
    p[0] = ("neg", p[2])


def p_factor_id(p):
    """factor : ID"""
    # Return AST node for variable reference
    p[0] = ("var", p[1])


def p_factor_group(p):
    """factor : LPAREN expr RPAREN"""
    p[0] = p[2]


def p_factor_array(p):
    """factor : LBRACKET elements RBRACKET"""
    # Return AST node for array literal
    p[0] = ("array", p[2])


def p_factor_for_expr_range(p):
    """factor : FOR ID COLON TYPE LPAREN func_expr COMMA func_expr RPAREN ARROW func_expr"""  # noqa: E501
    # Ranged for-expression at program level with explicit start and end.
    # Iterates the loop variable over range(start, end) with exclusive end.
    # Example:
    #   cos_wave : ℝ[5] = for i : ℕ(1, 6) -> cos(i * 0.5)
    # Parameters:
    # p[2]  — loop variable name
    # p[6]  — start expression (inclusive)
    # p[8]  — end expression (exclusive)
    # p[11] — body expression evaluated for each i
    # Returns:
    #   ("for_expr_range", var, start_expr, end_expr, body_expr)
    p[0] = ("for_expr_range", p[2], p[6], p[8], p[11])


def p_factor_for_expr(p):
    """factor : FOR ID COLON TYPE LPAREN func_expr RPAREN ARROW func_expr"""
    # Explicit size for-expression at program level.
    # Example:
    #   for i : ℕ(n)
    # Parameters:
    # p[2] — loop variable name
    # p[6] — size expression (n)
    # p[9] — body expression
    # Returns:
    #  ("for_expr", var, size_expr, body_expr)
    p[0] = ("for_expr", p[2], p[6], p[9])


def p_factor_for_expr_auto(p):
    """factor : FOR ID ARROW func_expr"""
    # Infer size for-expression at program level.
    # Example:
    #   for i -> arr[i] * 2.0
    loop_var = p[2]
    body_expr = p[4]
    indexed = find_indexed_arrays(body_expr, loop_var)
    if not indexed:
        raise SyntaxError(
            f"'for {loop_var} ->' body has no '{loop_var}'-indexed array to infer size from"  # noqa: E501
        )
    p[0] = ("for_expr", loop_var, ("call", "len", [("var", indexed[0])]),
            body_expr)


def p_elements_single(p):
    """elements : expr"""
    p[0] = [p[1]]


def p_elements_multi(p):
    """elements : expr COMMA elements"""
    p[0] = [p[1]] + p[3]


def p_elements_newline(p):
    """elements : NEWLINE elements
                | elements NEWLINE"""
    # Allow newlines within array definitions
    if len(p) == 3:
        p[0] = p[2] if isinstance(p[2], list) else p[1]


# Function Arguments
def p_args_empty(p):
    """args : """
    p[0] = []


def p_args_single(p):
    """args : expr"""
    p[0] = [p[1]]


def p_args_multi(p):
    """args : expr COMMA args"""
    p[0] = [p[1]] + p[3]


def p_error(p):
    if p:
        raise SyntaxError(f"Syntax error at '{p.value}'")
    else:
        raise SyntaxError("Syntax error at EOF")


def p_solve_conds(p):
    """solve_conds : condition
                   | solve_conds COMMA condition"""
    # Comma-separated list of `lhs == rhs` equations in a `solve … where …`
    # block.
    if len(p) == 2:
        p[0] = [p[1]]
    else:
        p[0] = p[1] + [p[3]]


def p_solve_local(p):
    """solve_local : ID COLON type_spec EQUALS func_expr NEWLINE
                   | NEWLINE"""
    # local constant declaration inside a `solve … where:` block
    p[0] = None if len(p) == 2 else ("solve_local", p[1], p[3], p[5])


def p_solve_locals(p):
    """solve_locals :
                    | solve_locals solve_local"""
    # multiple local constants, extending from aove
    if len(p) == 1:
        p[0] = []
    else:
        p[0] = p[1] + ([p[2]] if p[2] is not None else [])


def p_solve_block_conds(p):
    """solve_block_conds : condition NEWLINE
                         | solve_block_conds condition NEWLINE
                         | solve_block_conds NEWLINE"""
    # One or more newline separated `lhs == rhs` equations.
    if p.slice[1].type == "solve_block_conds":
        p[0] = p[1] if len(p) == 3 else p[1] + [p[2]]
    else:
        p[0] = [p[1]]


def p_solve_block(p):
    """solve_block : solve_locals solve_block_conds"""
    # `solve_locals` in the block's local constants foprm
    eqs = p[2]
    p[0] = ("solve_block", p[1], eqs[0] if len(eqs) == 1 else eqs, None)


def p_solve_block_labeled(p):
    """solve_block_labeled : solve_locals ID COLON condition NEWLINE"""
    # `F : <equation>`
    # trailing equation carries the quantity's name
    # the dimension comes from the `where F : ℝ ← [unit] :` header.
    p[0] = ("solve_block", p[1], p[4], None)


def p_statement_solve(p):
    """statement : SOLVE id_list COLON type_spec WHERE solve_conds NEWLINE
                 | SOLVE id_list COLON type_spec EQUALS expr WHERE condition NEWLINE
                 | SOLVE id_list COLON type_spec WHERE COLON NEWLINE INDENT solve_block DEDENT
                 | SOLVE id_list COLON type_spec WHERE LBRACKET unit_list RBRACKET COLON NEWLINE INDENT solve_block DEDENT
                 | SOLVE id_list COLON type_spec WHERE ID COLON type_spec COLON NEWLINE INDENT solve_block_labeled DEDENT
    """  # noqa: E501
    # Solves equations for the unknowns, checked by the CIC kernel.
    # Example:
    #   solve x, y : ℤ where x + y == 10, x - y == 4
    #   solve x : ℤ = 4 where x*x == x + 12
    #   solve a : ℝ ← [m] where [kg, m, s**-2]:
    #       k : ℝ = 2.0
    #       k * a == 1
    # Returns:
    #   ("solve_decl", vars, type, [candidate] | None, [cond_eq], line), or
    #   ("solve_block", locals, cond_eq, unit | None) in place of [cond_eq]
    marker = p.slice[5].type  # token right after `type_spec`
    if marker == "EQUALS":  # verify form
        p[0] = ("solve_decl", p[2], p[4], [p[6]], [p[8]], p.lineno(1))
        return
    after_where = p.slice[6].type  # token after `WHERE`
    if after_where == "COLON":  # solve block
        p[0] = ("solve_decl", p[2], p[4], None, p[9], p.lineno(1))
    elif after_where == "LBRACKET":  # unitrs prestent
        blk = p[12]
        p[0] = ("solve_decl", p[2], p[4], None, ("solve_block", blk[1], blk[2],
                                                 p[7]), p.lineno(1))
    elif after_where == "ID" and p.slice[7].type == "COLON":
        blk, hdr = p[12], p[8]
        unit_ast = (hdr[2] if isinstance(hdr, tuple) and hdr
                    and hdr[0] == "unit_typed" else None)
        p[0] = ("solve_decl", p[2], p[4], None, ("solve_block", blk[1], blk[2],
                                                 unit_ast), p.lineno(1))
    else:  # just one where:
        p[0] = ("solve_decl", p[2], p[4], None, p[6], p.lineno(1))


# Symbolic types
def p_statement_symbol_decl(p):
    """statement : ID COLON SYMBOL NEWLINE"""
    # Declares symbolic variable using Sympy's Symbol
    # Example:
    #   x : Symbol
    # Parameters:
    #   p[1] — symbol name
    # Returns:
    #   ("symbol_decl", name)
    p[0] = ('symbol_decl', p[1])


def p_statement_function_decl(p):
    """statement : ID COLON FUNCTION NEWLINE"""
    # Declares symbolic funcion using Sympy's Function
    # Example:
    #   u : Function
    # Parameters:
    #   p[1] — function name
    # Returns:
    #   ("function_decl", name)
    p[0] = ('function_decl', p[1])


def p_id_list(p):
    """id_list : ID
               | id_list COMMA ID"""
    # Builds a list of identifiers separated by commas.
    # Used for multi-symbol and multi-function declarations.
    # Parameters:
    #   p[1] — single ID
    #   p[3] — next ID (multiple declarations)
    if len(p) == 2:
        p[0] = [p[1]]
    else:
        p[0] = p[1] + [p[3]]


def p_statement_symbol_multi_decl(p):
    """statement : id_list COLON SYMBOL NEWLINE"""
    # Declares multiple symbolic variables using Sympy's Symbol
    # Example:
    #   x, y : Symbol
    # Parameters:
    #   p[1] — list of symbol names from id_list
    # Returns:
    #   ("symbol_decl_multi", [name, ...])
    p[0] = ("symbol_decl_multi", p[1])


def p_statement_function_multi_decl(p):
    # Declares multiple symbolic functions using Sympy's Function
    # Example:
    #   f, u : Function
    # Parameters:
    #   p[1] — list of function names from id_list
    # Returns:
    #   (function_decl_multi", [name, ...])
    """statement : id_list COLON FUNCTION NEWLINE"""
    p[0] = ("function_decl_multi", p[1])


def p_statemet_equation_decl(p):
    """statement : ID COLON EQUATION WALRUS \
                 func_expr EQUALS func_expr NEWLINE"""
    # Declares equation using symbolic variables
    # Example:
    #   eq: Equation := 2.0*x + 3.0 = 7.0
    # Parameters:
    #   p[1] — equation name
    #   p[5] — expression on LHS
    #   p[7] — expression on RHS
    p[0] = ("equation_decl", p[1], p[5], p[7])


if REGISTRY.features != []:
    REGISTRY.add_lexer_rules(lexer_mod)
    # refresh after ELF have added new tokens
    tokens = lexer_mod.tokens  # noqa: F811
    REGISTRY.add_parser_rules(sys.modules[__name__])
    parser = yacc.yacc(outputdir=str(Path(__file__).parent))
else:
    parser = yacc.yacc()
