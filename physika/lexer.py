from typing import Any, Optional

import ply.lex as lex
from ply.lex import TOKEN
from physika.utils.lexer_utils import mangle_identifier

tokens = ("ID", "NUMBER", "COMPLEX", "TYPE", "STRING", "PLUS", "MINUS",
          "TIMES", "DIVIDE", "INTDIV", "MATMUL", "POWER", "EQUALS", "EQEQ",
          "NEQ", "LT", "GT", "LEQ", "GEQ", "PLUSEQ", "COLON", "COMMA", "ARROW",
          "LARROW", "LPAREN", "RPAREN", "LBRACKET", "RBRACKET", "NEWLINE",
          "INDENT", "DEDENT", "DEF", "RETURN", "FOR", "IF", "ELSE", "CLASS",
          "LAMBDA", "TANGENT", "IMAGINARY", "SYMBOL", "FUNCTION", "EQUATION",
          "WALRUS", "FROM", "IMPORT", "NABLA", "SOLVE", "WHERE", "SUPERSCRIPT",
          "MOD", "SUMMATION", "PIPE", "DEF_SYNTAX", "LBRACE", "RBRACE",
          "SYNTAX_PATTERN", "ELLIPSIS", "MACRO_BLOCK", "SYNTAX_RULES")

reserved = {
    "def": "DEF",
    "return": "RETURN",
    "for": "FOR",
    "class": "CLASS",
    "if": "IF",
    "else": "ELSE",
    "Symbol": "SYMBOL",
    "Function": "FUNCTION",
    "Equation": "EQUATION",
    "from": "FROM",
    "import": "IMPORT",
    "solve": "SOLVE",
    "where": "WHERE",
}


def t_POWER(t):
    r"\*\*"
    # a FUNCTION rule (not the plain string it used to be) so it's tried
    # before t_TIMES.
    return t


t_PLUSEQ = r"\+="
t_ARROW = r"→|->"
t_LARROW = r"←"  # unit annotation:  x : ℝ ← [kg, m, s**-2] = expr
t_PLUS = r"\+"
t_MINUS = r"-"


def t_TIMES(t):
    r"\*|⋅"
    # ⋅ (U+22C5) is unicode notation for ordinary `*`
    # for example, 5 ⋅ 5
    t.value = "*"
    return t


t_INTDIV = r"//"  # must come before t_DIVIDE so // matches before /
t_MOD = r"\%"
t_DIVIDE = r"/"
t_MATMUL = r"@"
# Comparison operators:
# (longer patterns first so PLY matches them before single-char tokens)
t_EQEQ = r"=="
t_NEQ = r"!="
t_LEQ = r"<="
t_GEQ = r">="
t_LT = r"<"
t_GT = r">"
t_EQUALS = r"="
t_WALRUS = r':='
t_COLON = r":"
t_COMMA = r","
t_NABLA = r"∇"
t_SUMMATION = r"∑"
t_PIPE = r"\|"


def t_LAMBDA(t):
    r"λ"
    return t


def t_SYNTAX_RULES(t):
    r"syntax-rules"
    # Tokens for a rule set of a def-syntax, like Racket's
    # (define-syntax zeros (syntax-rules () clauses...)); before
    # t_DEF_SYNTAX so syntax-rule does not take its first letters
    return t


def t_DEF_SYNTAX(t):
    r"def-syntax|syntax-rule"
    # Tokens for syntax-rule and `def-syntax` following Racket's
    # define-syntax-rule for a macro of one rule
    return t


def t_ELLIPSIS(t):
    r"\.\.\."
    # macro block holes:  def-syntax while {cond} {body}...: ...
    # (a function rule defined before the classes ELF's t_DOT, so it is
    # tried first)
    return t


t_LPAREN = r"\("
t_RPAREN = r"\)"
t_LBRACKET = r"\["
t_RBRACKET = r"\]"
t_LBRACE = r"\{"  # macro holes:  def-syntax iterate {step} from {x}: ...
t_RBRACE = r"\}"
t_TANGENT = r"T"

t_ignore = ""  # handle whitespace manually


def t_COMMENT(t):
    r"\#[^\n]*"
    pass  # Ignore comments


def t_STRING(t):
    r"'[^']*'|\"[^\"]*\""
    # Remove quotes from string
    t.value = t.value[1:-1]
    return t


def t_IMAGINARY(t):
    r"(?<![a-zA-Z0-9_])i(?![a-zA-Z0-9_])"
    return t


def t_TYPE(t):
    r"(ℝ|\\mathbb\{R\}|\\R|R(?![a-zA-Z0-9_])|ℤ|\\mathbb\{Z\}|\\Z|Z(?![a-zA-Z0-9_])|ℕ|\\mathbb\{N\}|\\N|N(?![a-zA-Z0-9_])|ℂ|\\mathbb\{C\}|list|string)"  # noqa: E501
    if t.value in ("ℤ", "Z", r"\mathbb{Z}", r"\Z"):
        t.value = "ℤ"
    elif t.value in ("ℕ", "N", r"\mathbb{N}", r"\N"):
        t.value = "ℕ"
    elif t.value in ("ℂ", r"\mathbb{C}"):
        t.value = "ℂ"
    elif t.value == "list":
        t.value = "list"
    elif t.value == "string":
        t.value = "string"
    else:
        t.value = "ℝ"
    return t


def t_COMPLEX(t):
    r'\d+(\.\d+)?j'
    t.value = complex(0, float(t.value[:-1]))
    return t


def t_NUMBER(t):
    r"\d+(\.\d+)?([eE][+-]?\d+)?"
    if '.' in t.value or 'e' in t.value or 'E' in t.value:
        t.value = float(t.value)
    else:
        t.value = int(t.value)
    return t


_SUPERSCRIPT_DIGITS = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9"
}


def t_SUPERSCRIPT(t):
    r"⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
    # unicode notation for an exponent: `x²` = `x**2`, `x⁻¹` = `x**-1` —
    return t


def t_NEWLINE(t):
    r"\n[ \t]*"
    t.lexer.lineno += 1
    # Count leading spaces/tabs on next line (tabs = 4 spaces)
    indent_str = t.value[1:]  # Skip the newline itself
    indent = sum(4 if c == '\t' else 1 for c in indent_str)
    t.value = ("NEWLINE", indent)
    return t


def t_WHITESPACE(t):
    r"[ \t]+"
    pass  # Ignore whitespace within lines


LETTERS = r"a-zA-Z_"
GREEK = r"\u0391-\u03A9\u03B1-\u03C9"
MATH = r"\U0001D40B\U0001D613\U0001D715"
SPECIAL = r"\u210F\u2202"

ID_START = LETTERS + GREEK + MATH + SPECIAL
ID_CONT = ID_START + r"0-9\u0307\u0308\u00B2\u2044\u1D62\u0302"


@TOKEN(rf"[{ID_START}][{ID_CONT}]*")
def t_ID(t):
    t.type = reserved.get(t.value, "ID")
    if t.type == "ID":
        t.raw = t.value  # as written, before mangling (`x²`)
        t.value = mangle_identifier(t.value)
    return t


def t_error(t):
    raise SyntaxError(f"Illegal character '{t.value[0]}'")


_raw_lexer = lex.lex()

# ("word" | "hole" | "block", text) items of a def-syntax notation
Pattern = list[tuple[str, str]]
# notation patterns keyed by their first fixed word
Patterns = dict[str, list[Pattern]]


def make_token(type_: str, value: Any, like: lex.LexToken) -> lex.LexToken:
    """
    Token of ``type_`` placed at the position of token ``like``.

    Used when rewriting a notation use as a call, so the tokens the lexer
    adds and report the source position
    of the code they replace.

    Parameters
    ----------
    type_ : str
        Token type, one of ``tokens``.
    value : Any
        Token value, the text or the parsed value it stands for.
    like : lex.LexToken
        Token whose ``lineno`` and ``lexpos`` the new token takes.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, make_token
    >>> raw = _raw_lexer.clone()
    >>> raw.input("y = half 8.0")
    >>> half = list(iter(raw.token, None))[2]
    >>> tok = make_token("LPAREN", "(", half)
    >>> tok.type, tok.value, tok.lineno, tok.lexpos
    ('LPAREN', '(', 1, 4)
    """
    tok = lex.LexToken()
    tok.type, tok.value = type_, value
    tok.lineno, tok.lexpos = like.lineno, like.lexpos
    return tok


def syntax_name(pattern: Pattern) -> str:
    """Call name for a notation pattern joined by spaces.

    Spaces keeps the name apart from every identifier a user can write.

    Parameters
    ----------
    pattern : list[tuple[str, str]]
        ``("word", w)`` and ``("hole", name)`` items.

    Examples
    --------
    >>> from physika.lexer import syntax_name
    >>> syntax_name([("word", "iterate"), ("hole", "f"), ("word", "from"),
    ...              ("hole", "x")])
    'iterate from'
    """
    return " ".join(w for kind, w in pattern if kind == "word")


def parse_syntax_pattern(header: list[lex.LexToken]) -> Pattern:
    """
    Pattern of a ``def-syntax`` header that represents the tokens before its
    colon.

    ``{name}`` is a hole, any other token is a fixed word. The pattern
    starts with a name and holes are never adjacent, so a notation can't
    redefine a built-in operator (``{a} + {b}``). A last ``{name}...`` is
    a block, the indented statements after a use
    (``while x < 3.0:``).

    Parameters
    ----------
    header : list[LexToken]
        Tokens between ``def-syntax`` and the colon.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, parse_syntax_pattern
    >>> raw = _raw_lexer.clone()
    >>> raw.input("lerp {a} to {b}")
    >>> parse_syntax_pattern(list(iter(raw.token, None)))
    [('word', 'lerp'), ('hole', 'a'), ('word', 'to'), ('hole', 'b')]
    >>> raw.input("while {c} {body}...")
    >>> parse_syntax_pattern(list(iter(raw.token, None)))
    [('word', 'while'), ('hole', 'c'), ('block', 'body')]
    """
    block: Pattern = []
    if len(header) > 3 and header[-1].type == "ELLIPSIS" and \
            header[-4].type == "LBRACE":
        block = [("block", header[-3].value)]
        header = header[:-4]
    pattern: Pattern = []
    j = 0
    while j < len(header):
        if header[j].type == "LBRACE":
            pattern.append(("hole", header[j + 1].value))
            j += 3
        else:
            pattern.append(("word", header[j].value))
            j += 1
    kinds = [kind for kind, _ in pattern]
    if not header or header[0].type != "ID" or any(
            a == b == "hole" for a, b in zip(kinds, kinds[1:])):
        raise SyntaxError(f"def-syntax pattern must start with a name and "
                          f"have fixed words between holes: {pattern}")
    return pattern + block


def is_call_header(header: list[lex.LexToken]) -> bool:
    """
    Whether a ``def-syntax`` header is call shaped: ``name({x}, ...)``.

    Parameters
    ----------
    header : list[LexToken]
        Tokens between ``def-syntax`` and the colon.
    
    Examples
    --------
    >>> from physika.lexer import _raw_lexer, is_call_header
    >>> raw = _raw_lexer.clone()
    >>> raw.input("twice({f}, {x})")
    >>> is_call_header(list(iter(raw.token, None)))
    True
    """
    return len(header) > 1 and header[0].type == "ID" and \
        header[1].type == "LPAREN"


def starts_rule_set(line: list[lex.LexToken]) -> bool:
    """Whether ``line``, the line after ``def-syntax name:``, begins its
    ``syntax-rules:`` block.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, starts_rule_set
    >>> raw = _raw_lexer.clone()
    >>> raw.input("syntax-rules:")
    >>> starts_rule_set(list(iter(raw.token, None)))
    True
    """
    toks = [t for t in line if t.type != "NEWLINE"]
    return bool(toks) and toks[0].type == "SYNTAX_RULES"


def is_rules_body(line: list[lex.LexToken]) -> bool:
    """Whether ``line`` is a rule of a rule set, ``(holes) → template``,
    like a clause of Racket ``syntax-rules``.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, is_rules_body
    >>> raw = _raw_lexer.clone()
    >>> raw.input("({n}, {m}...) → for k : ℕ({n}) → zeros({m}...)\\n")
    >>> is_rules_body(list(iter(raw.token, None)))
    True
    >>> raw.input("(2.0 * π)\\n")
    >>> is_rules_body(list(iter(raw.token, None)))
    False
    """
    toks = [t for t in line if t.type != "NEWLINE"]
    if not toks or toks[0].type != "LPAREN":
        return False
    depth = 0
    for k, tok in enumerate(toks):
        if tok.type in ("LPAREN", "LBRACKET"):
            depth += 1
        elif tok.type in ("RPAREN", "RBRACKET"):
            depth -= 1
            if depth == 0:
                return k + 1 < len(toks) and toks[k + 1].type == "ARROW"
    return False


def scan_syntax_patterns(raw: lex.Lexer, data: str) -> Patterns:
    """
    Collect the notation patterns of every ``def-syntax`` in ``data``.

    Patterns are keyed by their first fixed word. Call shaped macros
    (``def-syntax twice({f}, {x}):``) and rule sets (``def-syntax zeros:``
    then a ``syntax-rules:`` block) are skipped, their uses already parse
    as calls. Rules written directly under ``def-syntax zeros:`` are an
    error.

    Parameters
    ----------
    raw : ply.lex.Lexer
        A raw lexer to scan ``data`` with.
    data : str
        Physika source.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, scan_syntax_patterns
    >>> src = "def-syntax twice {f} on {x}:\\n    f(f(x))\\n"
    >>> scan_syntax_patterns(_raw_lexer.clone(), src)
    {'twice': [[('word', 'twice'), ('hole', 'f'), ('word', 'on'), ('hole', 'x')]]}
    """  # noqa: E501
    raw.input(data)
    toks = list(iter(raw.token, None))
    patterns: Patterns = {}
    for i, tok in enumerate(toks):
        if tok.type != "DEF_SYNTAX":
            continue
        j = i + 1
        while j < len(toks) and toks[j].type != "COLON":
            j += 1
        header = toks[i + 1:j]
        if is_call_header(header):
            continue
        if len(header) == 1 and header[0].type == "ID":
            # def-syntax zeros: followed by syntax-rules:, call shaped too
            k = j + 2
            while k < len(toks) and toks[k].type != "NEWLINE":
                k += 1
            if is_rules_body(toks[j + 2:k]):
                raise SyntaxError(
                    f"Line {tok.lineno}: put the rules of 'def-syntax "
                    f"{header[0].value}:' in a syntax-rules: block")
            if starts_rule_set(toks[j + 2:k]):
                continue
        pattern = parse_syntax_pattern(header)
        patterns.setdefault(pattern[0][1], []).append(pattern)
    return patterns


def collapse_syntax_header(
        line: list[lex.LexToken]) -> list[lex.LexToken]:
    """Replace a notation header's tokens by one ``SYNTAX_PATTERN`` token.

    The parser then accepts any symbol or keyword as a fixed word.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, collapse_syntax_header
    >>> raw = _raw_lexer.clone()
    >>> raw.input("def-syntax half {x}:\\n")
    >>> [t.type for t in collapse_syntax_header(list(iter(raw.token, None)))]
    ['DEF_SYNTAX', 'SYNTAX_PATTERN', 'COLON', 'NEWLINE']
    """
    if not line or line[0].type != "DEF_SYNTAX":
        return line
    c = next(k for k, t in enumerate(line) if t.type == "COLON")
    if is_call_header(line[1:c]):
        return line
    pattern = parse_syntax_pattern(line[1:c])
    return [line[0], make_token("SYNTAX_PATTERN", pattern, line[1])] + line[c:]


def match_syntax_use(
    pattern: Pattern, line: list[lex.LexToken], i: int
) -> Optional[tuple[int, int, list[lex.LexToken]]]:
    """Match ``pattern`` against ``line`` around its first word ``line[i]``.

    Every hole takes the tokens up to the next fixed word (outside
    brackets), and a last hole takes the rest of the line.
    A pattern ending in a block matches a line ending in a colon,\
    its call head is a ``MACRO_BLOCK`` token and the parser reads
    the indented block after it.

    Parameters
    ----------
    pattern : list[tuple[str, str]]
        ``("word", w)`` and ``("hole", name)`` items.
    line : list[LexToken]
        Raw tokens of one line.
    i : int
        Position of the pattern's first word in ``line``.


    Examples
    --------
    >>> from physika.lexer import _raw_lexer, match_syntax_use
    >>> raw = _raw_lexer.clone()
    >>> raw.input("y = twice g on 2.0\\n")
    >>> line = list(iter(raw.token, None))
    >>> pattern = [("word", "twice"), ("hole", "f"), ("word", "on"),
    ...            ("hole", "x")]
    >>> start, end, call = match_syntax_use(pattern, line, 2)
    >>> start, end, [t.value for t in call]
    (2, 6, ['twice on', '(', 'g', ',', 2.0, ')'])
    >>> raw.input("while x < 3.0:\\n")
    >>> line = list(iter(raw.token, None))
    >>> pattern = [("word", "while"), ("hole", "c"), ("block", "body")]
    >>> start, end, call = match_syntax_use(pattern, line, 0)
    >>> [(t.type, t.value) for t in call][:3]
    [('MACRO_BLOCK', 'while'), ('LPAREN', '('), ('ID', 'x')]
    """
    end = len(line) - (1 if line and line[-1].type == "NEWLINE" else 0)
    head_type, items = "ID", pattern
    if pattern[-1][0] == "block":
        if end == 0 or line[end - 1].type != "COLON":
            return None
        head_type, end, items = "MACRO_BLOCK", end - 1, pattern[:-1]
        pattern = items
    holes: list[list[lex.LexToken]] = []
    start, pos = i, i
    for k, (kind, value) in enumerate(items):
        if kind == "word":
            if pos >= end or line[pos].value != value or \
                    line[pos].type in ("STRING", "NUMBER"):
                return None
            pos += 1
            continue
        stop = next((w for kd, w in items[k + 1:] if kd == "word"), None)
        begin, depth = pos, 0
        while pos < end:
            tok = line[pos]
            if tok.type in ("LPAREN", "LBRACKET"):
                depth += 1
            elif tok.type in ("RPAREN", "RBRACKET"):
                depth -= 1
            elif depth == 0 and stop is not None and tok.value == stop:
                break
            pos += 1
        if pos == begin:
            return None
        holes.append(line[begin:pos])
    head = make_token(head_type, syntax_name(pattern), line[start])
    head.from_macro = True  # never a pattern's first word again
    call = [head, make_token("LPAREN", "(", line[start])]
    for k, hole in enumerate(holes):
        if k:
            call.append(make_token("COMMA", ",", hole[0]))
        call.extend(hole)
    call.append(make_token("RPAREN", ")", line[pos - 1]))
    return start, pos, call


def rewrite_syntax_uses(line: list[lex.LexToken],
                        patterns: Patterns) -> list[lex.LexToken]:
    """Rewrite every notation use in ``line`` as a call.

    Holes are scanned again, so notation nests (``half half 8.0``).

    Examples
    --------
    >>> raw = _raw_lexer.clone()
    >>> raw.input("y = half half 8.0\\n")
    >>> line = list(iter(raw.token, None))
    >>> half = [("word", "half"), ("hole", "x")]
    >>> [t.value for t in rewrite_syntax_uses(line, {"half": [half]})][:-1]
    ['y', '=', 'half', '(', 'half', '(', 8.0, ')', ')']
    """
    i = 0
    while i < len(line):
        tok = line[i]
        if isinstance(tok.value, str) and tok.value in patterns and \
                tok.type not in ("STRING", "NUMBER") and \
                not getattr(tok, "from_macro", False):
            for pattern in patterns[tok.value]:
                match = match_syntax_use(pattern, line, i)
                if match is not None:
                    start, end, call = match
                    line = line[:start] + call + line[end:]
                    i = start
                    break
        i += 1
    return line


def line_bindings(
    line: list[lex.LexToken], patterns: Patterns
) -> tuple[set[str], set[str], set[str]]:
    """
    A variable named like a notation shadows line bindings, as a Racket local
    binding shadows a macro, so its uses are not rewritten.

    Parameters
    ----------
    line : list[LexToken]
        Raw tokens of one line.
    patterns : dict[str, list]
        Notation patterns by first word.

    Examples
    --------
    >>> from physika.lexer import _raw_lexer, line_bindings
    >>> raw = _raw_lexer.clone()
    >>> half = {"half": [[("word", "half"), ("hole", "x")]]}
    >>> raw.input("def f(half: ℝ): ℝ:\\n")
    >>> line_bindings(list(iter(raw.token, None)), half)
    (set(), {'half'}, set())
    >>> raw.input("half : ℝ = 2.0\\n")
    >>> line_bindings(list(iter(raw.token, None)), half)
    ({'half'}, set(), set())
    """
    here: set[str] = set()
    block: set[str] = set()
    inline: set[str] = set()
    toks = [t for t in line if t.type != "NEWLINE"]
    if not toks:
        return here, block, inline
    opens_block = toks[-1].type == "COLON"
    pairs = list(zip(toks, toks[1:]))
    if toks[0].type in ("DEF", "CLASS"):
        block |= {
            t.value
            for t, nxt in pairs
            if t.type == "ID" and nxt.type == "COLON" and t.value in patterns
        }
    for t, nxt in pairs:
        if t.type == "FOR" and nxt.type == "ID" and nxt.value in patterns:
            (block if opens_block else inline).add(nxt.value)
    first, second = toks[0], toks[1] if len(toks) > 1 else None
    if first.type == "ID" and first.value in patterns and \
            second is not None and second.type in ("COLON", "EQUALS") and \
            not any(len(p) > 1 and p[1] == ("word", second.value)
                    for p in patterns[first.value]):
        here.add(first.value)
    return here, block, inline


class IndentLexer:
    """Wrapper lexer that emits INDENT/DEDENT tokens based on indentation."""

    def __init__(self, lexer: lex.Lexer) -> None:
        self.lexer = lexer
        self.indent_stack = [0]  # Stack of indentation levels
        # Queue for pending tokens
        self.token_queue: list[lex.LexToken] = []
        # Store NEWLINE to emit before DEDENT
        self.pending_newline: Optional[lex.LexToken] = None
        self.after_for = False  # Track if we just saw FOR keyword
        self.bracket_depth = 0  # Track nesting of brackets/parens
        # Raw tokens peeked ahead, not yet processed
        self.raw_pushback: list[lex.LexToken] = []
        self.last_type: Optional[str] = None  # Type of the last token returned
        # indentation of the `solve` statement being lexed, None outside one
        self.solve_indent: Optional[int] = None
        # first word -> def-syntax patterns
        self.syntax_patterns: Patterns = {}
        # rest of the current line, macros rewritten
        self.raw_queue: list[lex.LexToken] = []
        # lines read ahead, returned first
        self.peeked_lines: list[list[lex.LexToken]] = []
        self.line_indent = 0  # indentation of the next line read
        # (least indentation, names) shadowing notation
        self.shadows: list[tuple[int, set[str]]] = []

    def input(self, data: str) -> None:
        # Ensure file ends with newline for proper DEDENT handling
        if not data.endswith('\n'):
            data += '\n'
        self.lexer.input(data)
        self.indent_stack = [0]
        self.token_queue = []
        self.pending_newline = None
        self.after_for = False
        self.bracket_depth = 0
        self.raw_pushback = []
        self.last_type = None
        self.solve_indent = None
        self.syntax_patterns = scan_syntax_patterns(self.lexer.clone(), data)
        self.raw_queue = []
        self.peeked_lines = []
        self.line_indent = 0
        self.shadows = []

    def raw_token(self) -> Optional[lex.LexToken]:
        """
        Next raw token, with def-syntax notation rewritten as calls.

        Lines are read whole, so a block notation sees the colon closing
        its line. A line using iterate {step} from {x} while {c} is
        rewritten to the call iterate from while(step, x, c), and the
        macro is then expanded on the unified AST by expand_macros.
        A notation whose first word is bound as a variable in scope is
        left alone.

        Examples
        --------
        >>> from physika.lexer import _raw_lexer, IndentLexer
        >>> lx = IndentLexer(_raw_lexer.clone())
        >>> lx.input("def-syntax half {x}:\\n    {x} / 2.0\\ny = half 8.0\\n")
        >>> toks = list(iter(lx.raw_token, None))
        >>> [t.type for t in toks[:4]]
        ['DEF_SYNTAX', 'SYNTAX_PATTERN', 'COLON', 'NEWLINE']
        >>> [t.value for t in toks[-7:-1]]
        ['y', '=', 'half', '(', 8.0, ')']
        """
        if not self.raw_queue:
            line = self.rest_of_line()
            toks = [t for t in line if t.type != "NEWLINE"]
            # def-syntax name:, the header of a rule set when the lines
            # after it are rules
            if len(toks) == 3 and toks[0].type == "DEF_SYNTAX" and \
                    toks[1].type == "ID" and toks[2].type == "COLON":
                # def-syntax zeros: with syntax-rules: after it stays a call
                # shaped header, a hole-less notation is collapsed
                following = self.rest_of_line()
                self.peeked_lines.append(following)
                if not starts_rule_set(following):
                    line = collapse_syntax_header(line)
            else:
                line = collapse_syntax_header(line)
            self.raw_queue = rewrite_syntax_uses(line, self.visible(line))
        return self.raw_queue.pop(0) if self.raw_queue else None

    def visible(self, line: list[lex.LexToken]) -> Patterns:
        """Notation patterns not shadowed by a variable on ``line``.

        A block's bindings last while lines are indented deeper than its
        header, a declaration's while lines are indented at least as deep.
        Lines must be passed in order: each call records the indentation of
        the next line and updates the shadows in scope.

        Parameters
        ----------
        line : list[lex.LexToken]
            Raw tokens of the line being read, its closing ``NEWLINE``
            included.

        Examples
        --------
        >>> from physika.lexer import _raw_lexer, IndentLexer
        >>> lx = IndentLexer(_raw_lexer.clone())
        >>> lx.input("def-syntax half {x}:\\n    {x} / 2.0\\n"
        ...          "def f(half: ℝ): ℝ:\\n    return half\\n")
        >>> [sorted(lx.visible(lx.rest_of_line())) for _ in range(4)]
        [['half'], ['half'], [], []]
        """
        indent = self.line_indent
        if line and line[-1].type == "NEWLINE":
            self.line_indent = line[-1].value[1]
        if not self.syntax_patterns or \
                all(t.type == "NEWLINE" for t in line):
            return self.syntax_patterns
        self.shadows = [(d, names) for d, names in self.shadows
                        if indent >= d]
        here, block, inline = line_bindings(line, self.syntax_patterns)
        if here:
            self.shadows.append((indent, here))
        if block:
            self.shadows.append((indent + 1, block))
        hidden = here | block | inline
        for _, names in self.shadows:
            hidden |= names
        if not hidden:
            return self.syntax_patterns
        return {
            word: pats
            for word, pats in self.syntax_patterns.items()
            if word not in hidden
        }

    def rest_of_line(self) -> list[lex.LexToken]:
        """Raw tokens up to and including the NEWLINE closing this line.

        A NEWLINE inside parentheses or brackets doesn't end the line, so a
        call split over several lines is read whole. Lines read ahead by
        ``raw_token`` are returned first.

        Examples
        --------
        >>> from physika.lexer import _raw_lexer, IndentLexer
        >>> lx = IndentLexer(_raw_lexer.clone())
        >>> lx.input("y = f(1,\\n  2)\\nz = 3\\n")
        >>> [t.type for t in lx.rest_of_line()]
        ['ID', 'EQUALS', 'ID', 'LPAREN', 'NUMBER', 'COMMA', 'NEWLINE', 'NUMBER', 'RPAREN', 'NEWLINE']
        >>> [t.value for t in lx.rest_of_line()][:-1]
        ['z', '=', 3]
        """  # noqa: E501
        if self.peeked_lines:
            return self.peeked_lines.pop(0)
        line: list[lex.LexToken] = []
        depth = 0
        while True:
            tok = self.lexer.token()
            if tok is None:
                return line
            line.append(tok)
            if tok.type in ("LPAREN", "LBRACKET"):
                depth += 1
            elif tok.type in ("RPAREN", "RBRACKET"):
                depth -= 1
            elif tok.type == "NEWLINE" and depth == 0:
                return line

    def token(self):
        tok = self._token()
        self.last_type = tok.type if tok else None
        return tok

    def _token(self):
        # Return queued tokens first
        if self.token_queue:
            return self.token_queue.pop(0)

        if self.raw_pushback:
            tok = self.raw_pushback.pop(0)
        else:
            tok = self.raw_token()

        if tok and tok.type == "SOLVE":
            # `solve` starts a solve statement only at the beginning of a
            # line and before a uknown name.
            nxt = self.raw_token()
            if nxt is not None:
                self.raw_pushback.append(nxt)
            at_line_start = self.last_type in (None, "NEWLINE", "INDENT",
                                               "DEDENT")
            if not (at_line_start and nxt is not None and nxt.type == "ID"):
                tok.type = "ID"
            else:
                self.solve_indent = self.indent_stack[-1]

        if (tok and tok.type == "ID" and self.solve_indent is not None
                and getattr(tok, "raw", "").endswith("²")
                and len(tok.raw) > 1):
            # inside a solve statement a trailing `²` is an exponent,
            # `x²` = `x**2`; elsewhere `x²` is a name (`x_sq`)
            tok.value = mangle_identifier(tok.raw[:-1])
            for type_, value in (("POWER", "**"), ("NUMBER", 2)):
                extra = lex.LexToken()
                extra.type, extra.value = type_, value
                extra.lineno, extra.lexpos = tok.lineno, tok.lexpos
                self.token_queue.append(extra)

        if tok and tok.type == "SUPERSCRIPT":
            # expand `x²` / `x⁻¹` into  `x**2` / `x**-1`.
            raw = tok.value
            neg = raw.startswith("⁻")
            digits = raw[1:] if neg else raw
            n = int("".join(_SUPERSCRIPT_DIGITS[c] for c in digits))
            if neg:
                minus_tok = lex.LexToken()
                minus_tok.type, minus_tok.value = "MINUS", "-"
                minus_tok.lineno, minus_tok.lexpos = tok.lineno, tok.lexpos
                self.token_queue.append(minus_tok)
            num_tok = lex.LexToken()
            num_tok.type, num_tok.value = "NUMBER", n
            num_tok.lineno, num_tok.lexpos = tok.lineno, tok.lexpos
            self.token_queue.append(num_tok)
            tok.type, tok.value = "POWER", "**"

        # After FOR, treat IMAGINARY as ID (allow 'i' as loop variable)
        if tok and tok.type == "FOR":
            self.after_for = True
        elif tok and self.after_for:
            if tok.type == "IMAGINARY":
                tok.type = "ID"
                tok.value = "i"
            self.after_for = False

        # Track bracket/parenthesis nesting
        if tok and tok.type in ("LPAREN", "LBRACKET"):
            self.bracket_depth += 1
        elif tok and tok.type in ("RPAREN", "RBRACKET"):
            self.bracket_depth -= 1

        if tok is None:
            # End of input - emit DEDENT for remaining indent levels
            if len(self.indent_stack) > 1:
                self.indent_stack.pop()
                dedent_tok = lex.LexToken()
                dedent_tok.type = "DEDENT"
                dedent_tok.value = None
                dedent_tok.lineno = self.lexer.lineno
                dedent_tok.lexpos = self.lexer.lexpos
                return dedent_tok
            return None

        if tok.type == "NEWLINE":
            # Skip newlines inside brackets/parens (like Python)
            if self.bracket_depth > 0:
                return self._token()  # Skip this newline, get next token

            _, new_indent = tok.value
            if self.solve_indent is not None and \
                    new_indent <= self.solve_indent:
                # the solve statement (its line and `where:` block) ended
                self.solve_indent = None
            tok.value = 1  # Restore simple newline count

            current_indent = self.indent_stack[-1]

            if new_indent > current_indent:
                # Indentation increased - emit NEWLINE then INDENT
                self.indent_stack.append(new_indent)
                indent_tok = lex.LexToken()
                indent_tok.type = "INDENT"
                indent_tok.value = new_indent
                indent_tok.lineno = tok.lineno
                indent_tok.lexpos = tok.lexpos
                self.token_queue.append(indent_tok)
                return tok  # Return NEWLINE first

            elif new_indent < current_indent:
                # Indentation decreased - emit NEWLINE first, then DEDENT(s)
                # Queue DEDENTs
                while self.indent_stack and self.indent_stack[-1] > new_indent:
                    self.indent_stack.pop()
                    dedent_tok = lex.LexToken()
                    dedent_tok.type = "DEDENT"
                    dedent_tok.value = None
                    dedent_tok.lineno = tok.lineno
                    dedent_tok.lexpos = tok.lexpos
                    self.token_queue.append(dedent_tok)
                return tok  # Return NEWLINE first, DEDENTs are queued

        return tok


lexer = IndentLexer(_raw_lexer)
