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
          "MOD", "SUMMATION", "PIPE")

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


t_LPAREN = r"\("
t_RPAREN = r"\)"
t_LBRACKET = r"\["
t_RBRACKET = r"\]"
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
    # As in Python, a line that is blank or holds only a comment is not a
    # logical line: drop its NEWLINE so it neither ends a statement nor
    # changes indentation. The newline before end of input is kept, so the
    # last statement is still terminated.
    data, pos = t.lexer.lexdata, t.lexer.lexpos
    if pos < len(data) and data[pos] in "\n\r#":
        return None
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


class IndentLexer:
    """Wrapper lexer that emits INDENT/DEDENT tokens based on indentation."""

    def __init__(self, lexer):
        self.lexer = lexer
        self.indent_stack = [0]  # Stack of indentation levels
        self.token_queue = []  # Queue for pending tokens
        self.pending_newline = None  # Store NEWLINE to emit before DEDENT
        self.after_for = False  # Track if we just saw FOR keyword
        self.bracket_depth = 0  # Track nesting of brackets/parens
        self.raw_pushback = []  # Raw tokens peeked ahead, not yet processed
        self.last_type = None  # Type of the last token returned
        # indentation of the `solve` statement being lexed, None outside one
        self.solve_indent = None

    def input(self, data):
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
            tok = self.lexer.token()

        if tok and tok.type == "SOLVE":
            # `solve` starts a solve statement only at the beginning of a
            # line and before a uknown name.
            nxt = self.lexer.token()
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
