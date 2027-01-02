import ast
import math
import re
import sys


class _NestingVisitor(ast.NodeVisitor):
    """Track the deepest chain of nested control structures."""

    def __init__(self):
        self.current_depth = 0
        self.max_depth = 0

    def _visit_nested(self, node):
        self.current_depth += 1
        self.max_depth = max(self.max_depth, self.current_depth)
        self.generic_visit(node)
        self.current_depth -= 1

    visit_If = _visit_nested
    visit_For = _visit_nested
    visit_While = _visit_nested
    visit_With = _visit_nested
    visit_Try = _visit_nested
    visit_FunctionDef = _visit_nested
    visit_AsyncFunctionDef = _visit_nested


_NESTING_TYPES = frozenset(
    {
        ast.If,
        ast.For,
        ast.While,
        ast.With,
        ast.Try,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
    }
)

_BINOP = ast.BinOp
_UNARYOP = ast.UnaryOp
_BOOLOP = ast.BoolOp
_AUGASSIGN = ast.AugAssign
_COMPARE = ast.Compare
_CALL = ast.Call
_ASSIGN = ast.Assign
_RETURN = ast.Return
_IMPORT = ast.Import
_IMPORTFROM = ast.ImportFrom
_NAME = ast.Name
_CONSTANT = ast.Constant
_ATTRIBUTE = ast.Attribute
_IF = ast.If
_IFEXP = ast.IfExp
_FOR = ast.For
_ASYNCFOR = ast.AsyncFor
_WHILE = ast.While
_WITH = ast.With
_TRY = ast.Try
_FUNCDEF = ast.FunctionDef
_ASYNCFUNCDEF = ast.AsyncFunctionDef
_CLASSDEF = ast.ClassDef
_COMP = ast.comprehension
_ASSERT = ast.Assert
_MATCH = getattr(ast, "Match", None)
_TRYEXCEPT = getattr(ast, "TryExcept", None)

_IDENT_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)

# Single-pass lexical scanner matching radon.raw.analyze (loc, lloc, comments)
# without re-initializing tokenize.generate_tokens on every line.
_PY_TOKEN_RE = re.compile(
    r'''(?P<STR>(?:(?<![A-Za-z0-9_])[rRuUbBfF]{1,2})?(?:"""(?:\\[\s\S]|[^\\])*?"""|''' + "'''" + r'''(?:\\[\s\S]|[^\\])*?''' + "'''" + r'''|"(?:\\[\s\S]|[^"\\\n])*"|'(?:\\[\s\S]|[^'\\\n])*'))'''
    r"|(?P<COMMENT>#[^\n]*)"
    r"""|(?P<PLAIN>[^#"'\\\n:;()\[\]{}]+)"""
    r"|(?P<OPEN>[(\[{])"
    r"|(?P<CLOSE>[)\]}])"
    r"|(?P<WALRUS>:=)"
    r"|(?P<COLON>:)"
    r"|(?P<SEMI>;)"
    r"|(?P<NL>\n)"
    r"|(?P<CONT>\\)"
)

_FSTRING_COLON_RE = re.compile(
    r'''(?P<STR>(?:[rRuUbBfF]{1,2})?(?:"""(?:\\[\s\S]|[^\\])*?"""|''' + "'''" + r'''(?:\\[\s\S]|[^\\])*?''' + "'''" + r'''|"(?:\\[\s\S]|[^"\\\n])*"|'(?:\\[\s\S]|[^'\\\n])*'))'''
    r"|(?P<OPEN>\{\{|\{)"
    r"|(?P<CLOSE>\}\}|\})"
    r"|(?P<COLON>:)"
)

# Python 3.12+ tokenize emits OP ':' inside f-string replacement fields (PEP 701).
_PY_FSTRING_COLON = sys.version_info >= (3, 12)

# Single-pass compiled patterns for C/C++/CUDA/Go/Rust complexity analysis.
_CPP_DECISION_RE = re.compile(
    r"\b(?:[iI][fF]|[eE][lL][sS][eE]|[wW][hH][iI][lL][eE]|[fF][oO][rR]"
    r"|[sS][wW][iI][tT][cC][hH]|[cC][aA][sS][eE]|[cC][aA][tT][cC][hH])\b|\?"
)


def _fstring_has_op_colon(text: str, is_fstr: bool) -> bool:
    if not is_fstr or ":" not in text:
        return False
    q = text.find('"')
    if q == -1:
        q = text.find("'")
    qlen = 3 if text[q : q + 3] in ('"""', "'''") else 1
    body = text[q + qlen : -qlen]
    if ":" not in body:
        return False
    brace_depth = 0
    has_colon = False
    for m in _FSTRING_COLON_RE.finditer(body):
        kind = m.lastgroup
        if kind == "STR":
            continue
        if brace_depth == 0:
            if kind == "OPEN" and m.group() == "{":
                brace_depth = 1
                has_colon = False
        else:
            if kind == "OPEN" and m.group() == "{":
                brace_depth += 1
            elif kind == "CLOSE" and m.group() == "}":
                brace_depth -= 1
                if brace_depth == 0 and has_colon:
                    return True
            elif kind == "COLON":
                has_colon = True
    return False


def _raw_python_metrics(source: str) -> tuple[int, int, int]:
    """Compute (loc, lloc, comments) matching radon.raw.analyze in one pass."""
    loc = len(source.splitlines())
    has_colon = ":" in source
    has_semi = ";" in source
    src_len = len(source)
    comments = 0
    lloc = 0
    paren_depth = 0
    cont_depth = 0
    seg_has_code = False
    finditer = _PY_TOKEN_RE.finditer

    if not has_colon and not has_semi:
        for m in finditer(source):
            kind = m.lastgroup
            if kind == "PLAIN":
                if not seg_has_code and not m.group().isspace():
                    seg_has_code = True
            elif kind == "NL":
                if paren_depth == 0 and cont_depth == 0:
                    if seg_has_code:
                        lloc += 1
                        seg_has_code = False
                cont_depth = 0
            elif kind == "STR":
                seg_has_code = True
            elif kind == "OPEN":
                paren_depth += 1
                seg_has_code = True
            elif kind == "CLOSE":
                if paren_depth > 0:
                    paren_depth -= 1
                seg_has_code = True
            elif kind == "COMMENT":
                comments += 1
            elif kind == "CONT":
                cont_depth += 1
        if seg_has_code:
            lloc += 1
        return loc, lloc, comments

    seg_has_colon = False
    seg_code_after_colon = False
    prev_fprefix = False

    for m in finditer(source):
        kind = m.lastgroup
        if kind == "PLAIN":
            text = m.group()
            if _PY_FSTRING_COLON:
                end = m.end()
                if end < src_len and source[end] in "\"'" and text[-1] in "fF":
                    tlen = len(text)
                    if tlen == 1 or text[-2] not in _IDENT_CHARS:
                        prev_fprefix = True
                    elif text[-2] in "rR" and (
                        tlen == 2 or text[-3] not in _IDENT_CHARS
                    ):
                        prev_fprefix = True
                    else:
                        prev_fprefix = False
                else:
                    prev_fprefix = False
            if seg_has_colon:
                if not seg_code_after_colon and not text.isspace():
                    seg_code_after_colon = True
            elif not seg_has_code:
                if not text.isspace():
                    seg_has_code = True
        elif kind == "NL":
            prev_fprefix = False
            if paren_depth == 0 and cont_depth == 0:
                if seg_has_code:
                    lloc += 2 if seg_code_after_colon else 1
                seg_has_code = False
                seg_has_colon = False
                seg_code_after_colon = False
            cont_depth = 0
        elif kind == "STR":
            text = m.group()
            is_fstr = prev_fprefix or text[0] in "fF"
            prev_fprefix = False
            if _PY_FSTRING_COLON and _fstring_has_op_colon(text, is_fstr):
                seg_has_code = True
                seg_has_colon = True
                seg_code_after_colon = True
            elif seg_has_colon:
                seg_code_after_colon = True
            else:
                seg_has_code = True
        elif kind == "OPEN":
            prev_fprefix = False
            paren_depth += 1
            if seg_has_colon:
                seg_code_after_colon = True
            else:
                seg_has_code = True
        elif kind == "CLOSE":
            prev_fprefix = False
            if paren_depth > 0:
                paren_depth -= 1
            if seg_has_colon:
                seg_code_after_colon = True
            else:
                seg_has_code = True
        elif kind == "COLON":
            prev_fprefix = False
            seg_has_code = True
            seg_has_colon = True
            seg_code_after_colon = False
        elif kind == "COMMENT":
            prev_fprefix = False
            comments += 1
        elif kind == "SEMI":
            prev_fprefix = False
            if seg_has_code:
                lloc += 2 if seg_code_after_colon else 1
            seg_has_code = False
            seg_has_colon = False
            seg_code_after_colon = False
        elif kind == "WALRUS":
            prev_fprefix = False
            if seg_has_colon:
                seg_code_after_colon = True
            else:
                seg_has_code = True
        elif kind == "CONT":
            prev_fprefix = False
            cont_depth += 1

    if seg_has_code:
        lloc += 2 if seg_code_after_colon else 1
    return loc, lloc, comments


def _add_halstead_operand(operand: ast.AST, ctx: str | None, operands_add) -> ast.AST | None:
    t = type(operand)
    if t is _NAME:
        operands_add((ctx, operand.id))
        return None
    if t is _CONSTANT:
        operands_add((ctx, operand.value))
        return None
    if t is _ATTRIBUTE:
        operands_add((ctx, operand.attr))
        return operand.value
    operands_add((ctx, operand))
    return operand


def _cc_only_body(stmts: list[ast.AST]) -> int:
    """Cyclomatic decision count over a function/method body (radon semantics)."""
    cc = 0
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        t = type(cur)
        if (
            t is _NAME
            or t is _CONSTANT
            or t is _IMPORT
            or t is _IMPORTFROM
            or t is _FUNCDEF
            or t is _ASYNCFUNCDEF
            or t is _CLASSDEF
        ):
            continue
        if t is _ASSERT:
            # radon's ComplexityVisitor.visit_Assert does not visit Assert's children.
            cc += 1
            continue
        if t is _IF or t is _IFEXP:
            cc += 1
        elif t is _FOR or t is _ASYNCFOR or t is _WHILE:
            cc += 1 + bool(cur.orelse)
        elif t is _TRY or (_TRYEXCEPT is not None and t is _TRYEXCEPT):
            cc += len(cur.handlers) + bool(cur.orelse)
        elif t is _BOOLOP:
            cc += len(cur.values) - 1
        elif t is _COMP:
            cc += len(cur.ifs) + 1
        elif _MATCH is not None and t is _MATCH:
            contain_underscore = any(
                getattr(case.pattern, "pattern", False) is None for case in cur.cases
            )
            cc += max(0, len(cur.cases) - contain_underscore)
        for ch in ast.iter_child_nodes(cur):
            stack.append(ch)
    return cc


def _analyze_python_ast(
    tree: ast.Module,
) -> tuple[int, int, int, int, int, int, int]:
    """Compute (total_cc, num_blocks, h1, h2, N1, N2, max_nesting) in one AST pass."""
    total_cc = 0
    num_blocks = 0
    ops_seen: set[type[ast.AST]] = set()
    operands_seen: set[tuple[str | None, object]] = set()
    N1 = 0
    N2 = 0
    max_depth = 0
    ops_add = ops_seen.add
    operands_add = operands_seen.add

    def scan_func_body(stmts: list[ast.stmt], func_name: str) -> tuple[int, int]:
        nonlocal N1, N2
        cc = 0
        ln1 = 0
        ln2 = 0
        max_nest = 0
        stack: list[tuple[ast.AST, str | None, int, bool]] = [
            (stmt, func_name, 0, True) for stmt in reversed(stmts)
        ]
        while stack:
            cur, ctx, depth, count_cc = stack.pop()
            t = type(cur)
            if t is _NAME or t is _CONSTANT or t is _IMPORT or t is _IMPORTFROM:
                continue
            if t is _ATTRIBUTE:
                stack.append((cur.value, ctx, depth, count_cc))
                continue
            if t is _ASSIGN:
                for tgt in cur.targets:
                    if type(tgt) is not _NAME:
                        stack.append((tgt, ctx, depth, count_cc))
                val = cur.value
                vt = type(val)
                if vt is not _CONSTANT and vt is not _NAME:
                    stack.append((val, ctx, depth, count_cc))
                continue
            if t is _RETURN:
                val = cur.value
                if val is not None:
                    vt = type(val)
                    if vt is not _CONSTANT and vt is not _NAME:
                        stack.append((val, ctx, depth, count_cc))
                continue
            if t is _CALL:
                fn = cur.func
                if type(fn) is not _NAME:
                    stack.append((fn, ctx, depth, count_cc))
                if cur.args:
                    for a in cur.args:
                        at = type(a)
                        if at is not _NAME and at is not _CONSTANT:
                            stack.append((a, ctx, depth, count_cc))
                if cur.keywords:
                    for kw in cur.keywords:
                        if type(kw.value) is not _CONSTANT:
                            stack.append((kw.value, ctx, depth, count_cc))
                continue
            if t is _BINOP:
                ln1 += 1
                ln2 += 2
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.left, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, ctx, depth, count_cc))
                sub = _add_halstead_operand(cur.right, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, ctx, depth, count_cc))
                continue
            if t is _COMPARE:
                ops = cur.ops
                ln1 += len(ops)
                for op in ops:
                    ops_add(type(op))
                ln2 += 1
                sub = _add_halstead_operand(cur.left, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, ctx, depth, count_cc))
                for comp in cur.comparators:
                    ln2 += 1
                    sub = _add_halstead_operand(comp, ctx, operands_add)
                    if sub is not None:
                        st = type(sub)
                        if st is not _NAME and st is not _CONSTANT:
                            stack.append((sub, ctx, depth, count_cc))
                continue
            if t is _BOOLOP:
                ln1 += 1
                ops_add(type(cur.op))
                vals = cur.values
                ln2 += len(vals)
                if count_cc:
                    cc += len(vals) - 1
                for v in vals:
                    sub = _add_halstead_operand(v, ctx, operands_add)
                    if sub is not None:
                        st = type(sub)
                        if st is not _NAME and st is not _CONSTANT:
                            stack.append((sub, ctx, depth, count_cc))
                continue
            if t is _UNARYOP:
                ln1 += 1
                ln2 += 1
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.operand, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, ctx, depth, count_cc))
                continue
            if t is _AUGASSIGN:
                ln1 += 1
                ln2 += 2
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.target, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, ctx, depth, count_cc))
                sub = _add_halstead_operand(cur.value, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, ctx, depth, count_cc))
                continue
            if t is _IF:
                nd = depth + 1
                if nd > max_nest:
                    max_nest = nd
                if count_cc:
                    cc += 1
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, nd, count_cc))
                continue
            if t is _FOR or t is _WHILE:
                nd = depth + 1
                if nd > max_nest:
                    max_nest = nd
                if count_cc:
                    cc += 1 + bool(cur.orelse)
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, nd, count_cc))
                continue
            if t is _WITH:
                nd = depth + 1
                if nd > max_nest:
                    max_nest = nd
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, nd, count_cc))
                continue
            if t is _TRY or (_TRYEXCEPT is not None and t is _TRYEXCEPT):
                nd = depth + 1
                if nd > max_nest:
                    max_nest = nd
                if count_cc:
                    cc += len(cur.handlers) + bool(cur.orelse)
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, nd, count_cc))
                continue
            if t is _IFEXP:
                if count_cc:
                    cc += 1
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, depth, count_cc))
                continue
            if t is _ASYNCFOR:
                if count_cc:
                    cc += 1 + bool(cur.orelse)
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, depth, count_cc))
                continue
            if t is _COMP:
                if count_cc:
                    cc += len(cur.ifs) + 1
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, depth, count_cc))
                continue
            if t is _ASSERT:
                if count_cc:
                    cc += 1
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, depth, False))
                continue
            if _MATCH is not None and t is _MATCH:
                if count_cc:
                    contain_underscore = any(
                        getattr(case.pattern, "pattern", False) is None
                        for case in cur.cases
                    )
                    cc += max(0, len(cur.cases) - contain_underscore)
                for ch in ast.iter_child_nodes(cur):
                    stack.append((ch, ctx, depth, count_cc))
                continue
            if t is _FUNCDEF or t is _ASYNCFUNCDEF or t is _CLASSDEF:
                nd = depth + 1 if (t is _FUNCDEF or t is _ASYNCFUNCDEF) else depth
                if nd > max_nest:
                    max_nest = nd
                for ch in cur.body:
                    stack.append(
                        (ch, cur.name if t is not _CLASSDEF else ctx, nd, False)
                    )
                continue
            for ch in ast.iter_child_nodes(cur):
                stack.append((ch, ctx, depth, count_cc))
        N1 += ln1
        N2 += ln2
        return cc, max_nest

    def walk_module_expr(node: ast.AST, depth: int) -> None:
        nonlocal N1, N2, max_depth
        stack: list[tuple[ast.AST, int]] = [(node, depth)]
        while stack:
            cur, d = stack.pop()
            t = type(cur)
            if t is _NAME or t is _CONSTANT or t is _IMPORT or t is _IMPORTFROM:
                continue
            if t is _FUNCDEF or t is _ASYNCFUNCDEF:
                walk_top_func(cur, d)
                continue
            if t is _CLASSDEF:
                walk_top_class(cur, d)
                continue
            if t is _ATTRIBUTE:
                stack.append((cur.value, d))
                continue
            if t is _ASSIGN:
                for tgt in cur.targets:
                    if type(tgt) is not _NAME:
                        stack.append((tgt, d))
                val = cur.value
                vt = type(val)
                if vt is not _CONSTANT and vt is not _NAME:
                    stack.append((val, d))
                continue
            if t is _BINOP:
                N1 += 1
                N2 += 2
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.left, None, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, d))
                sub = _add_halstead_operand(cur.right, None, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, d))
                continue
            if t is _COMPARE:
                ops = cur.ops
                N1 += len(ops)
                for op in ops:
                    ops_add(type(op))
                N2 += 1
                sub = _add_halstead_operand(cur.left, None, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, d))
                for comp in cur.comparators:
                    N2 += 1
                    sub = _add_halstead_operand(comp, None, operands_add)
                    if sub is not None:
                        st = type(sub)
                        if st is not _NAME and st is not _CONSTANT:
                            stack.append((sub, d))
                continue
            if t is _BOOLOP:
                N1 += 1
                ops_add(type(cur.op))
                vals = cur.values
                N2 += len(vals)
                for v in vals:
                    sub = _add_halstead_operand(v, None, operands_add)
                    if sub is not None:
                        st = type(sub)
                        if st is not _NAME and st is not _CONSTANT:
                            stack.append((sub, d))
                continue
            if t is _UNARYOP:
                N1 += 1
                N2 += 1
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.operand, None, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, d))
                continue
            if t is _AUGASSIGN:
                N1 += 1
                N2 += 2
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.target, None, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, d))
                sub = _add_halstead_operand(cur.value, None, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        stack.append((sub, d))
                continue
            if t in _NESTING_TYPES:
                d += 1
                if d > max_depth:
                    max_depth = d
            for ch in ast.iter_child_nodes(cur):
                stack.append((ch, d))

    def walk_top_func(node: ast.FunctionDef | ast.AsyncFunctionDef, depth: int) -> None:
        nonlocal total_cc, num_blocks, max_depth
        depth += 1
        if depth > max_depth:
            max_depth = depth
        body_cc, inner_nest = scan_func_body(node.body, node.name)
        total_cc += 1 + body_cc
        num_blocks += 1
        if depth + inner_nest > max_depth:
            max_depth = depth + inner_nest

    def walk_top_class(node: ast.ClassDef, depth: int) -> None:
        nonlocal total_cc, num_blocks, N1, N2, max_depth
        real_cc = 1
        methods_cc: list[int] = []
        stack: list[ast.AST] = list(reversed(node.body))
        while stack:
            cur = stack.pop()
            ct = type(cur)
            if ct is _FUNCDEF or ct is _ASYNCFUNCDEF:
                m_cc = 1 + _cc_only_body(cur.body)
                methods_cc.append(m_cc)
                real_cc += m_cc
            elif ct is _CLASSDEF:
                continue
            else:
                real_cc += _cc_only_body([cur])
                if ct in (_IF, _FOR, _ASYNCFOR, _WHILE, _WITH, _TRY):
                    sub: list[ast.AST] = list(ast.iter_child_nodes(cur))
                    while sub:
                        sc = sub.pop()
                        sct = type(sc)
                        if sct is _FUNCDEF or sct is _ASYNCFUNCDEF:
                            m_cc = 1 + _cc_only_body(sc.body)
                            methods_cc.append(m_cc)
                            real_cc += m_cc
                        elif sct is _CLASSDEF:
                            continue
                        else:
                            for ch in ast.iter_child_nodes(sc):
                                sub.append(ch)
        n_methods = len(methods_cc)
        if n_methods == 0:
            cls_cc = real_cc
        else:
            cls_cc = int(real_cc / float(n_methods)) + (n_methods > 1)
        total_cc += cls_cc + sum(methods_cc)
        num_blocks += 1 + n_methods

        hstack: list[tuple[ast.AST, str | None, int]] = [
            (stmt, None, depth) for stmt in reversed(node.body)
        ]
        while hstack:
            cur, ctx, d = hstack.pop()
            t = type(cur)
            if t is _FUNCDEF or t is _ASYNCFUNCDEF:
                for stmt in cur.body:
                    hstack.append((stmt, cur.name, d + 1))
                continue
            if t is _CLASSDEF:
                for ch in ast.iter_child_nodes(cur):
                    hstack.append((ch, ctx, d))
                continue
            if t is _NAME or t is _CONSTANT or t is _IMPORT or t is _IMPORTFROM:
                continue
            if t is _ATTRIBUTE:
                hstack.append((cur.value, ctx, d))
                continue
            if t is _ASSIGN:
                for tgt in cur.targets:
                    if type(tgt) is not _NAME:
                        hstack.append((tgt, ctx, d))
                val = cur.value
                vt = type(val)
                if vt is not _CONSTANT and vt is not _NAME:
                    hstack.append((val, ctx, d))
                continue
            if t is _BINOP:
                N1 += 1
                N2 += 2
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.left, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        hstack.append((sub, ctx, d))
                sub = _add_halstead_operand(cur.right, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        hstack.append((sub, ctx, d))
                continue
            if t is _COMPARE:
                ops = cur.ops
                N1 += len(ops)
                for op in ops:
                    ops_add(type(op))
                N2 += 1
                sub = _add_halstead_operand(cur.left, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        hstack.append((sub, ctx, d))
                for comp in cur.comparators:
                    N2 += 1
                    sub = _add_halstead_operand(comp, ctx, operands_add)
                    if sub is not None:
                        st = type(sub)
                        if st is not _NAME and st is not _CONSTANT:
                            hstack.append((sub, ctx, d))
                continue
            if t is _BOOLOP:
                N1 += 1
                ops_add(type(cur.op))
                vals = cur.values
                N2 += len(vals)
                for v in vals:
                    sub = _add_halstead_operand(v, ctx, operands_add)
                    if sub is not None:
                        st = type(sub)
                        if st is not _NAME and st is not _CONSTANT:
                            hstack.append((sub, ctx, d))
                continue
            if t is _UNARYOP:
                N1 += 1
                N2 += 1
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.operand, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        hstack.append((sub, ctx, d))
                continue
            if t is _AUGASSIGN:
                N1 += 1
                N2 += 2
                ops_add(type(cur.op))
                sub = _add_halstead_operand(cur.target, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        hstack.append((sub, ctx, d))
                sub = _add_halstead_operand(cur.value, ctx, operands_add)
                if sub is not None:
                    st = type(sub)
                    if st is not _NAME and st is not _CONSTANT:
                        hstack.append((sub, ctx, d))
                continue
            if t in _NESTING_TYPES:
                d += 1
                if d > max_depth:
                    max_depth = d
            for ch in ast.iter_child_nodes(cur):
                hstack.append((ch, ctx, d))

    for stmt in tree.body:
        st = type(stmt)
        if st is _FUNCDEF or st is _ASYNCFUNCDEF:
            walk_top_func(stmt, 0)
        elif st is _CLASSDEF:
            walk_top_class(stmt, 0)
        else:
            walk_module_expr(stmt, 0)

    return total_cc, num_blocks, len(ops_seen), len(operands_seen), N1, N2, max_depth


def _max_nesting_depth(tree: ast.AST) -> int:
    max_depth = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    nesting_types = _NESTING_TYPES
    iter_children = ast.iter_child_nodes
    while stack:
        node, depth = stack.pop()
        if type(node) in nesting_types:
            depth += 1
            if depth > max_depth:
                max_depth = depth
        for child in iter_children(node):
            stack.append((child, depth))
    return max_depth


def max_nesting_depth(code_string):
    """Calculate maximum nesting depth for Python code using AST."""
    return _max_nesting_depth(ast.parse(code_string))


def analyze_python_complexity(code_string):
    """
    Comprehensive complexity analysis for Python code.
    Computes radon-compatible cyclomatic complexity, Halstead metrics,
    raw line/comment counts, and AST nesting depth in a single AST walk
    and a single lexical pass.

    Args:
        code_string: Python source code to analyze

    Returns:
        Dictionary of complexity metrics

    Raises:
        SyntaxError: If the code cannot be parsed as valid Python
    """
    tree = ast.parse(code_string)

    total_cc, num_blocks, h1, h2, N1, N2, nesting_depth = _analyze_python_ast(tree)
    avg_cc = total_cc / num_blocks if num_blocks else 0

    h = h1 + h2
    N = N1 + N2
    halstead_volume = N * math.log(h, 2) if h else 0
    halstead_difficulty = (h1 * N2) / float(2 * h2) if h2 else 0
    halstead_effort = halstead_difficulty * halstead_volume

    loc, lloc, comments = _raw_python_metrics(code_string)

    mi = (
        171
        - 5.2 * (math.log2(halstead_volume) if halstead_volume > 0 else 0)
        - 0.23 * total_cc
        - 16.2 * (math.log2(loc) if loc > 0 else 0)
    )

    # Normalized scores for aggregation
    norm_cc = total_cc / 10  # Assuming 10 is high complexity
    norm_halstead = math.log2(halstead_volume + 1) / 10
    norm_loc = math.log2(loc + 1) / 10
    norm_nesting = nesting_depth / 5  # Assuming depth 5 is quite nested

    # Complexity Score (weighted sum)
    complexity_score = (
        0.4 * norm_cc + 0.4 * norm_halstead + 0.1 * norm_loc + 0.1 * norm_nesting
    )

    return {
        "cyclomatic_complexity": total_cc,
        "average_cyclomatic_complexity": avg_cc,
        "halstead_volume": halstead_volume,
        "halstead_difficulty": halstead_difficulty,
        "halstead_effort": halstead_effort,
        "lines_of_code": loc,
        "logical_lines_of_code": lloc,
        "comments": comments,
        "maintainability_index": mi,
        "max_nesting_depth": nesting_depth,
        "complexity_score": round(min(complexity_score, 1.0), 3),
    }


def analyze_cpp_complexity(code_string):
    """
    Simple complexity analysis for C/C++/CUDA code using regex patterns.
    Returns metrics similar to Python analysis but using basic text analysis.

    Args:
        code_string: C/C++/CUDA source code to analyze

    Returns:
        Dictionary of complexity metrics
    """
    lines = code_string.split("\n")

    # Count lines of code (excluding empty lines and comments)
    loc = len(lines)
    lloc = 0
    comments = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith("//")
            or stripped.startswith("/*")
            or stripped.endswith("*/")
        ):
            comments += 1
        else:
            lloc += 1

    # Simple cyclomatic complexity - count decision points in one regex pass
    total_cc = 1 + len(_CPP_DECISION_RE.findall(code_string))

    # Estimate nesting depth by counting braces via split on '{'
    if "{" not in code_string:
        max_nesting = 0
    else:
        max_nesting = 0
        current_nesting = 0
        for segment in code_string.split("{")[:-1]:
            if "}" in segment:
                current_nesting = max(0, current_nesting - segment.count("}"))
            current_nesting += 1
            if current_nesting > max_nesting:
                max_nesting = current_nesting

    # Simple maintainability index approximation
    volume = max(1, lloc * math.log2(max(1, total_cc)))
    mi = max(
        0,
        171
        - 5.2 * math.log2(max(1, volume))
        - 0.23 * total_cc
        - 16.2 * math.log2(max(1, loc)),
    )

    # Normalized scores
    norm_cc = min(total_cc / 10, 1.0)
    norm_volume = min(math.log2(volume + 1) / 10, 1.0)
    norm_loc = min(math.log2(loc + 1) / 10, 1.0)
    norm_nesting = min(max_nesting / 5, 1.0)

    complexity_score = (
        0.4 * norm_cc + 0.4 * norm_volume + 0.1 * norm_loc + 0.1 * norm_nesting
    )

    return {
        "cyclomatic_complexity": total_cc,
        "average_cyclomatic_complexity": total_cc,  # Same as total for simplicity
        "halstead_volume": volume,
        "halstead_difficulty": 1.0,  # Placeholder
        "halstead_effort": volume,  # Simplified
        "lines_of_code": loc,
        "logical_lines_of_code": lloc,
        "comments": comments,
        "maintainability_index": mi,
        "max_nesting_depth": max_nesting,
        "complexity_score": round(min(complexity_score, 1.0), 3),
    }


def analyze_generic_complexity(code_string):
    """
    Simple line-based complexity analysis for unknown languages.

    Args:
        code_string: Source code in any language

    Returns:
        Dictionary of basic complexity metrics
    """
    loc = sum(1 for line in code_string.split("\n") if line.strip())

    # Very simple complexity estimate based on code length
    complexity_score = min(math.log2(max(1, loc)) / 10, 1.0)

    return {
        "cyclomatic_complexity": 1,
        "average_cyclomatic_complexity": 1,
        "halstead_volume": max(1, loc),
        "halstead_difficulty": 1.0,
        "halstead_effort": max(1, loc),
        "lines_of_code": loc,
        "logical_lines_of_code": loc,
        "comments": 0,
        "maintainability_index": 100.0,  # Default good score
        "max_nesting_depth": 1,
        "complexity_score": round(complexity_score, 3),
    }


def analyze_code_metrics(code_string, language="python"):
    """
    Analyze code complexity metrics for different programming languages.

    This function routes to appropriate analysis methods based on the language:
    - Python: Full AST-based analysis with Halstead metrics
    - C/C++/CUDA: Regex-based pattern matching analysis
    - Other languages: Simple line-based complexity estimation

    Args:
        code_string: The source code to analyze
        language: Programming language ("python", "cpp", "c", "cuda", etc.)

    Returns:
        Dictionary of complexity metrics including:
        - cyclomatic_complexity: Code complexity measure
        - halstead_volume: Code volume metric
        - lines_of_code: Total lines
        - maintainability_index: Code maintainability score
        - complexity_score: Normalized overall complexity (0-1)
    """
    # Normalize language name
    language = language.lower()

    # For Python, use the full radon-based analysis
    if language == "python":
        try:
            return analyze_python_complexity(code_string)
        except SyntaxError:
            # If Python parsing fails, fall back to C++ analysis
            return analyze_cpp_complexity(code_string)

    # For C/C++/CUDA/Go/Rust and other languages, use regex-based analysis
    elif language in ["cpp", "c", "cuda", "c++", "go", "golang", "rust"]:
        return analyze_cpp_complexity(code_string)

    # For unknown languages, use simple line-based complexity
    else:
        return analyze_generic_complexity(code_string)
