"""Static facts only. Never import the code being indexed."""

import ast
import importlib.util
import re
from pathlib import PurePosixPath

WORD = re.compile(r"[a-zA-Z][a-zA-Z0-9]{1,60}")


def terms(text):
    return WORD.findall(re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())


def module_name(path):
    return (
        str(PurePosixPath(path).with_suffix(""))
        .removeprefix("src/")
        .replace("/", ".")
        .removesuffix(".__init__")
    )


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return (dotted(node.value) or "?") + "." + node.attr
    return ""


def signature(node):
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(map(ast.unparse, node.bases))
        return "class " + node.name + (f"({bases})" if bases else "")
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        # Default values can contain large literals or secrets.
        args = node.args
        args.defaults = [ast.Constant(Ellipsis) for _ in args.defaults]
        args.kw_defaults = [ast.Constant(Ellipsis) if x else None for x in args.kw_defaults]
        result = ("async " if isinstance(node, ast.AsyncFunctionDef) else "") + node.name
        return (
            result
            + "("
            + ast.unparse(args)
            + ")"
            + (" -> " + ast.unparse(node.returns) if node.returns else "")
        )
    return ast.unparse(node.annotation) if isinstance(node, ast.AnnAssign) else ""


class PythonFacts(ast.NodeVisitor):
    def __init__(self, db, path, module, lines, tree):
        self.db, self.path, self.module = db, path, module
        self.lines, self.scope, self.aliases = lines, "", {}
        self.exports = None
        self.classes = []
        self.locals = {n.name for n in tree.body if hasattr(n, "name")}
        self.locals.update(
            n.target.id
            for n in tree.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
        )
        for node in tree.body:
            # Match visit_Assign, including uses in functions preceding the assignment.
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                self.locals.add(node.targets[0].id)
            if (
                isinstance(node, ast.Assign)
                and any(dotted(t) == "__all__" for t in node.targets)
                and isinstance(node.value, (ast.List, ast.Tuple))
            ):
                self.exports = {n.value for n in node.value.elts if isinstance(n, ast.Constant)}
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports(node)
        self.visit(tree)

    def edge(self, node, kind, target, certainty="inferred"):
        if target:
            self.db.execute(
                "INSERT INTO edges VALUES(?,?,?,?,?,?,?)",
                (self.path, self.scope, node.lineno, node.end_lineno, kind, target, certainty),
            )

    def imports(self, node):
        prefix = ""
        if isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            if node.level:
                package = (
                    self.module
                    if self.path.endswith("__init__.py")
                    else self.module.rpartition(".")[0]
                )
                try:
                    prefix = importlib.util.resolve_name(prefix, package)
                except (ImportError, ValueError):
                    pass
            prefix += "."
        for alias in node.names:
            target = prefix + alias.name
            local = alias.asname or alias.name.split(".")[0]
            self.aliases[local] = target if prefix or alias.asname else local
            self.edge(alias, "import", target, "syntax")
            if self.exports and local in self.exports:
                self.edge(alias, "export", target, "syntax")

    def visit_Import(self, node):
        if self.scope or node.col_offset:
            self.imports(node)

    visit_ImportFrom = visit_Import

    def resolve(self, name):
        first, dot, rest = name.partition(".")
        if first in ("self", "cls") and self.classes:
            return self.module + "." + self.classes[-1] + dot + rest
        if first in self.aliases:
            return self.aliases[first] + dot + rest
        if first in self.locals:
            return self.module + "." + name
        return name

    def visit_Call(self, node):
        self.edge(node, "call", self.resolve(dotted(node.func)))
        if isinstance(node.func, ast.Attribute):
            self.visit(node.func.value)
        elif not isinstance(node.func, ast.Name):
            self.visit(node.func)
        for child in [*node.args, *node.keywords]:
            self.visit(child)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            self.edge(node, "ref", self.resolve(dotted(node)))
        if not isinstance(node.value, ast.Name):
            self.visit(node.value)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and (node.id in self.aliases or node.id in self.locals):
            self.edge(node, "ref", self.resolve(node.id))

    def definition(self, node, name, kind):
        parent, aliases = self.scope, self.aliases.copy()
        self.scope = (parent + "." if parent else "") + name
        start = min([node.lineno] + [n.lineno for n in getattr(node, "decorator_list", [])])
        public = (
            name in self.exports
            if not parent and self.exports is not None
            else not any(x.startswith("_") for x in self.scope.split("."))
        )
        if kind == "class":
            self.classes.append(self.scope)
            for base in node.bases:
                self.edge(base, "inherits", self.resolve(dotted(base)))
        self.generic_visit(node)
        if kind == "class":
            self.classes.pop()
        summary = signature(node).replace("\n", " ")
        # Task maps need parameter names. Keep type detail for exact lookups.
        brief = ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in ast.iter_child_nodes(node.args):
                if isinstance(arg, ast.arg):
                    arg.annotation = None
            node.returns = None
            untyped = signature(node)
            if untyped != summary:
                brief = untyped
        add_symbol(
            self.db,
            self.path,
            self.scope,
            kind,
            start,
            node.end_lineno,
            summary,
            public,
            self.lines[start - 1 : node.end_lineno] if kind != "class" else [summary],
            brief,
        )
        self.scope, self.aliases = parent, aliases

    def visit_ClassDef(self, node):
        self.definition(node, node.name, "class")

    def visit_FunctionDef(self, node):
        kind = "method" if self.classes and self.classes[-1] == self.scope else "function"
        self.definition(node, node.name, kind)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and (not self.scope or self.scope in self.classes):
            self.definition(node, node.target.id, "field" if self.scope else "type")
        else:
            self.generic_visit(node)

    def visit_Assign(self, node):
        if not self.scope and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self.definition(node, node.targets[0].id, "variable")
        else:
            self.generic_visit(node)

    def visit_TypeAlias(self, node):
        self.definition(node, node.name.id, "type")


def add_symbol(db, path, name, kind, first, last, sig, public, lines, brief=""):
    row = db.execute(
        "INSERT INTO symbols VALUES(?,?,?,?,?,?,?,?)",
        (
            path,
            name,
            kind,
            first,
            last,
            sig[:237] + "..." if len(sig) > 240 else sig,
            int(public),
            brief[:237] + "..." if len(brief) > 240 else brief,
        ),
    )
    # Bag of distinct terms. No recoverable line order or code snippets.
    words = " ".join(sorted(set(terms(" ".join(lines)))))
    db.execute(
        "INSERT INTO search(rowid,names,words) VALUES(?,?,?)",
        (row.lastrowid, " ".join(terms(name + " " + path)), words),
    )


def extract(db, path, text):
    lines = text.splitlines()
    module = module_name(path)
    kind = "text"
    if path.endswith((".py", ".pyi")) or path == "repo-intel":
        try:
            db.execute("SAVEPOINT parse")
            tree = ast.parse(text)
            PythonFacts(db, path, module, lines, tree)
        except (SyntaxError, ValueError, RecursionError):
            db.execute("ROLLBACK TO parse")
            db.execute("RELEASE parse")
            kind = "syntax-error"
        else:
            db.execute("RELEASE parse")
            kind = "package" if path.endswith("/__init__.py") else "module"
            lines = lines[
                : min((n.lineno - 1 for n in tree.body if hasattr(n, "name")), default=len(lines))
            ]
    elif path.endswith((".md", ".rst")):
        kind = "doc"
        for i, line in enumerate(lines, 1):
            for target in re.findall(r"(?:\b(?:mmp_kg|tools)\.[\w.]+|[\w/.-]+\.py\b)", line):
                db.execute(
                    "INSERT INTO edges VALUES(?,?,?,?,?,?,?)",
                    (path, "", i, i, "doc", target.rstrip("."), "syntax"),
                )
    add_symbol(db, path, "", kind, 1, max(1, len(text.splitlines())), "", True, lines)
    return module, kind
