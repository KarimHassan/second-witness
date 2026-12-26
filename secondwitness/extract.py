"""Pull a function's source apart into the two things a test author may see."""

import ast
import importlib
import inspect
import os
import textwrap


def pieces(module, funcname, source=None):
    """Return (signature, docstring, body) for a function.

    `source` lets the caller pass already-faulted module source; otherwise the
    installed module is read.
    """
    if source is None:
        mod = importlib.import_module(module)
        source = inspect.getsource(mod)
    tree = ast.parse(source)
    # the last definition is the one Python keeps; typing.overload stubs come before it
    for node in reversed(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name == funcname:
            lines = source.splitlines()
            whole = "\n".join(lines[node.lineno - 1: node.end_lineno])
            doc = ast.get_docstring(node, clean=False) or ""
            sig_end = node.body[0].lineno - 1          # first statement
            signature = "\n".join(lines[node.lineno - 1: sig_end])
            body_start = node.body[1].lineno - 1 if len(node.body) > 1 else node.end_lineno
            body = textwrap.dedent("\n".join(lines[body_start: node.end_lineno]))
            return signature, doc, body, whole
    raise LookupError(funcname)


# The rest belongs to methods: what a caller of a class may see.

KINDS = ("property", "cached_property", "functools.cached_property", "staticmethod", "classmethod")
# bases that need nothing from another file to make an object
KNOWN = ("object", "ABC", "abc.ABC", "Protocol", "Generic", "NamedTuple", "TypedDict",
         "BaseModel", "pydantic.BaseModel", "Exception", "ValueError", "RuntimeError")


def bare(node, keep=()):
    """The def line without comments, and only the decorators in `keep`: others can
    describe the code."""
    node = ast.parse(ast.unparse(node)).body[0]
    node.body = []
    node.decorator_list = [d for d in node.decorator_list if ast.unparse(d) in keep]
    return ast.unparse(node)


def members(cls):
    """{name: node} for the methods of a class; the getter where a property has a setter."""
    return {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not any(isinstance(d, ast.Attribute) and d.attr in ("setter", "deleter")
                        for d in n.decorator_list)}


def line(tree, cls):
    """(the class and those it is built on in this file, True if any other is unknown)"""
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    found, left, unknown = [], [cls], False
    while left:
        one = left.pop(0)
        if one in found:
            continue
        found.append(one)
        for base in one.bases:
            name = ast.unparse(base).split("[")[0]
            if name in classes:
                left.append(classes[name])
            elif name not in KNOWN:
                unknown = True
    return found, unknown


def makes(tree, cls):
    """(the __init__ or None, the fields, True if it cannot be seen how to make one)"""
    family, unknown = line(tree, cls)
    init = next((members(one)["__init__"] for one in family if "__init__" in members(one)), None)
    if init and not init.args.kwarg:
        return init, [], False
    # without an __init__, or with one that takes any name, the fields say what to give
    fields = [ast.unparse(n) for one in reversed(family) for n in one.body
              if isinstance(n, ast.AnnAssign)]
    return init, fields, unknown and not init


def outline(source, name):
    """(signature, documentation, what the author of tests depends on) of a function or of
    a method given as Class.method. For a method the signature is the class as a caller
    sees it: how to make one, and the first line on each of the other public methods."""
    tree = ast.parse(source)
    if "." not in name:
        node = next((n for n in reversed(tree.body)
                     if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if node is None:
            raise LookupError(name)
        return bare(node), ast.get_docstring(node, clean=False) or "", bare(node)
    owner, method = name.split(".", 1)
    cls = next((n for n in reversed(tree.body)
                if isinstance(n, ast.ClassDef) and n.name == owner), None)
    node = members(cls).get(method) if cls else None
    if not isinstance(node, ast.FunctionDef):
        raise LookupError(name)

    def shown(n, first=False):
        doc = ast.get_docstring(n) or ""
        text = bare(n, KINDS)
        if doc:
            doc = doc.splitlines()[0] if first else doc
            text += "\n" + textwrap.indent(f'"""{doc}"""', "    ")
        return textwrap.indent(text, "    ")

    init, fields, _ = makes(tree, cls)
    bases = ", ".join(ast.unparse(b) for b in cls.bases)
    top = [f"class {owner}({bases}):" if bases else f"class {owner}:"]
    decorated = [d for d in map(ast.unparse, cls.decorator_list) if "dataclass" in d]
    top[:0] = [f"@{d}" for d in decorated]
    if ast.get_docstring(cls):
        top.append(textwrap.indent(f'"""{ast.get_docstring(cls)}"""', "    "))
    top += ["    " + f for f in fields]
    if init:
        top.append(shown(init))
    own = textwrap.indent(bare(node, KINDS), "    ")
    others = [shown(n, first=True) for one in reversed(line(tree, cls)[0])
              for m, n in members(one).items() if not m.startswith("_") and m != method]
    return ("\n\n".join(["\n".join(top), *others, own]),
            ast.get_docstring(node, clean=False) or "", "\n".join([*top, own]))


def package(root, module):
    """(tree, find) for the code of the package that `module`, a full name, belongs to.
    `root` is the folder that holds the package."""
    trees = {}

    def tree(where):
        if where not in trees:
            path = os.path.join(root, *where.split("."))
            path = next((p for p in (path + ".py", os.path.join(path, "__init__.py"))
                         if os.path.isfile(p)), None)
            try:
                with open(path or os.devnull, encoding="utf-8") as fh:
                    trees[where] = ast.parse(fh.read()), bool(path) and path.endswith("__init__.py")
            except (SyntaxError, UnicodeDecodeError):
                trees[where] = ast.parse(""), False
        return trees[where]

    def find(where, wanted, steps=6):
        """(module, class) of a name as used in a module, through imports in the package."""
        code, is_folder = tree(where)
        for node in ast.walk(code):
            if isinstance(node, ast.ClassDef) and node.name == wanted and node in code.body:
                return where, node
            if isinstance(node, ast.ImportFrom) and steps:
                for one in node.names:
                    if (one.asname or one.name) == wanted:
                        parts = where.split(".") if is_folder else where.split(".")[:-1]
                        parts = parts[:len(parts) - node.level + 1] if node.level else []
                        source = ".".join([*parts, *([node.module] if node.module else [])])
                        if source.split(".")[0] == module.split(".")[0]:
                            return find(source, one.name, steps - 1)
        return None

    return tree, find


def makeable(root, module, name):
    """Whether the package says how to make a `name`: its __init__, or the first among the
    classes it is built on, comes before any class from outside the package."""
    tree, find = package(root, module)
    left, seen = [(module, name)], set()
    while left:
        where, wanted = left.pop(0)
        found = find(where, wanted)
        if not found:
            if wanted in KNOWN:
                continue
            return False
        where, cls = found
        if (where, cls.name) in seen:
            continue
        seen.add((where, cls.name))
        if "__init__" in members(cls):
            return True
        left[:0] = [(where, ast.unparse(b).split("[")[0]) for b in cls.bases]
    return True


def types(root, module, name, most=8):
    """How to make the objects of the package that a function takes and returns: the
    outline of each class named in its annotations, and in the fields of those. "" if
    there are none. `module` is the full name, `root` the folder that holds the package."""
    tree, find = package(root, module)

    def named(note):
        """The names in an annotation, which may be text."""
        if note is None:
            return []
        found = []
        for n in ast.walk(note):
            if isinstance(n, ast.Name):
                found.append(n.id)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                try:
                    found += named(ast.parse(n.value, mode="eval").body)
                except SyntaxError:
                    pass
        return found

    def asked(fn):
        a = fn.args
        return [w for x in [*a.posonlyargs, *a.args, *a.kwonlyargs] for w in named(x.annotation)]

    code, _ = tree(module)
    owner, _, method = name.rpartition(".")
    left, seen, shown = [], set(), []
    if owner:
        cls = [n for n in code.body if isinstance(n, ast.ClassDef) and n.name == owner][-1]
        fn = members(cls)[method]
        init, fields, unknown = makes(code, cls)
        left += asked(init) if init else []
        left += [w for f in fields for w in named(ast.parse(f).body[0].annotation)]
        # where this file does not say how to make one, the classes it is built on do
        left += [] if not unknown else [w for one in line(code, cls)[0] for b in one.bases for w in named(b)]
        seen.add((module, owner))
    else:
        fn = [n for n in code.body if isinstance(n, ast.FunctionDef) and n.name == name][-1]
    left = [(module, w) for w in [*asked(fn), *left, *named(fn.returns)]]
    while left and len(shown) < most:
        found = find(*left.pop(0))
        if not found or (found[0], found[1].name) in seen:
            continue
        where, cls = found
        seen.add((where, cls.name))
        init, fields, _ = makes(tree(where)[0], cls)
        top = [f"# from {where} import {cls.name}"]
        top += [f"@{d}" for d in map(ast.unparse, cls.decorator_list) if "dataclass" in d]
        bases = ", ".join(map(ast.unparse, cls.bases))
        top += [f"class {cls.name}({bases}):" if bases else f"class {cls.name}:"]
        doc = ast.get_docstring(cls) or ""
        if doc:
            top.append(textwrap.indent(f'"""{doc[:1500]}"""', "    "))
        if "Enum" in bases or "Flag" in bases:
            fields = [ast.unparse(n) for n in cls.body if isinstance(n, ast.Assign)]
        top += [textwrap.indent(f, "    ") for f in fields]
        if init:
            top.append(textwrap.indent(bare(init), "    "))
            left += [(where, w) for w in asked(init)]
        shown.append("\n".join(top if fields or init else [*top, "    ..."]))
        left += [(where, w) for f in fields for w in named(getattr(ast.parse(f).body[0], "annotation", None))]
        left += [(where, w) for b in cls.bases for w in named(b)]
    return "\n\n".join(shown)
