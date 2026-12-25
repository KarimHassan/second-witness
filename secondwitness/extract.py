"""Pull a function's source apart into the two things a test author may see."""

import ast
import importlib
import inspect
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
