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
