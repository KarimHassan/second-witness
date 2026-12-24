"""Build a copy of a package with one fault applied inside one function.

The edit is scoped to the target function's own source span, so an identical
line elsewhere in the module is left alone. Nothing in the real installation
is touched: each variant is a separate tree on sys.path, and the package's
bulky data directory is symlinked rather than copied.
"""

import ast
import os
import shutil


def _function_span(source, funcname):
    """Return (start, end) character offsets of funcname's source."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == funcname:
            lines = source.splitlines(keepends=True)
            start = sum(len(x) for x in lines[: node.lineno - 1])
            end = sum(len(x) for x in lines[: node.end_lineno])
            return start, end
    raise LookupError(f"no top-level function {funcname!r}")


def apply_fault(source, fault):
    """Apply one fault to a module's source. Raises if it does not match once."""
    start, end = _function_span(source, fault.target)
    body = source[start:end]
    n = body.count(fault.old)
    if n != 1:
        raise ValueError(
            f"{fault.fid}: pattern occurs {n} times in {fault.target}, expected 1"
        )
    return source[:start] + body.replace(fault.old, fault.new) + source[end:]


def build(pkg_dir, out_dir, fault=None, data_dirs=("data",)):
    """Copy pkg_dir to out_dir/<pkgname>, optionally with one fault applied.

    Returns the directory to put on sys.path.
    """
    name = os.path.basename(pkg_dir.rstrip("/"))
    dest = os.path.join(out_dir, name)
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(out_dir, exist_ok=True)

    if os.path.isfile(pkg_dir):                # a one-file package
        shutil.copy(pkg_dir, dest)
        _edit(out_dir, fault)
        return out_dir

    def ignore(d, names):
        rel = os.path.relpath(d, pkg_dir)
        skip = {"__pycache__"}
        if rel == ".":
            skip |= {x for x in data_dirs if os.path.isdir(os.path.join(pkg_dir, x))}
        return [n for n in names if n in skip]

    shutil.copytree(pkg_dir, dest, ignore=ignore)
    for d in data_dirs:
        src = os.path.join(pkg_dir, d)
        if os.path.isdir(src):
            os.symlink(src, os.path.join(dest, d))

    _edit(out_dir, fault)
    return out_dir


def _edit(out_dir, fault):
    if fault is None:
        return
    path = os.path.join(out_dir, fault.relpath)
    with open(path) as fh:
        source = fh.read()
    with open(path, "w") as fh:
        fh.write(apply_fault(source, fault))
