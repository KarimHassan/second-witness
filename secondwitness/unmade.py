"""Failures that come before the function: an object it takes could not be made.

Such a test says nothing about the function. It is easy to take a real disagreement for
one, as when the object is made from a wrong result. So a test is put apart only if

- every failure in it is an error from making an object of a class of the package,
- the class is not the one the method belongs to, and neither the class nor the error
  mentions the function,
- the test file shows that the object goes into a call of the function, and that nothing
  before it, and nothing it is made from, has to do with the function,
- no code of the function's name ran during the test,
- all this is so again when these tests are run without the others.
"""

import ast
import re


def mentions(node, names):
    """True if any of the names stands in the code, as a name, an attribute, a text or a parameter."""
    for n in ast.walk(node):
        said = (n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute)
                else n.arg if isinstance(n, ast.arg) else n.value if isinstance(n, ast.Constant) else None)
        if isinstance(said, str) and said in names:
            return True
    return False


def bound(node):
    """The names a statement gives a value."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def concerned(tree, function):
    """The function's name and every name at the top of the test file that has to do with it."""
    names = {function.rpartition(".")[2]}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {a.asname for a in n.names if a.asname and a.name.split(".")[-1] in names}
    while True:
        more = {b for node in tree.body if mentions(node, names) for b in bound(node)
                if not b.startswith("test")} - names
        if not more:
            return names
        names |= more


def callee(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def statements(fn):
    """Every statement of a function in order, compound ones as well as those inside."""
    return sorted((n for n in ast.walk(fn) if isinstance(n, ast.stmt) and n is not fn),
                  key=lambda n: (n.lineno, -n.end_lineno))


def before(fn, line, names):
    """True if anything before the line has to do with the function."""
    return (mentions(fn.args, names) or any(mentions(d, names) for d in fn.decorator_list)
            or any(mentions(s, names) for s in statements(fn) if s.end_lineno < line))


def goes_in(fn, line, called, names):
    """True if what the call on this line gives visibly goes into a call of the function."""
    inside = [s for s in statements(fn) if s.lineno <= line <= s.end_lineno]
    if not inside:
        return False
    here = inside[-1]
    made = [c for c in ast.walk(here) if isinstance(c, ast.Call) and callee(c) == called
            and c.lineno <= line <= c.end_lineno]
    if not made or any(mentions(a, names) for c in made for a in [*c.args, *c.keywords]):
        return False

    def uses(node, test):
        """A call of the function, or a read of a property, with something inside it."""
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and mentions(n.func, names) or isinstance(n, ast.Attribute) and n.attr in names:
                if any(test(x) for x in ast.walk(n) if x is not n):
                    return True
        return False

    if all(uses(here, lambda x, c=c: x is c) for c in made):
        return True
    if not isinstance(here, (ast.Assign, ast.AnnAssign)):
        return False
    flow = bound(here)
    for s in statements(fn):
        if s.lineno > here.end_lineno:
            if uses(s, lambda x: isinstance(x, ast.Name) and x.id in flow):
                return True
            if isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value and mentions(s.value, flow):
                flow |= bound(s)
    return False


def shows(source, function, name, trace):
    """Whether the test file shows it. `trace` is [(function in the test file, line)], from the
    test inwards, to the line that makes an object of the class `name`."""
    tree = ast.parse(source)
    names = concerned(tree, function)
    if any(mentions(d, {"autouse"}) or any(k.arg == "autouse" for k in getattr(d, "keywords", ()))
           for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
           for d in n.decorator_list):
        return False
    steps = []
    for where, line in trace:
        found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == where
                 and n.lineno <= line <= n.end_lineno]
        if not found:
            return False
        steps.append((found[-1], line, where))
    if not steps:
        return False
    last = function.rpartition(".")[2]
    for (fn, line, where), called in zip(steps, [w for _, _, w in steps[1:]] + [name]):
        if before(fn, line, names):
            return False
        # the first step, or a helper that itself calls the function, must show the way in
        if where in names or fn is steps[0][0]:
            if goes_in(fn, line, called, names):
                return True
            if called not in names:
                return False
        elif mentions(fn, {last}):
            return False
    return False


def candidates(data, source, function, package_files):
    """{test: (class, error)} for the tests that may be put apart after this run."""
    owner, _, last = function.rpartition(".")
    found = {}
    if last.startswith("__"):
        return found
    for test, making in data["unmade"].items():
        name = making[0] and making[0]["class"]
        if (test not in data["uncalled"] or len(making) != data["failures"].get(test)
                or any(m is None or m["class"] != name for m in making) or name == owner):
            continue
        error = making[0]["error"]
        if re.search(rf"\b{re.escape(last)}\b", error) or not known(name, last, package_files):
            continue
        if all(shows(source, function, name, m["trace"]) for m in making):
            found[test] = name, error
    return found


def known(name, last, package_files):
    """True if the package has one class of this name, and it does not mention the function."""
    found = []
    for path in package_files:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if name in text:
            try:
                found += [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ClassDef) and n.name == name]
            except (SyntaxError, ValueError):
                return False
    return len(found) == 1 and not mentions(found[0], {last})
