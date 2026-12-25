"""Failures that come before the function: an object it takes could not be made.

Such a test most likely says nothing about the function. It is easy to take a real
disagreement for one, as when the object is made from a wrong result. So these tests are
still shown, in a line of their own, and a test is put there only if

- every failure in it is an error from making an object of one class of the package,
- the class is not the one the method belongs to, nor built on it; neither the class nor the
  error mentions the function, and the function's documentation does not name the class,
- the test file shows that the object goes into a call of the function, that the error is not
  one the test waits for, and that nothing before it, and nothing it is made from, has to do
  with the function,
- no code of the function's name ran during the test,
- all this is so again when these tests are run without the others.
"""

import ast
import functools
import re

WAITS = ("raises", "warns", "assertRaises", "assertRaisesRegex", "assertWarns", "assertWarnsRegex")
MOST = 500                   # tests to run again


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


def callee(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def statements(fn):
    """Every statement of a function in order, compound ones as well as those inside."""
    return sorted((n for n in ast.walk(fn) if isinstance(n, ast.stmt) and n is not fn),
                  key=lambda n: (n.lineno, -n.end_lineno))


class File:
    """What a test file shows about the function."""

    def __init__(self, source, function):
        self.tree = ast.parse(source)
        self.owner, _, self.last = function.rpartition(".")
        self.direct = {self.last}              # the function and other names it is given by an import
        for n in ast.walk(self.tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                self.direct |= {a.asname for a in n.names if a.asname and a.name.split(".")[-1] == self.last}
        # and every name at the top, or in a class, that has to do with it
        self.names = set(self.direct)
        parts = [n for top in self.tree.body for n in ([top, *top.body] if isinstance(top, ast.ClassDef) else [top])]
        while True:
            more = {b for n in parts if not isinstance(n, ast.ClassDef) and mentions(n, self.names)
                    for b in bound(n) if not b.startswith("test")} - self.names
            if not more:
                break
            self.names |= more
        self.functions = [n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)]
        # something that runs before each test by itself
        self.always = any(n.name in self.names and (
            re.match(r"set_?up|teardown", n.name, re.I)
            or any(k.arg == "autouse" for d in n.decorator_list for k in getattr(d, "keywords", ())))
            for n in self.functions)

    def before(self, fn, line):
        """True if anything before the line, or a loop around it, has to do with the function."""
        if mentions(fn.args, self.names) or any(mentions(d, self.names) for d in fn.decorator_list):
            return True
        for s in statements(fn):
            if s.end_lineno < line and mentions(s, self.names):
                return True
            if s.lineno <= line <= s.end_lineno and hasattr(s, "body"):
                heads = [x for f, x in ast.iter_fields(s) if f not in ("body", "orelse", "finalbody", "handlers")]
                heads = [y for x in heads for y in (x if isinstance(x, list) else [x]) if isinstance(y, ast.AST)]
                if any(mentions(h, self.names) for h in heads):
                    return True
                if isinstance(s, ast.With) and any(
                        isinstance(c, ast.Call) and callee(c) in WAITS for i in s.items for c in ast.walk(i)):
                    return True
                if isinstance(s, (ast.For, ast.While)) and any(
                        mentions(x, self.names) for x in s.body if not x.lineno <= line <= x.end_lineno):
                    return True
        return False

    def takes(self, node, test):
        """True if a call of the function in this code takes something for which `test` holds."""
        for n in ast.walk(node):
            given = []
            if isinstance(n, ast.Call) and callee(n) in self.direct:
                given = [*n.args, *n.keywords]
                if self.owner and isinstance(n.func, ast.Attribute):
                    given.append(n.func.value)
            elif isinstance(n, ast.Attribute) and n.attr == self.last and self.owner:
                given = [n.value]              # a property
            if any(test(x) for g in given for x in ast.walk(g)):
                return True
        return False

    def flows(self, fn, line, flow):
        """True if a variable goes into a call of the function after this line."""
        def test(x):
            return isinstance(x, ast.Name) and x.id in flow
        for s in statements(fn):
            if s.lineno > line:
                if self.takes(s, test) or self.helped(s, test):
                    return True
                if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and mentions(s.value, flow):
                    flow = flow | self.given(s)
        return False

    @staticmethod
    def given(s):
        return {s.targets[0].id} if len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) else set()

    def helped(self, node, test):
        """True if a helper of the test file takes it and gives it to the function."""
        for n in ast.walk(node):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
                continue
            helper = [f for f in self.functions if f.name == n.func.id and f in self.tree.body]
            if len(helper) != 1 or helper[0].name not in self.names:
                continue
            a = helper[0].args
            places = [x.arg for x in [*a.posonlyargs, *a.args]]
            given = {places[i] for i, x in enumerate(n.args[:len(places)]) if any(map(test, ast.walk(x)))}
            given |= {k.arg for k in n.keywords if k.arg and any(map(test, ast.walk(k.value)))}
            if given and self.flows(helper[0], helper[0].lineno, given):
                return True
        return False

    def goes_in(self, fn, line, called):
        """True if what the call on this line gives visibly goes into a call of the function."""
        inside = [s for s in statements(fn) if s.lineno <= line <= s.end_lineno]
        made = [c for c in ast.walk(inside[-1]) if isinstance(c, ast.Call) and callee(c) == called
                and c.lineno <= line <= c.end_lineno] if inside else []
        if not made or any(mentions(a, self.names | {"self", "cls"}) for c in made for a in [*c.args, *c.keywords]):
            return False
        here = inside[-1]
        if all(self.takes(here, lambda x, c=c: x is c) or self.helped(here, lambda x, c=c: x is c) for c in made):
            return True
        return (isinstance(here, ast.Assign) and isinstance(here.value, ast.Call) and bool(self.given(here))
                and self.flows(fn, here.end_lineno, self.given(here)))

    def shows(self, name, trace):
        """`trace` is [(function in the test file, line)], from the test inwards, to the line that
        makes an object of the class `name`. Helpers on the way must have nothing to do with the
        function, and the first of them, or the object, must go into it."""
        steps = []
        for where, line in trace:
            found = [n for n in self.functions if n.name == where and n.lineno <= line <= n.end_lineno]
            if not found:
                return False
            steps.append((found[-1], line))
        if self.always or not steps:
            return False
        called = [fn.name for fn, _ in steps[1:]] + [name]
        if any(self.before(fn, line) for fn, line in steps) or any(
                fn.name in self.names for fn, _ in steps[1:]):
            return False
        return self.goes_in(*steps[0], called[0])


def candidates(data, source, function, doc, package_files):
    """{test: (class, error)} for the tests that may be put apart after this run."""
    owner, _, last = function.rpartition(".")
    if last.startswith("__") or not any(any(m) for m in data["unmade"].values()):
        return {}
    try:
        file, found = File(source.lstrip("\ufeff"), function), {}
        for test, making in data["unmade"].items():
            if (test not in data["uncalled"] or len(making) != data["failures"].get(test)
                    or None in making or len({m["class"] for m in making}) != 1):
                continue
            name, error = making[0]["class"], making[0]["error"]
            if re.search(rf"\b{re.escape(last)}\b", error) or re.search(rf"\b{re.escape(name)}\b", doc):
                continue
            if clear(name, owner, last, tuple(package_files)) and all(file.shows(name, m["trace"]) for m in making):
                found[test] = name, error
    except (OSError, SyntaxError, ValueError, RecursionError):
        return {}
    return found if len(found) <= MOST else {}


@functools.lru_cache
def clear(name, owner, last, package_files):
    """True if the package has one class of this name, not built on the owner of the method, and
    it does not mention the function."""
    bases, found = {}, []
    for path in package_files:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if re.search(rf"\bclass {re.escape(name)}\b", text) or owner and re.search(r"^\s*class \w+\(", text, re.M):
            for n in ast.walk(ast.parse(text)):
                if isinstance(n, ast.ClassDef):
                    bases.setdefault(n.name, set()).update(ast.unparse(b).split("[")[0].split(".")[-1] for b in n.bases)
                    found += [n] if n.name == name else []
    line, left = set(), [name]
    while left:
        one = left.pop()
        if one not in line:
            line.add(one)
            left += bases.get(one, ())
    return (len(found) == 1 and owner not in line
            and not re.search(rf"\b{re.escape(last)}\b", ast.unparse(found[0])))
