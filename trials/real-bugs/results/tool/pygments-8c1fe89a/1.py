import re
from io import StringIO

import pytest

from pygments.formatters.html import HtmlFormatter
from pygments.style import Style
from pygments.token import Comment, Keyword


class ProbeStyle(Style):
    background_color = "#123456"
    styles = {
        Keyword: "bold #00FF00",
        Comment: "#999999",
    }


def make(**options):
    options.setdefault("style", ProbeStyle)
    return HtmlFormatter(**options)


def parse_css(css):
    """Return a list of (selectors, declarations), ignoring comments and layout."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = []
    for selector_text, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        selectors = [" ".join(s.split()) for s in selector_text.split(",")]
        declarations = {}
        for item in body.split(";"):
            if ":" in item:
                key, value = item.split(":", 1)
                declarations[key.strip().lower()] = value.strip().lower()
        rules.append((selectors, declarations))
    return rules


def all_selectors(css):
    return {s for selectors, _ in parse_css(css) for s in selectors}


def declarations_for(css, selector):
    found = {}
    for selectors, declarations in parse_css(css):
        if selector in selectors:
            found.update(declarations)
    return found


def emitted_class(formatter, ttype, text):
    out = StringIO()
    formatter.format([(ttype, text)], out)
    match = re.search(r'<span class="([^"]*)">' + re.escape(text), out.getvalue())
    assert match is not None
    return match.group(1)


def test_returns_string():
    assert isinstance(make().get_style_defs(), str)


@pytest.mark.parametrize(
    "ttype, text, prop, value",
    [
        # "#00FF00" in the style, compared in lower case
        (Keyword, "def", "color", "#00ff00"),
        # "bold" in the style means font-weight: bold
        (Keyword, "def", "font-weight", "bold"),
        # "#999999" in the style
        (Comment, "note", "color", "#999999"),
    ],
)
def test_rules_target_classes_used_by_formatter(ttype, text, prop, value):
    formatter = make()
    cls = emitted_class(formatter, ttype, text)
    # no arg and no cssclass: selector is just "." + cls
    assert declarations_for(formatter.get_style_defs(), "." + cls)[prop] == value


def test_default_arg_without_cssclass_matches_empty_string():
    formatter = make()
    assert formatter.get_style_defs() == formatter.get_style_defs("")


def test_string_arg_is_prepended():
    formatter = make()
    cls = emitted_class(formatter, Keyword, "def")
    css = formatter.get_style_defs("td .code")
    # "td .code" + " ." + cls
    expected = "td .code ." + cls
    assert declarations_for(css, expected)["color"] == "#00ff00"
    assert "." + cls not in all_selectors(css)


@pytest.mark.parametrize("container", [list, tuple])
def test_multiple_prefixes_share_each_token_rule(container):
    formatter = make()
    cls = emitted_class(formatter, Comment, "note")
    css = formatter.get_style_defs(container(["div.syntax pre", "pre.syntax"]))
    # each prefix + " ." + cls
    first = "div.syntax pre ." + cls
    second = "pre.syntax ." + cls
    matching = [(s, d) for s, d in parse_css(css) if first in s or second in s]
    assert matching
    for selectors, _ in matching:
        assert first in selectors
        assert second in selectors
    assert declarations_for(css, first)["color"] == "#999999"
    assert declarations_for(css, second)["color"] == "#999999"


def test_cssclass_becomes_default_selector():
    formatter = make(cssclass="source")
    cls = emitted_class(formatter, Keyword, "def")
    css = formatter.get_style_defs()
    # "." + "source" + " ." + cls
    assert declarations_for(css, ".source ." + cls)["color"] == "#00ff00"
    assert "." + cls not in all_selectors(css)


def test_explicit_arg_overrides_cssclass_default():
    formatter = make(cssclass="source")
    cls = emitted_class(formatter, Keyword, "def")
    selectors = all_selectors(formatter.get_style_defs(".other"))
    # ".other" + " ." + cls
    assert ".other ." + cls in selectors
    assert ".source ." + cls not in selectors


def test_classprefix_applies_to_token_classes():
    plain_cls = emitted_class(make(), Keyword, "def")
    formatter = make(classprefix="pg-")
    cls = emitted_class(formatter, Keyword, "def")
    # "pg-" + unprefixed class
    assert cls == "pg-" + plain_cls
    css = formatter.get_style_defs()
    assert declarations_for(css, "." + cls)["color"] == "#00ff00"
    assert "." + plain_cls not in all_selectors(css)


def test_classprefix_combines_with_arg():
    plain_cls = emitted_class(make(), Keyword, "def")
    css = make(classprefix="pg-").get_style_defs("div")
    # "div" + " ." + "pg-" + class
    assert "div .pg-" + plain_cls in all_selectors(css)


def test_background_color_is_output_for_wrapping_element():
    css = make().get_style_defs(".wrapper")
    declarations = declarations_for(css, ".wrapper")
    background = declarations.get("background", declarations.get("background-color", ""))
    # ProbeStyle.background_color = "#123456"
    assert "#123456" in background


def test_nobackground_omits_background_color():
    css = make(nobackground=True).get_style_defs(".wrapper")
    # the only source of "#123456" is the style's background color
    assert "#123456" not in css.lower()


def test_repeated_calls_do_not_leak_prefixes():
    formatter = make()
    before = formatter.get_style_defs()
    formatter.get_style_defs(["a", "b"])
    assert formatter.get_style_defs() == before


# LOOKS WRONG: the class documentation gives the signature get_style_defs(arg=''), I would expect arg=None as in the method itself, because None and '' differ once cssclass is set.
# LOOKS WRONG: nobackground "automatically defaults to False when there is no wrapping element", I would expect the background to be omitted (effectively True) when no arg is given, because there is no element to colour.
# LOOKS WRONG: the nobackground text refers to a `get_syntax_defs` method, I would expect `get_style_defs`, because no method of the former name is listed.
# LOOKS WRONG: the CSS examples use classes .kw and .cm, I would expect .k and .c, because those are the usual Pygments short names for Keyword and Comment.
# NOT SETTLED: whether arg also scopes the non-token rules such as line-number styles: should these be prefixed with the given selectors or stay global?
