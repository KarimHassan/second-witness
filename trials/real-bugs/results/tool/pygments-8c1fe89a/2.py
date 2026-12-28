import io
import re

import pytest

from pygments.formatters.html import HtmlFormatter
from pygments.style import Style
from pygments.token import Comment, Keyword


class ProbeStyle(Style):
    background_color = "#abcdef"
    styles = {
        Keyword: "bold #00ff00",
        Comment: "#999999",
    }


class OtherStyle(Style):
    styles = {
        Keyword: "#ff0000",
    }


def make(**options):
    options.setdefault("style", ProbeStyle)
    return HtmlFormatter(**options)


def css_class(formatter, ttype):
    """Return the class the formatter itself puts on a token of this type."""
    out = io.StringIO()
    formatter.format([(ttype, "probe")], out)
    match = re.search(r'<span class="([^"]+)">probe</span>', out.getvalue())
    assert match is not None
    return match.group(1)


def rules(css):
    """Parse CSS into (selectors, declarations), ignoring comments and layout."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    parsed = []
    for selector_text, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        selectors = [" ".join(s.split()) for s in selector_text.split(",")]
        declarations = {}
        for item in body.split(";"):
            if ":" in item:
                name, value = item.split(":", 1)
                declarations[name.strip().lower()] = value.strip().lower()
        parsed.append((selectors, declarations))
    return parsed


def rule_for(css, selector):
    found = [(s, d) for s, d in rules(css) if selector in s]
    assert len(found) == 1, (selector, css)
    return found[0]


def test_returns_string():
    assert isinstance(make().get_style_defs(".x"), str)


@pytest.mark.parametrize("prefix", [".code", "td .code", "div.syntax pre"])
def test_string_arg_is_prepended_to_token_class(prefix):
    formatter = make()
    cls = css_class(formatter, Keyword)
    # selector = prefix + " ." + token class
    _, declarations = rule_for(formatter.get_style_defs(prefix), f"{prefix} .{cls}")
    # ProbeStyle Keyword is "bold #00ff00"
    assert declarations["color"] == "#00ff00"
    assert declarations["font-weight"] == "bold"


def test_comment_rule_uses_style_color():
    formatter = make()
    cls = css_class(formatter, Comment)
    _, declarations = rule_for(formatter.get_style_defs(".x"), f".x .{cls}")
    # ProbeStyle Comment is "#999999"
    assert declarations["color"] == "#999999"


@pytest.mark.parametrize("container", [list, tuple])
def test_sequence_arg_gives_one_rule_with_every_prefix(container):
    formatter = make()
    cls = css_class(formatter, Keyword)
    css = formatter.get_style_defs(container(["div.syntax pre", "pre.syntax"]))
    selectors, declarations = rule_for(css, f"div.syntax pre .{cls}")
    # two prefixes x one class = these two selectors, in the order given
    assert selectors == [f"div.syntax pre .{cls}", f"pre.syntax .{cls}"]
    assert declarations["color"] == "#00ff00"


def test_cssclass_is_default_selector():
    formatter = make(cssclass="syntax")
    cls = css_class(formatter, Keyword)
    # default prefix = "." + cssclass
    _, declarations = rule_for(formatter.get_style_defs(), f".syntax .{cls}")
    assert declarations["color"] == "#00ff00"


def test_explicit_arg_replaces_cssclass_default():
    formatter = make(cssclass="syntax")
    cls = css_class(formatter, Keyword)
    css = formatter.get_style_defs(".other")
    rule_for(css, f".other .{cls}")
    all_selectors = [s for selectors, _ in rules(css) for s in selectors]
    assert f".syntax .{cls}" not in all_selectors


def test_classprefix_is_applied_to_token_classes():
    plain_cls = css_class(make(), Keyword)
    formatter = make(classprefix="pyg-")
    cls = css_class(formatter, Keyword)
    # prefixed class = "pyg-" + plain class
    assert cls == "pyg-" + plain_cls
    css = formatter.get_style_defs(".x")
    _, declarations = rule_for(css, f".x .{cls}")
    assert declarations["color"] == "#00ff00"
    all_selectors = [s for selectors, _ in rules(css) for s in selectors]
    assert f".x .{plain_cls}" not in all_selectors


def test_definitions_follow_the_current_style():
    formatter = make(style=OtherStyle)
    cls = css_class(formatter, Keyword)
    _, declarations = rule_for(formatter.get_style_defs(".x"), f".x .{cls}")
    # OtherStyle Keyword is "#ff0000" and not bold
    assert declarations["color"] == "#ff0000"
    assert declarations.get("font-weight") != "bold"


def test_background_color_is_given_for_wrapping_element():
    css = make().get_style_defs(".wrap")
    backgrounds = [
        value
        for selectors, declarations in rules(css)
        if ".wrap" in selectors
        for name, value in declarations.items()
        if name in ("background", "background-color")
    ]
    # ProbeStyle.background_color is "#abcdef"
    assert any("#abcdef" in value for value in backgrounds)


def test_nobackground_omits_background_color():
    css = make(nobackground=True).get_style_defs(".wrap")
    # the only source of "#abcdef" is the style's background color
    assert "#abcdef" not in css.lower()


# LOOKS WRONG: `nobackground` "automatically defaults to False" when there is no wrapping element, I would expect True (background omitted), since False is already its default.
# LOOKS WRONG: `nobackground` refers to a `get_syntax_defs` method, I would expect `get_style_defs`, which is the method listed for this class.
# LOOKS WRONG: the class text gives the signature as `get_style_defs(arg='')`, I would expect `arg=None` as in the outline, since None and '' can differ when `cssclass` supplies the default.
# LOOKS WRONG: the CSS examples use token classes `.kw` and `.cm` while the HTML example uses `Ke` and `NaFu`, I would expect one naming scheme in both because the CSS must match the spans.
# NOT SETTLED: with no `arg` and no explicit `cssclass`, should token selectors be unprefixed or prefixed with the default `.highlight`?
