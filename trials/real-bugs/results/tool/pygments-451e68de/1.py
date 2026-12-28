import html
import io
import re
from html.parser import HTMLParser

import pytest

from pygments.formatters.html import HtmlFormatter
from pygments.token import STANDARD_TYPES, Comment, Keyword, Text


class _Node:
    def __init__(self, tag, attrs, path):
        self.tag = tag
        self.attrs = dict(attrs)
        self.classes = (self.attrs.get("class") or "").split()
        self.path = path
        self.text = ""


class _Tree(HTMLParser):
    VOID = {"br", "meta", "link", "hr", "img", "input"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nodes = []
        self.stack = []
        self.text = ""

    def handle_starttag(self, tag, attrs):
        node = _Node(tag, attrs, [n.tag for n in self.stack])
        self.nodes.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.text += data
        for node in self.stack:
            node.text += data


def parse(markup):
    tree = _Tree()
    tree.feed(markup)
    tree.close()
    return tree


def render(tokens, **options):
    out = io.StringIO()
    HtmlFormatter(**options).format_unencoded(iter(tokens), out)
    return out.getvalue()


def lines(*words):
    tokens = []
    for word in words:
        tokens += [(Text, word), (Text, "\n")]
    return tokens


def by_tag(tree, tag):
    return [n for n in tree.nodes if n.tag == tag]


def by_class(tree, name):
    return [n for n in tree.nodes if name in n.classes]


def test_nowrap_plain_text_is_output_unchanged():
    # two input lines "a" and "b", no wrapper elements
    assert render(lines("a", "b"), nowrap=True) == "a\nb\n"


def test_nowrap_token_is_a_span_with_its_class():
    cls = STANDARD_TYPES[Keyword]
    out = render([(Keyword, "def"), (Text, "\n")], nowrap=True)
    assert out == f'<span class="{cls}">def</span>\n'


def test_nowrap_disables_wrappers_and_line_numbers():
    out = render(lines("a"), nowrap=True, linenos="table")
    assert out == "a\n"


def test_default_wraps_in_div_with_pre():
    tree = parse(render(lines("a", "b")))
    div = by_tag(tree, "div")[0]
    pre = by_tag(tree, "pre")[0]
    assert div.classes == ["highlight"]
    assert "div" in pre.path
    assert pre.text == "a\nb\n"
    assert not by_tag(tree, "table")


def test_markup_in_source_is_escaped():
    source = '<script> & "q"'
    out = render([(Text, source), (Text, "\n")])
    assert "<script>" not in out
    assert parse(out).text.strip() == source


def test_cssclass_cssstyles_prestyles():
    tree = parse(render(lines("a"), cssclass="code",
                        cssstyles="color: red", prestyles="margin: 0"))
    div = by_tag(tree, "div")[0]
    assert div.classes == ["code"]
    assert "color: red" in div.attrs["style"]
    assert "margin: 0" in by_tag(tree, "pre")[0].attrs["style"]


def test_wrapcode_puts_code_inside_pre():
    tree = parse(render(lines("a"), wrapcode=True))
    code = by_tag(tree, "code")[0]
    assert "pre" in code.path
    assert code.text == "a\n"


def test_classprefix_applies_to_token_classes():
    cls = "p-" + STANDARD_TYPES[Keyword]
    out = render([(Keyword, "def"), (Text, "\n")], classprefix="p-")
    assert [n.text for n in by_class(parse(out), cls)] == ["def"]


def test_classprefix_applies_to_highlight_and_inline_numbers():
    tree = parse(render(lines("a", "b"), classprefix="p-", linenos="inline",
                        linenospecial=2, hl_lines=[1]))
    assert len(by_class(tree, "p-hll")) == 1
    assert by_class(tree, "p-linenos")
    # special every 2nd of lines 1, 2 -> line number 2
    assert [n.text.strip() for n in by_class(tree, "p-special")] == ["2"]
    for name in ("hll", "linenos", "special"):
        assert not by_class(tree, name)


@pytest.mark.parametrize("start", [1, 10])
def test_hl_lines_are_relative_to_input(start):
    tree = parse(render(lines("a", "b", "c"), hl_lines=[2],
                        linenostart=start))
    # input line 2 is "b", whatever linenostart is
    assert [n.text.strip() for n in by_class(tree, "hll")] == ["b"]


@pytest.mark.parametrize("value", [True, 1, "table"])
def test_true_linenos_values_mean_table(value):
    tree = parse(render(lines("a", "b", "c"), linenos=value))
    assert by_tag(tree, "table")[0].classes == ["highlighttable"]
    cells = by_tag(tree, "td")
    assert len(cells) == 2
    assert "linenos" in cells[0].classes
    assert "code" in cells[1].classes
    # 3 lines starting at 1 -> 1, 2, 3
    assert re.findall(r"\d+", cells[0].text) == ["1", "2", "3"]
    assert cells[1].text.strip() == "a\nb\nc"


def test_table_class_follows_cssclass():
    tree = parse(render(lines("a"), linenos="table", cssclass="src"))
    # "src" + "table" = "srctable"
    assert by_tag(tree, "table")[0].classes == ["srctable"]


def test_inline_linenos_with_linenostart():
    tree = parse(render(lines("a", "b", "c"), linenos="inline",
                        linenostart=7))
    assert not by_tag(tree, "table")
    # 7, 7+1=8, 7+2=9
    assert re.findall(r"\d+", by_tag(tree, "pre")[0].text) == ["7", "8", "9"]


def test_linenostep_prints_every_nth_number():
    tree = parse(render(lines("a", "b", "c", "d"), linenos="inline",
                        linenostep=2))
    # 4 lines / step 2 = 2 printed numbers
    assert len(re.findall(r"\d+", by_tag(tree, "pre")[0].text)) == 2


@pytest.mark.parametrize("mode", ["inline", "table"])
def test_linenospecial_marks_every_nth_number(mode):
    tree = parse(render(lines("a", "b", "c", "d"), linenos=mode,
                        linenospecial=2))
    # numbers 1..4, every 2nd -> 2 and 4
    assert [n.text.strip() for n in by_class(tree, "special")] == ["2", "4"]


def test_lineanchors_give_each_line_an_anchor():
    tree = parse(render(lines("a", "b"), lineanchors="foo"))
    anchors = by_tag(tree, "a")
    # lines 1 and 2
    assert [n.attrs.get("id") for n in anchors] == ["foo-1", "foo-2"]
    assert [n.attrs.get("name") for n in anchors] == ["foo-1", "foo-2"]


def test_linespans_wrap_each_line():
    tree = parse(render(lines("a", "b"), linespans="foo"))
    spans = [n for n in by_tag(tree, "span")
             if (n.attrs.get("id") or "").startswith("foo-")]
    assert [n.attrs["id"] for n in spans] == ["foo-1", "foo-2"]
    assert [n.text.strip() for n in spans] == ["a", "b"]


def test_linespans_split_multiline_token():
    tree = parse(render([(Comment, "x\ny"), (Text, "\n")], linespans="s"))
    spans = [n for n in by_tag(tree, "span")
             if (n.attrs.get("id") or "").startswith("s-")]
    assert [n.text.strip() for n in spans] == ["x", "y"]


def test_anchorlinenos_links_numbers_to_line_anchors():
    tree = parse(render(lines("a", "b"), linenos="inline",
                        anchorlinenos=True, lineanchors="foo"))
    links = {n.text.strip(): n.attrs.get("href") for n in by_tag(tree, "a")
             if n.text.strip() in ("1", "2")}
    assert links == {"1": "#foo-1", "2": "#foo-2"}


def test_filename_in_table_is_a_spanning_header():
    out = render(lines("a"), linenos="table", filename="demo.py")
    header = by_tag(parse(out), "th")[0]
    assert header.attrs["colspan"] == "2"
    assert header.text.strip() == "demo.py"
    assert out.index("<th") < out.index("<td")


def test_filename_without_table_is_rendered():
    assert "demo.py" in parse(render(lines("a"), filename="demo.py")).text


def test_full_outputs_complete_document():
    out = render(lines("a"), full=True, title="My Title")
    tree = parse(out)
    assert by_tag(tree, "html")
    assert by_tag(tree, "style")
    assert by_tag(tree, "title")[0].text.strip() == "My Title"
    assert "</html>" in out


def test_title_is_escaped_by_default():
    out = render(lines("a"), full=True, title="<em>t</em>")
    assert "<em>" not in out
    assert html.escape("<em>") in out


def test_title_is_verbatim_with_raw_options():
    out = render(lines("a"), full=True, title="<em>t</em>", raw_options=True)
    assert "<em>t</em>" in out


@pytest.mark.parametrize("option", [
    "cssclass", "cssstyles", "prestyles", "filename", "lineanchors",
    "linespans", "classprefix", "lineseparator",
])
def test_string_options_cannot_inject_markup(option):
    out = render([(Keyword, "def"), (Text, "\n")],
                 **{option: '"><injected>'})
    assert "<injected>" not in out


def test_lineseparator_html_with_raw_options():
    out = render(lines("a", "b"), nowrap=True, lineseparator="<br>",
                 raw_options=True)
    # each of the 2 lines ends in "<br>"
    assert out == "a<br>b<br>"


def test_noclasses_uses_inline_styles():
    tree = parse(render([(Keyword, "def"), (Text, "\n")], noclasses=True))
    span = [n for n in by_tag(tree, "span") if n.text == "def"][0]
    assert "style" in span.attrs
    assert "class" not in span.attrs


def test_debug_token_types_adds_title():
    tree = parse(render([(Keyword, "def"), (Text, "\n")],
                        debug_token_types=True))
    span = [n for n in by_tag(tree, "span") if n.text == "def"][0]
    assert "Keyword" in span.attrs["title"]


def test_subclass_wrap_is_used_by_format():
    class CodeFormatter(HtmlFormatter):
        def wrap(self, source, *args, **kwargs):
            yield 0, "<code>"
            for i, t in source:
                if i == 1:
                    t += "<br>"
                yield i, t
            yield 0, "</code>"

    out = io.StringIO()
    CodeFormatter().format_unencoded(iter(lines("a", "b")), out)
    # "<code>" + "a\n<br>" + "b\n<br>" + "</code>"
    assert out.getvalue() == "<code>a\n<br>b\n<br></code>"


# LOOKS WRONG: the subclass example defines `wrap(self, source, *, include_div)`, but the class outline gives `wrap(self, source)`; one signature is stale, and an override copied from the wrong one could fail when called.
# LOOKS WRONG: the HTML example uses token classes `Ke` and `NaFu`, while the CSS examples use `.kw` and `.cm`; I would expect one short-name scheme matching the classes actually emitted, or the CSS would not style the HTML.
# LOOKS WRONG: the table example shows `title="click to toggle"` and an `onclick` handler on the line-number cell, but no option or text describes them; I would expect a plain `<td class="linenos">`.
# LOOKS WRONG: `nobackground` refers to a `get_syntax_defs` method; I would expect `get_style_defs`, since no method of the former name is listed.
# NOT SETTLED: with `linenostart` other than 1, do `linenostep` and `linenospecial` pick numbers divisible by n, or every nth line counted from the first line?
# NOT SETTLED: do the `lineanchors` and `linespans` numbers follow `linenostart`, or always the input line as `hl_lines` does?
