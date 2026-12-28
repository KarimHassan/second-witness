import io
import re
from html.parser import HTMLParser

import pytest

from pygments.formatters.html import HtmlFormatter
from pygments.token import STANDARD_TYPES, Keyword, Name, Text


class Node:
    def __init__(self, tag, attrs):
        self.tag = tag
        self.attrs = dict(attrs)
        self.children = []

    @property
    def classes(self):
        return (self.attrs.get("class") or "").split()

    @property
    def text(self):
        return "".join(c if isinstance(c, str) else c.text for c in self.children)

    def walk(self):
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()

    def find(self, tag=None, cls=None):
        return [n for n in self.walk()
                if (tag is None or n.tag == tag)
                and (cls is None or cls in n.classes)]


class TreeBuilder(HTMLParser):
    VOID = {"br", "meta", "link", "hr", "img", "input"}

    def __init__(self):
        super().__init__()
        self.root = Node("root", [])
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def parse(html):
    builder = TreeBuilder()
    builder.feed(html)
    builder.close()
    return builder.root


def tokens(words):
    result = []
    for word in words:
        result.append((Name, word))
        result.append((Text, "\n"))
    return result


def render(source, **options):
    out = io.StringIO()
    HtmlFormatter(**options).format_unencoded(iter(source), out)
    return out.getvalue()


SIX = ["a", "b", "c", "d", "e", "f"]


def shown_numbers(root, mode):
    if mode == "inline":
        texts = [n.text for n in root.find(cls="linenos")]
    else:
        texts = [n.find("pre")[0].text for n in root.find("td", "linenos")]
    return [int(x) for x in " ".join(texts).split()]


def test_default_wraps_in_highlight_div_and_pre():
    root = parse(render(tokens(["a", "b"])))
    divs = root.find("div", "highlight")
    assert len(divs) == 1
    pres = divs[0].find("pre")
    assert len(pres) == 1
    # two input lines "a" and "b", each ended by a newline
    assert pres[0].text.lstrip("\n") == "a\nb\n"
    assert not root.find("table")


def test_nowrap_has_no_div_or_pre():
    root = parse(render(tokens(["a", "b"]), nowrap=True))
    assert not root.find("div")
    assert not root.find("pre")
    assert root.text == "a\nb\n"


def test_token_gets_its_class():
    root = parse(render([(Keyword, "def"), (Text, "\n")]))
    spans = root.find("span", STANDARD_TYPES[Keyword])
    assert [s.text for s in spans] == ["def"]


def test_token_text_is_escaped():
    html = render([(Name, "<x>&amp;"), (Text, "\n")])
    root = parse(html)
    assert not root.find("x")
    assert root.find("pre")[0].text.strip() == "<x>&amp;"


def test_classprefix_applies_to_token_class():
    root = parse(render([(Keyword, "def"), (Text, "\n")], classprefix="p-"))
    spans = root.find("span", "p-" + STANDARD_TYPES[Keyword])
    assert [s.text for s in spans] == ["def"]


def test_classprefix_applies_to_hll_and_inline_linenos():
    root = parse(render(tokens(["a", "b"]), classprefix="p-", hl_lines=[2],
                        linenos="inline", linenospecial=2))
    assert len(root.find(cls="p-hll")) == 1
    assert len(root.find(cls="p-linenos")) == 2  # one per line
    assert len(root.find(cls="p-special")) == 1  # 2 lines // 2


def test_cssclass_names_div_and_table():
    root = parse(render(tokens(["a"]), cssclass="zz", linenos="table"))
    assert root.find("div", "zz")
    assert root.find("table", "zztable")  # cssclass + "table"


def test_cssstyles_and_prestyles():
    root = parse(render(tokens(["a"]), cssstyles="color: red",
                        prestyles="margin: 7px"))
    assert "color: red" in root.find("div")[0].attrs["style"]
    assert "margin: 7px" in root.find("pre")[0].attrs["style"]


@pytest.mark.parametrize("linenos", ["table", True, 1, "yes"])
def test_true_values_other_than_inline_mean_table(linenos):
    root = parse(render(tokens(["a", "b", "c"]), linenos=linenos))
    assert len(root.find("table")) == 1
    assert len(root.find("tr")) == 1
    assert len(root.find("td", "linenos")) == 1
    code = root.find("td", "code")
    assert len(code) == 1
    assert code[0].text.split() == ["a", "b", "c"]
    # three lines starting at 1
    assert shown_numbers(root, "table") == [1, 2, 3]


def test_inline_linenos_are_inside_the_code_pre():
    root = parse(render(tokens(["a", "b", "c"]), linenos="inline"))
    assert not root.find("table")
    assert len(root.find("pre")) == 1
    assert len(root.find("pre")[0].find(cls="linenos")) == 3
    assert shown_numbers(root, "inline") == [1, 2, 3]


def test_no_linenos_by_default():
    root = parse(render(tokens(["a", "b"])))
    assert not root.find(cls="linenos")


@pytest.mark.parametrize("mode", ["inline", "table"])
def test_linenostart(mode):
    root = parse(render(tokens(["a", "b", "c"]), linenos=mode, linenostart=41))
    # 41, 41+1, 41+2
    assert shown_numbers(root, mode) == [41, 42, 43]


@pytest.mark.parametrize("mode", ["inline", "table"])
def test_linenostep_prints_every_nth_number(mode):
    root = parse(render(tokens(SIX), linenos=mode, linenostep=2))
    numbers = shown_numbers(root, mode)
    assert len(numbers) == 3  # 6 lines // 2
    assert [b - a for a, b in zip(numbers, numbers[1:])] == [2, 2]


@pytest.mark.parametrize("mode", ["inline", "table"])
def test_linenospecial_marks_every_nth_number(mode):
    root = parse(render(tokens(SIX), linenos=mode, linenospecial=3))
    special = [int(n.text) for n in root.find(cls="special")]
    assert len(special) == 2  # 6 lines // 3
    assert special[1] - special[0] == 3


def test_linenospecial_default_marks_nothing():
    root = parse(render(tokens(SIX), linenos="inline"))
    assert not root.find(cls="special")


@pytest.mark.parametrize("start", [1, 10])
def test_hl_lines_are_relative_to_input(start):
    root = parse(render(tokens(["a", "b", "c"]), hl_lines=[1, 3],
                        linenos="inline", linenostart=start))
    marked = root.find(cls="hll")
    assert len(marked) == 2
    # input lines 1 and 3 are "a" and "c", whatever the displayed number
    assert [m.text.split()[-1] for m in marked] == ["a", "c"]


def test_lineanchors_have_id_and_name_per_line():
    root = parse(render(tokens(["a", "b"]), lineanchors="foo"))
    anchors = [n for n in root.find("a") if "id" in n.attrs]
    # prefix "foo" plus line numbers 1 and 2
    assert [n.attrs["id"] for n in anchors] == ["foo-1", "foo-2"]
    assert [n.attrs["name"] for n in anchors] == ["foo-1", "foo-2"]


def test_linespans_wrap_each_line():
    root = parse(render(tokens(["a", "b"]), linespans="foo"))
    spans = {n.attrs["id"]: n.text.strip()
             for n in root.find("span") if "id" in n.attrs}
    assert spans == {"foo-1": "a", "foo-2": "b"}


@pytest.mark.parametrize("mode", ["inline", "table"])
def test_anchorlinenos_links_numbers_to_lines(mode):
    root = parse(render(tokens(["a", "b"]), linenos=mode,
                        lineanchors="foo", anchorlinenos=True))
    links = {n.attrs.get("href"): n.text.strip()
             for n in root.find("a") if n.text.strip() in ("1", "2")}
    assert links == {"#foo-1": "1", "#foo-2": "2"}


def test_filename_in_table_header_spanning_both_columns():
    root = parse(render(tokens(["a"]), linenos="table", filename="prog.py"))
    headers = root.find("th")
    assert len(headers) == 1
    assert headers[0].attrs["colspan"] == "2"  # line number cell + code cell
    assert headers[0].text.strip() == "prog.py"
    assert root.find("tr")[0].find("th")


def test_filename_shown_without_linenos():
    root = parse(render(tokens(["a"]), filename="prog.py"))
    assert "prog.py" in root.text


def test_wrapcode_puts_code_element_inside_pre():
    root = parse(render(tokens(["a", "b"]), wrapcode=True))
    codes = root.find("pre")[0].find("code")
    assert len(codes) == 1
    assert codes[0].text.split() == ["a", "b"]


def test_debug_token_types_adds_titles():
    root = parse(render([(Keyword, "def"), (Text, "\n")],
                        debug_token_types=True))
    span = [s for s in root.find("span") if s.text == "def"][0]
    assert "Keyword" in span.attrs["title"]


def test_noclasses_uses_inline_styles():
    root = parse(render([(Keyword, "def"), (Text, "\n")], noclasses=True))
    span = [s for s in root.find("span") if s.text == "def"][0]
    assert "class" not in span.attrs
    assert span.attrs["style"]


def test_nobackground_omits_wrapper_background():
    root = parse(render(tokens(["a"]), noclasses=True, nobackground=True))
    assert "background" not in root.find("div")[0].attrs.get("style", "")


def test_full_outputs_complete_document():
    html = render(tokens(["a"]), full=True, title="My Title")
    root = parse(html)
    assert re.search(r"<!DOCTYPE\s+html[^>]*HTML 4", html, re.I)
    assert root.find("html") and root.find("head") and root.find("body")
    assert root.find("style")[0].text.strip()
    assert root.find("title")[0].text.strip() == "My Title"
    assert root.find("div", "highlight")


def test_not_full_by_default():
    root = parse(render(tokens(["a"])))
    assert not root.find("html")
    assert not root.find("style")


def test_full_title_is_escaped():
    root = parse(render(tokens(["a"]), full=True, title="</title><x>"))
    assert not root.find("x")
    assert root.find("title")[0].text.strip() == "</title><x>"


def test_full_title_raw_when_requested():
    html = render(tokens(["a"]), full=True, title="<em>T</em>",
                  raw_options=True)
    assert "<em>T</em>" in html


@pytest.mark.parametrize("option", [
    "cssclass", "cssstyles", "prestyles", "filename",
    "lineanchors", "linespans", "classprefix",
])
@pytest.mark.parametrize("linenos", [False, "table", "inline"])
def test_string_options_cannot_inject_markup(option, linenos):
    options = {option: '"><x></x>', "linenos": linenos}
    root = parse(render([(Keyword, "def"), (Text, "\n")], **options))
    assert not root.find("x")


def test_lineseparator_raw_html():
    html = render(tokens(["a", "b"]), lineseparator="<br>", raw_options=True)
    assert len(parse(html).find("br")) == 2  # one per input line


def test_lineseparator_escaped_by_default():
    root = parse(render(tokens(["a", "b"]), lineseparator="<br>"))
    assert not root.find("br")
    assert root.text.count("<br>") == 2  # one per input line


# LOOKS WRONG: the table example uses token classes "Ke" and "NaFu", I would expect short names such as "k" and "nf", as the CSS examples use another scheme again (".kw", ".cm")
# LOOKS WRONG: the subclassing example defines wrap(self, source, *, include_div), but the outline gives wrap(self, source), so a subclass copied from the example would not match that signature
# LOOKS WRONG: nobackground is described with "get_syntax_defs", I would expect get_style_defs, the method the class actually lists

# NOT SETTLED: with linenostart other than 1, are linenostep and linenospecial multiples counted by the displayed number or by the position in the input?
# NOT SETTLED: with linenostart other than 1, does "linenumber" in lineanchors and linespans ids mean the displayed number or the input line number?
