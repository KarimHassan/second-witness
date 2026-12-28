import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_notebook

from nbconvert.exporters.script import ScriptExporter


def make_notebook(*sources):
    nb = new_notebook(cells=[new_code_cell(source=s) for s in sources])
    nb.metadata["language_info"] = {
        "name": "python",
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "nbconvert_exporter": "python",
    }
    nbformat.validate(nb)
    return nb


def convert(nb):
    output, resources = ScriptExporter().from_notebook_node(nb)
    return output, resources


def test_returns_script_text_and_resources_dict():
    result = ScriptExporter().from_notebook_node(make_notebook("x = 1"))
    # Exporter contract: (converted output, resources dict) = 2 items
    assert len(result) == 2
    output, resources = result
    # a script is text
    assert isinstance(output, str)
    assert isinstance(resources, dict)


def test_code_cell_source_is_in_script():
    output, _ = convert(make_notebook("answer = 6 * 7"))
    # the only code cell is "answer = 6 * 7", so the script contains that line
    assert "answer = 6 * 7" in output.splitlines()


def test_code_cells_keep_notebook_order():
    output, _ = convert(make_notebook("first = 1", "second = 2", "third = 3"))
    lines = output.splitlines()
    # cell order is 1, 2, 3, so line positions must increase in that order
    positions = [
        lines.index("first = 1"),
        lines.index("second = 2"),
        lines.index("third = 3"),
    ]
    assert positions == sorted(positions)


def test_multiline_cell_keeps_indentation():
    source = "def double(v):\n    return 2 * v"
    output, _ = convert(make_notebook(source))
    # both source lines, including the 4-space indent, appear consecutively
    assert source in output


def test_script_is_executable_python():
    output, _ = convert(make_notebook("a = 2", "b = a + 3"))
    namespace = {}
    exec(compile(output, "<script>", "exec"), namespace)
    # a = 2; b = 2 + 3 = 5
    assert namespace["a"] == 2
    assert namespace["b"] == 5


# NOT SETTLED: treatment of markdown and raw cells: should they appear in the script as comments or verbatim text, or be omitted?
# NOT SETTLED: language selection: which notebook metadata decides the script's language and file extension, and what is the default when it is absent?
