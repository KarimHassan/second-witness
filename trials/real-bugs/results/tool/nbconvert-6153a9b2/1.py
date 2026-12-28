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
    }
    nbformat.validate(nb)
    return nb


def convert(nb):
    body, _ = ScriptExporter().from_notebook_node(nb)
    return body


def test_returns_text_and_resources_dict():
    result = ScriptExporter().from_notebook_node(make_notebook("x = 1"))
    body, resources = result  # converted output + accompanying resources = 2 items
    assert isinstance(body, str)  # a script is text
    assert isinstance(resources, dict)  # Exporter documents a resources dict


def test_code_cell_source_is_in_script():
    body = convert(make_notebook("answer = 6 * 7"))
    assert "answer = 6 * 7" in body  # the only code cell's source, as written


def test_multiline_cell_is_preserved():
    source = "def double(v):\n    return 2 * v"
    body = convert(make_notebook(source))
    assert source in body  # both lines, with their indentation


def test_cells_appear_once_each_in_notebook_order():
    sources = ["first_value = 1", "second_value = 2", "third_value = 3"]
    body = convert(make_notebook(*sources))
    assert [body.count(s) for s in sources] == [1, 1, 1]  # 3 cells, 1 copy each
    positions = [body.index(s) for s in sources]
    assert positions == sorted(positions)  # cell 1 < cell 2 < cell 3


def test_script_runs_and_computes_same_values():
    body = convert(make_notebook("a = 2", "b = a + 3", "c = a * b"))
    namespace = {}
    exec(compile(body, "<script>", "exec"), namespace)
    assert namespace["a"] == 2  # assigned directly
    assert namespace["b"] == 5  # 2 + 3
    assert namespace["c"] == 10  # 2 * 5


# NOT SETTLED: treatment of markdown and raw cells in the script; should they be omitted, turned into comments, or copied as they are?
# NOT SETTLED: output language when the notebook metadata has no language information; which script format and file extension should be used then?
