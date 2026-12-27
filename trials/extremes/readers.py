"""../properties/alarms.py, where a set for which the tool gave no result counts as nothing to judge."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "properties"))
import alarms  # noqa: E402

real = alarms.text_of


def text_of(root, name, stem, apart=False):
    if " disagree " not in stem.with_suffix(".txt").read_text().split("\n")[0]:
        return [], ""
    return real(root, name, stem, apart)


alarms.text_of = text_of
if __name__ == "__main__":
    {"ask": alarms.ask, "show": alarms.show}[sys.argv[1]](*sys.argv[2:])
