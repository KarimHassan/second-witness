"""Draw the functions for the trial: python trials/scan-40/draw.py > drawn.txt"""

import ast
import importlib
import pathlib
import random

# seen before, in the pilot, the study or the case that led to this trial. Two pilot
# functions, Thom and c_ideal_gas, were left off this list by mistake; neither was drawn.
SEEN = {"Q_weir_V_Shen", "V_Manning", "Ergun", "Haaland", "Papaevangelo_2010", "API520_B",
        "Nu_vertical_cylinder_Popiel_Churchill"}

for package in ("fluids", "ht"):
    root = pathlib.Path(importlib.import_module(package).__file__).parent
    found = []
    for path in sorted(root.glob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if (isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
                    and ".. math" in (ast.get_docstring(node) or "") and node.name not in SEEN):
                found.append((path.stem, node.name))
    for module, name in sorted(random.Random(20261224).sample(found, 20)):
        print(package, module, name, len(found))
