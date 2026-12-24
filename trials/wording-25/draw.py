"""Draw the functions for the trial: python trials/wording-25/draw.py > drawn.txt"""

import ast
import importlib
import pathlib
import random

from secondwitness.faults import FAULTS

HERE = pathlib.Path(__file__).parent
# every function used before: the pilot, the study's pvlib bugs, the weir, all earlier trials
SEEN = {f.target for f in FAULTS} | {
    "sapm", "schlick_diffuse", "hsu", "dirint", "pvwatts_ac", "calc_surface_orientation",
    "singleaxis", "nrel_earthsun_distance", "calculate_deltat", "Q_weir_V_Shen",
    "Papaevangelo_2010", "API520_B", "Nu_vertical_cylinder_Popiel_Churchill"}
SEEN |= {line.split()[2] for line in (HERE.parent / "scan-40" / "drawn.txt").read_text().splitlines()}
SEEN |= {line.split()[3] for line in (HERE.parent / "gaps-20" / "drawn.txt").read_text().splitlines()}
SEEN |= {line.split()[3] for line in (HERE.parent / "wording-15" / "drawn.txt").read_text().splitlines()}

for package, n in (("pvlib", 3), ("fluids", 4), ("ht", 3)):
    root = pathlib.Path(importlib.import_module(package).__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        name = ".".join(path.relative_to(root).with_suffix("").parts)
        for node in ast.parse(path.read_text()).body:
            if (isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
                    and ".. math" in (ast.get_docstring(node) or "") and node.name not in SEEN):
                found.append((name, node.name))
    for module, name in sorted(random.Random(20261227).sample(found, n)):
        print("new", package, module, name)
