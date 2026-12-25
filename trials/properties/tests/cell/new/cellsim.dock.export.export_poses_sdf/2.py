import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cellsim.dock.export import export_poses_sdf

# ASSUMPTION, NOT FROM THE DOCUMENTATION: the fields of DockingResult and of its
# poses are not given. _result() and _pose() are duck-typed stand-ins. If the
# real names differ, failures here say nothing about the function's correctness.
# Replace these two builders with the real classes before using this as evidence.

# InChIKey of ethanol, the ligand used throughout
ETHANOL_KEY = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"


def _mol():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    return mol


def _pose(rank, affinity, rmsd=None):
    return SimpleNamespace(
        rank=rank,
        mol=_mol(),
        affinity_kcalmol=affinity,
        crystal_rmsd_A=rmsd,
        pocket_ok=True,
        geometry_ok=True,
        pb_all_ok=True,
    )


def _result(poses=None):
    if poses is None:
        poses = [_pose(1, -9.0, 1.25), _pose(2, -7.5), _pose(3, -6.0)]
    return SimpleNamespace(
        poses=poses,
        seed=42,
        exhaustiveness=8,
        receptor_hash="abc123",
        ligand_inchi_key=ETHANOL_KEY,
    )


def _read(path):
    """Return one {property: value} dict per SDF record."""
    records, props, name = [], {}, None
    for line in Path(path).read_text().splitlines():
        if line.strip() == "$$$$":
            records.append(props)
            props, name = {}, None
        elif line.startswith(">") and "<" in line:
            name = line[line.index("<") + 1 : line.rindex(">")]
            props[name] = ""
        elif name is not None:
            if line.strip():
                props[name] = (props[name] + "\n" + line).strip()
            else:
                name = None
    return records


def _export(tmp_path, result=None, **kwargs):
    out = tmp_path / "poses.sdf"
    count = export_poses_sdf(_result() if result is None else result, out, **kwargs)
    return count, _read(out)


def test_returns_number_of_poses_written(tmp_path):
    count, records = _export(tmp_path)
    assert count == 3  # 3 valid input poses
    assert len(records) == 3  # one record per written pose


def test_accepts_string_path(tmp_path):
    out = tmp_path / "string.sdf"
    assert export_poses_sdf(_result(), str(out)) == 3  # 3 valid poses
    assert len(_read(out)) == 3


def test_written_file_is_readable_by_rdkit(tmp_path):
    out = tmp_path / "poses.sdf"
    export_poses_sdf(_result(), out)
    mols = list(Chem.SDMolSupplier(str(out), removeHs=False))
    assert len(mols) == 3  # 3 poses
    assert all(m is not None for m in mols)
    # ethanol C2H6O: 2 C + 1 O + 6 H = 9 atoms
    assert [m.GetNumAtoms() for m in mols] == [9, 9, 9]


@pytest.mark.parametrize(
    "top_k, expected",
    [
        (None, 3),  # no limit: all 3
        (1, 1),  # min(1, 3)
        (2, 2),  # min(2, 3)
        (10, 3),  # min(10, 3)
    ],
)
def test_top_k_limits_pose_count(tmp_path, top_k, expected):
    count, records = _export(tmp_path, top_k=top_k)
    assert count == expected
    assert len(records) == expected


def test_top_k_keeps_best_ranked_poses(tmp_path):
    _, records = _export(tmp_path, top_k=2)
    assert [int(r["rank"]) for r in records] == [1, 2]  # best two of ranks 1..3


def test_every_record_has_documented_properties(tmp_path):
    _, records = _export(tmp_path)
    required = {
        "rank", "affinity_kcalmol", "affinity_kJmol", "Kd_nM", "pocket_ok",
        "geometry_ok", "pb_all_ok", "seed", "exhaustiveness",
        "receptor_hash", "ligand_inchi_key", "cellsim_provenance",
    }
    assert len(records) == 3
    for record in records:
        assert required <= record.keys()
        assert record["cellsim_provenance"]


def test_affinity_values_in_both_units(tmp_path):
    _, records = _export(tmp_path)
    kcal = [float(r["affinity_kcalmol"]) for r in records]
    kj = [float(r["affinity_kJmol"]) for r in records]
    np.testing.assert_allclose(kcal, [-9.0, -7.5, -6.0], atol=0.01)
    # 1 kcal = 4.184 kJ: -9*4.184 = -37.656; -7.5*4.184 = -31.38;
    # -6*4.184 = -25.104
    np.testing.assert_allclose(kj, [-37.656, -31.38, -25.104], atol=0.05)


def test_kd_is_finite_positive_and_follows_affinity(tmp_path):
    _, records = _export(tmp_path)
    kd = [float(r["Kd_nM"]) for r in records]
    assert len(kd) == 3
    # A dissociation constant is a positive concentration.
    assert all(math.isfinite(v) and v > 0 for v in kd)
    # Affinities -9, -7.5, -6 run from strongest to weakest binding, and
    # weaker binding means a larger Kd at any temperature or standard state.
    assert kd[0] < kd[1] < kd[2]


def test_run_metadata_values(tmp_path):
    _, records = _export(tmp_path)
    assert len(records) == 3
    for record in records:
        assert int(record["seed"]) == 42  # input seed
        assert int(record["exhaustiveness"]) == 8  # input exhaustiveness
        assert record["receptor_hash"] == "abc123"  # input hash
        assert record["ligand_inchi_key"] == ETHANOL_KEY  # ethanol's key


def test_pose_flags_are_true_when_input_is_true(tmp_path):
    _, records = _export(tmp_path)
    assert len(records) == 3
    for record in records:
        for key in ("pocket_ok", "geometry_ok", "pb_all_ok"):
            assert record[key].lower() in {"true", "1"}  # input True


def test_crystal_rmsd_written_only_when_known(tmp_path):
    _, records = _export(tmp_path)
    assert len(records) == 3
    assert float(records[0]["crystal_rmsd_A"]) == pytest.approx(1.25, abs=0.01)
    assert "crystal_rmsd_A" not in records[1]  # input None: unknown
    assert "crystal_rmsd_A" not in records[2]  # input None: unknown


def test_include_properties_false_omits_documented_properties(tmp_path):
    count, records = _export(tmp_path, include_properties=False)
    assert count == 3  # the flag affects properties, not poses
    assert len(records) == 3
    for record in records:
        assert not {"affinity_kcalmol", "affinity_kJmol", "Kd_nM",
                    "seed", "cellsim_provenance"} & record.keys()


def test_extra_props_attached_to_every_pose(tmp_path):
    extra = {"triage_verdict": "advance", "strain_band": "low"}
    _, records = _export(tmp_path, extra_props=extra)
    assert len(records) == 3
    for record in records:
        assert record["triage_verdict"] == "advance"  # same on each pose
        assert record["strain_band"] == "low"  # same on each pose


def test_bad_pose_is_skipped_without_raising(tmp_path):
    bad = _pose(2, -7.5)
    bad.mol = None  # assumed representation of an unwritable pose
    result = _result([_pose(1, -9.0), bad, _pose(3, -6.0)])
    count, records = _export(tmp_path, result)
    assert count == 2  # 3 poses - 1 bad
    assert len(records) == 2
    np.testing.assert_allclose(
        [float(r["affinity_kcalmol"]) for r in records], [-9.0, -6.0], atol=0.01
    )


# LOOKS WRONG: `Kd_nM` is listed as a pose property with no caveat, I would expect it to be labelled an estimate, because a docking score is not a measured binding free energy.

# NOT SETTLED: the Kd formula is not given; which temperature and standard state convert `affinity_kcalmol` into `Kd_nM`?
# NOT SETTLED: the input structure is not given; which fields do `DockingResult` and its poses have? The stand-ins above assume them.
