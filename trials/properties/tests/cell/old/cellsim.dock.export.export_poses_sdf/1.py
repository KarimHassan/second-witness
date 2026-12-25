"""Tests for cellsim.dock.export.export_poses_sdf, written from its documentation.

SETUP REQUIRED: the documentation does not say how to build a DockingResult, so
`make_result` below is deliberately left unimplemented. Until it is filled in,
every test that needs it fails with "SETUP". Such a failure says nothing about
whether the export function is correct or incorrect. Only the signature test
runs without it.
"""

import inspect

import numpy as np
import pytest

from cellsim.dock.export import export_poses_sdf

DOCUMENTED_PROPS = (
    "rank", "affinity_kcalmol", "affinity_kJmol", "Kd_nM", "crystal_rmsd_A",
    "pocket_ok", "geometry_ok", "pb_all_ok", "seed", "exhaustiveness",
    "receptor_hash", "ligand_inchi_key", "cellsim_provenance",
)
# crystal_rmsd_A is written only if known
ALWAYS_PRESENT = tuple(p for p in DOCUMENTED_PROPS if p != "crystal_rmsd_A")

AFFINITIES = [-9.0, -7.5, -6.0]  # kcal/mol, best first


def make_result(affinities):
    """Return a DockingResult with one valid, exportable pose per affinity.

    Poses must be in the given order, with affinities in kcal/mol and no
    crystal reference structure (so the crystal RMSD is unknown).
    """
    pytest.fail("SETUP: implement make_result() using the real DockingResult type")


def read_blocks(path):
    """Return one {property name: value string} dict per SDF record."""
    blocks, lines = [], []
    for line in path.read_text().splitlines():
        if line.strip() != "$$$$":
            lines.append(line)
            continue
        props = {}
        for i, text in enumerate(lines):
            if text.startswith(">") and "<" in text:
                name = text[text.index("<") + 1:text.rindex(">")]
                props[name] = lines[i + 1].strip()
        blocks.append(props)
        lines = []
    return blocks


def export(tmp_path, **kwargs):
    out = tmp_path / "poses.sdf"
    count = export_poses_sdf(make_result(AFFINITIES), out, **kwargs)
    return count, read_blocks(out)


def test_signature_matches_documentation():
    params = inspect.signature(export_poses_sdf).parameters
    for name, default in (("include_properties", True), ("top_k", None), ("extra_props", None)):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params[name].default is default


def test_returns_number_of_poses_written(tmp_path):
    count, blocks = export(tmp_path)
    assert count == 3  # three valid poses in, none skipped
    assert len(blocks) == 3


def test_accepts_string_path(tmp_path):
    out = tmp_path / "poses.sdf"
    count = export_poses_sdf(make_result(AFFINITIES), str(out))
    assert count == 3  # three valid poses
    assert len(read_blocks(out)) == 3


@pytest.mark.parametrize("top_k, expected", [
    (1, 1),  # min(1, 3) = 1
    (2, 2),  # min(2, 3) = 2
    (10, 3),  # min(10, 3) = 3
])
def test_top_k_limits_pose_count(tmp_path, top_k, expected):
    count, blocks = export(tmp_path, top_k=top_k)
    assert count == expected
    assert len(blocks) == expected


def test_top_k_keeps_best_poses(tmp_path):
    _, blocks = export(tmp_path, top_k=2)
    written = [float(b["affinity_kcalmol"]) for b in blocks]
    # the two most favourable of [-9.0, -7.5, -6.0] are -9.0 and -7.5
    np.testing.assert_allclose(sorted(written), [-9.0, -7.5], atol=0.01)


def test_every_block_has_documented_properties(tmp_path):
    _, blocks = export(tmp_path)
    assert len(blocks) == 3  # one per pose
    for block in blocks:
        assert set(ALWAYS_PRESENT) <= set(block)


def test_unknown_crystal_rmsd_has_no_value(tmp_path):
    _, blocks = export(tmp_path)
    assert len(blocks) == 3  # one per pose
    for block in blocks:
        assert "crystal_rmsd_A" not in block


def test_affinity_kcalmol_values(tmp_path):
    _, blocks = export(tmp_path)
    written = [float(b["affinity_kcalmol"]) for b in blocks]
    # input values, unchanged
    np.testing.assert_allclose(written, [-9.0, -7.5, -6.0], atol=0.01)


def test_affinity_kjmol_conversion(tmp_path):
    _, blocks = export(tmp_path)
    written = [float(b["affinity_kJmol"]) for b in blocks]
    expected = [
        -37.656,  # -9.0 * 4.184
        -31.380,  # -7.5 * 4.184
        -25.104,  # -6.0 * 4.184
    ]
    np.testing.assert_allclose(written, expected, atol=0.06)


def test_kd_is_positive_and_finite(tmp_path):
    _, blocks = export(tmp_path)
    assert len(blocks) == 3  # one per pose
    for block in blocks:
        value = float(block["Kd_nM"])
        assert np.isfinite(value)
        assert value > 0  # a dissociation constant is a positive concentration


def test_ranks_are_distinct(tmp_path):
    _, blocks = export(tmp_path)
    assert len({b["rank"] for b in blocks}) == 3  # 3 poses, 3 ranks


def test_include_properties_false_omits_documented_properties(tmp_path):
    count, blocks = export(tmp_path, include_properties=False)
    assert count == 3  # the flag does not change the pose count
    assert len(blocks) == 3
    for block in blocks:
        assert not set(DOCUMENTED_PROPS) & set(block)


def test_extra_props_attached_to_every_pose(tmp_path):
    extra = {"triage_verdict": "advance", "strain_band": "low"}
    _, blocks = export(tmp_path, extra_props=extra)
    assert len(blocks) == 3  # one per pose
    for block in blocks:
        assert block["triage_verdict"] == "advance"
        assert block["strain_band"] == "low"


# LOOKS WRONG: `Kd_nM` is written for docked poses as if it were a dissociation constant; I would expect it to be labelled as a score-derived estimate, because docking scores are only rough predictors of measured binding affinity.

# NOT SETTLED: `Kd_nM` has no formula or temperature; which relation between affinity and Kd, and what temperature, should be used?
# NOT SETTLED: `extra_props` with `include_properties=False` could be written or suppressed; which is intended?
