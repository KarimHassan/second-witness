import numpy as np
import pytest

from cellsim.dock.export import export_poses_sdf
from cellsim.dock.vina import DockingResult


def _result(poses=None, ok=True, reason=""):
    return DockingResult(
        receptor_source="receptor.pdb",
        ligand_smiles="CCO",
        ok=ok,
        reason=reason,
        poses=[] if poses is None else poses,
    )


def _record_count(path):
    # Each SDF record ends with a "$$$$" line. A missing file holds no records.
    if not path.exists():
        return 0
    return sum(line.strip() == "$$$$" for line in path.read_text().splitlines())


def test_no_poses_returns_zero(tmp_path):
    out = tmp_path / "empty.sdf"
    written = export_poses_sdf(_result(), out)
    assert written == 0  # 0 input poses -> 0 written
    assert _record_count(out) == 0  # 0 written -> 0 records


def test_failed_docking_without_poses_returns_zero(tmp_path):
    out = tmp_path / "failed.sdf"
    written = export_poses_sdf(_result(ok=False, reason="docking failed"), out)
    assert written == 0  # 0 input poses -> 0 written
    assert _record_count(out) == 0  # 0 written -> 0 records


def test_string_path_is_accepted(tmp_path):
    out = tmp_path / "string_path.sdf"
    written = export_poses_sdf(_result(), str(out))
    assert written == 0  # 0 input poses -> 0 written
    assert _record_count(out) == 0  # 0 written -> 0 records


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_properties": False},
        {"top_k": 3},
        {"extra_props": {"triage_verdict": "review", "strain_band": "low"}},
    ],
)
def test_options_do_not_create_poses(tmp_path, kwargs):
    out = tmp_path / "options.sdf"
    written = export_poses_sdf(_result(), out, **kwargs)
    assert written == 0  # options cannot add to 0 input poses
    assert _record_count(out) == 0  # 0 written -> 0 records


@pytest.mark.parametrize("bad_pose", [None, object()])
def test_bad_pose_is_skipped_without_raising(tmp_path, bad_pose):
    out = tmp_path / "bad.sdf"
    written = export_poses_sdf(_result(poses=[bad_pose]), out)
    assert written == 0  # 1 input pose - 1 bad pose skipped = 0
    assert _record_count(out) == 0  # 0 written -> 0 records


def test_several_bad_poses_are_all_skipped(tmp_path):
    out = tmp_path / "all_bad.sdf"
    written = export_poses_sdf(_result(poses=[None, None, None]), out)
    assert np.issubdtype(type(written), np.integer)  # documented return type is int
    assert written == 0  # 3 input poses - 3 bad poses skipped = 0
    assert _record_count(out) == 0  # 0 written -> 0 records


# LOOKS WRONG: every pose carries "Kd_nM" next to a docking affinity, I would expect it to be labelled as a score-derived estimate, because a docking score is not a measured dissociation constant.

# NOT SETTLED: the class and fields of the items in `result.poses` are not given, so valid-pose writing, properties, ranking and `top_k` truncation are untested; how is a valid pose constructed?
# NOT SETTLED: `Kd_nM` has no stated formula or temperature; which relation and temperature convert affinity to Kd?
