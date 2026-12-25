# Coverage limit: the pose class held in DockingResult.poses was not provided, so no
# valid pose is built here. These tests cover only results with no poses or with
# unusable entries. They are NOT evidence that real poses, SDF properties, unit
# conversions, top_k selection or extra_props are written correctly.

from pathlib import Path

import pytest

from cellsim.dock.export import export_poses_sdf
from cellsim.dock.vina import DockingResult


def _result(poses=None, ok=True, reason=""):
    return DockingResult(
        receptor_source="example_receptor",
        ligand_smiles="CCO",
        ok=ok,
        reason=reason,
        poses=[] if poses is None else poses,
    )


def _block_count(path):
    """Count SDF records. A path that was never created holds none."""
    if not path.exists():
        return 0
    return path.read_text().splitlines().count("$$$$")


def test_no_poses_returns_zero(tmp_path):
    out = tmp_path / "out.sdf"
    n = export_poses_sdf(_result(), out)
    assert n == 0  # 0 poses supplied, so 0 written
    assert _block_count(out) == 0  # one record per written pose: 0


def test_accepts_string_path(tmp_path):
    out = tmp_path / "out.sdf"
    n = export_poses_sdf(_result(), str(out))
    assert n == 0  # 0 poses supplied, so 0 written
    assert _block_count(out) == 0  # 0 written, so 0 records


def test_failed_docking_without_poses_returns_zero(tmp_path):
    out = tmp_path / "out.sdf"
    n = export_poses_sdf(_result(ok=False, reason="docking failed"), out)
    assert n == 0  # no poses exist to write
    assert _block_count(out) == 0  # 0 written, so 0 records


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_properties": False},
        {"top_k": 3},
        {"extra_props": {"triage_verdict": "review"}},
    ],
)
def test_options_do_not_create_poses(tmp_path, kwargs):
    out = tmp_path / "out.sdf"
    n = export_poses_sdf(_result(), out, **kwargs)
    assert n == 0  # options cannot add to 0 supplied poses
    assert _block_count(out) == 0  # 0 written, so 0 records


@pytest.mark.parametrize("bad_pose", [None, object()])
def test_unusable_pose_is_skipped_without_raising(tmp_path, bad_pose):
    out = tmp_path / "out.sdf"
    n = export_poses_sdf(_result(poses=[bad_pose]), out)
    assert n == 0  # 1 supplied - 1 skipped = 0
    assert _block_count(out) == 0  # 0 written, so 0 records


def test_all_unusable_poses_are_skipped(tmp_path):
    out = tmp_path / "out.sdf"
    n = export_poses_sdf(_result(poses=[None, object(), None]), out)
    assert n == 0  # 3 supplied - 3 skipped = 0
    assert _block_count(out) == 0  # 0 written, so 0 records


# LOOKS WRONG: Kd_nM is listed as a plain pose property, I would expect it to be labelled an estimate, because a docking score is not a measured binding free energy and the implied Kd can be badly off.

# NOT SETTLED: Kd_nM has no formula or temperature; which equation and temperature convert affinity_kcalmol into Kd_nM?
# NOT SETTLED: top_k does not define "top"; are these the first k entries of result.poses or the k lowest affinities?
