import numpy as np
import pytest
from gammapy.datasets.map import MapDataset
from gammapy.maps import Map, MapAxis, WcsGeom

MIGRA_CASES = [
    pytest.param(None, id="edisp_kernel_map"),
    pytest.param(
        MapAxis.from_bounds(0.2, 5.0, nbin=10, node_type="edges", name="migra"),
        id="edisp_migra_map",
    ),
]


def make_dataset(npix, binsz, migra_axis=None):
    energy = MapAxis.from_energy_bounds("0.1 TeV", "10 TeV", nbin=2)
    energy_true = MapAxis.from_energy_bounds(
        "0.05 TeV", "20 TeV", nbin=4, name="energy_true"
    )
    geom = WcsGeom.create(npix=npix, binsz=binsz, frame="icrs", axes=[energy])
    return MapDataset.create(
        geom,
        energy_axis_true=energy_true,
        migra_axis=migra_axis,
        binsz_irf=1.0,
    )


def set_mask_safe(dataset, spatial_mask):
    """Apply the same spatial mask to every reconstructed energy bin."""
    geom = dataset.counts.geom
    data = np.broadcast_to(spatial_mask, geom.data_shape).copy()
    dataset.mask_safe = Map.from_geom(geom, data=data)


def assert_every_image_equals(mask, expected):
    # Any non-spatial axes are allowed; each image plane must match.
    images = np.asarray(mask.data).reshape((-1,) + mask.data.shape[-2:])
    assert images.shape[0] >= 1
    for image in images:
        np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("migra_axis", MIGRA_CASES)
def test_mask_safe_edisp_is_boolean_map(migra_axis):
    dataset = make_dataset(npix=(4, 4), binsz=1.0, migra_axis=migra_axis)
    set_mask_safe(dataset, np.ones((4, 4), dtype=bool))

    mask = dataset.mask_safe_edisp

    assert isinstance(mask, Map)
    assert mask.data.dtype == bool


@pytest.mark.parametrize("migra_axis", MIGRA_CASES)
def test_mask_safe_edisp_uses_edisp_spatial_grid(migra_axis):
    # Counts pixels are 0.5 deg, IRF pixels are 1 deg: 8 * 0.5 / 1 = 4 pixels
    dataset = make_dataset(npix=(8, 8), binsz=0.5, migra_axis=migra_axis)
    set_mask_safe(dataset, np.ones((8, 8), dtype=bool))

    mask = dataset.mask_safe_edisp
    edisp_geom = dataset.edisp.edisp_map.geom.to_image()

    assert mask.data.shape[-2:] == (4, 4)
    actual = mask.geom.to_image().get_coord().skycoord
    expected = edisp_geom.get_coord().skycoord
    np.testing.assert_allclose(actual.separation(expected).deg, 0, atol=1e-6)


@pytest.mark.parametrize("migra_axis", MIGRA_CASES)
@pytest.mark.parametrize("value", [True, False])
def test_mask_safe_edisp_uniform_mask(migra_axis, value):
    dataset = make_dataset(npix=(8, 8), binsz=0.5, migra_axis=migra_axis)
    set_mask_safe(dataset, np.full((8, 8), value))

    mask = dataset.mask_safe_edisp

    # all safe stays all safe; all unsafe stays all unsafe, on the 4 x 4 IRF grid
    assert_every_image_equals(mask, np.full((4, 4), value))


@pytest.mark.parametrize("migra_axis", MIGRA_CASES)
def test_mask_safe_edisp_preserves_pattern_on_same_grid(migra_axis):
    dataset = make_dataset(npix=(4, 4), binsz=1.0, migra_axis=migra_axis)
    spatial = np.zeros((4, 4), dtype=bool)
    spatial[0, 1] = True
    spatial[2, 3] = True
    spatial[3, 0] = True
    set_mask_safe(dataset, spatial)

    mask = dataset.mask_safe_edisp

    # identical pixel centres, so safe pixels are (0,1), (2,3), (3,0)
    assert_every_image_equals(mask, spatial)


@pytest.mark.parametrize("migra_axis", MIGRA_CASES)
def test_mask_safe_edisp_follows_safe_region_on_coarser_grid(migra_axis):
    dataset = make_dataset(npix=(8, 8), binsz=0.5, migra_axis=migra_axis)
    spatial = np.zeros((8, 8), dtype=bool)
    spatial[:, 4:] = True
    set_mask_safe(dataset, spatial)

    mask = dataset.mask_safe_edisp

    # each IRF pixel covers 1 / 0.5 = 2 counts columns, so
    # counts columns 4..7 map to IRF columns 4/2=2 and 6/2=3
    expected = np.zeros((4, 4), dtype=bool)
    expected[:, 2:] = True
    assert_every_image_equals(mask, expected)


def test_mask_safe_edisp_reflects_updated_mask_safe():
    dataset = make_dataset(npix=(4, 4), binsz=1.0)
    set_mask_safe(dataset, np.ones((4, 4), dtype=bool))
    assert_every_image_equals(dataset.mask_safe_edisp, np.ones((4, 4), dtype=bool))

    set_mask_safe(dataset, np.zeros((4, 4), dtype=bool))

    assert_every_image_equals(dataset.mask_safe_edisp, np.zeros((4, 4), dtype=bool))


def test_mask_safe_edisp_does_not_modify_mask_safe():
    dataset = make_dataset(npix=(8, 8), binsz=0.5)
    spatial = np.zeros((8, 8), dtype=bool)
    spatial[:, 4:] = True
    set_mask_safe(dataset, spatial)
    before = dataset.mask_safe.data.copy()

    dataset.mask_safe_edisp

    np.testing.assert_array_equal(dataset.mask_safe.data, before)


# LOOKS WRONG: the class example prints "Predicted counts 91507.69" but "Predicted background counts 91507.70", I would expect them to be equal because the dataset has no models.

# NOT SETTLED: if mask_safe differs between reconstructed energy bins, should the edisp mask keep that energy dependence or combine the bins, and if it combines them, with "any" or "all"?
# NOT SETTLED: if one coarse edisp pixel covers both safe and unsafe counts pixels, should it be marked safe or unsafe?
