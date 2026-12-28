import numpy as np
import pytest

from gammapy.datasets.map import MapDataset
from gammapy.irf import EDispKernelMap, EDispMap
from gammapy.maps import Map, MapAxis, WcsGeom

N_RECO = 3
N_TRUE = 4
NPIX = 4


def reco_axis():
    return MapAxis.from_energy_bounds("1 TeV", "10 TeV", nbin=N_RECO)


def true_axis():
    return MapAxis.from_energy_bounds(
        "0.5 TeV", "20 TeV", nbin=N_TRUE, name="energy_true"
    )


def image_geom(npix=NPIX, binsz=1.0):
    return WcsGeom.create(npix=npix, binsz=binsz, frame="galactic")


def kernel_edisp(spatial_geom):
    return EDispKernelMap.from_diagonal_response(
        energy_axis=reco_axis(),
        energy_axis_true=true_axis(),
        geom=spatial_geom,
    )


def migra_edisp(spatial_geom):
    migra = MapAxis.from_bounds(0.2, 5, nbin=5, name="migra")
    return EDispMap.from_geom(spatial_geom.to_cube([migra, true_axis()]))


def make_dataset(mask_data, edisp):
    geom = image_geom().to_cube([reco_axis()])
    mask_safe = Map.from_geom(geom, data=mask_data.copy())
    return MapDataset(
        counts=Map.from_geom(geom),
        edisp=edisp,
        mask_safe=mask_safe,
        name="test",
    )


def full_mask(value):
    return np.full((N_RECO, NPIX, NPIX), value, dtype=bool)


def on_edisp_grid(mask, edisp):
    # A mask for the edisp map must be applicable to its data array
    return np.broadcast_to(mask.data, edisp.edisp_map.data.shape)


@pytest.mark.parametrize("factory", [kernel_edisp, migra_edisp])
@pytest.mark.parametrize("value", [True, False])
def test_uniform_mask_gives_uniform_edisp_mask(factory, value):
    edisp = factory(image_geom())
    dataset = make_dataset(full_mask(value), edisp)

    result = on_edisp_grid(dataset.mask_safe_edisp, edisp)

    # all bins safe -> all True; no bin safe -> all False
    np.testing.assert_array_equal(result, np.full(edisp.edisp_map.data.shape, value))


@pytest.mark.parametrize("factory", [kernel_edisp, migra_edisp])
def test_result_is_boolean_mask(factory):
    dataset = make_dataset(full_mask(True), factory(image_geom()))

    result = dataset.mask_safe_edisp

    assert result.data.dtype == bool


@pytest.mark.parametrize("factory", [kernel_edisp, migra_edisp])
def test_spatial_selection_is_preserved(factory):
    edisp = factory(image_geom())
    mask = full_mask(False)
    mask[:, :, :2] = True  # the first two x columns are safe at every energy
    dataset = make_dataset(mask, edisp)

    result = on_edisp_grid(dataset.mask_safe_edisp, edisp)

    # same spatial grid: x = 0, 1 -> True
    assert np.all(result[..., :2])
    # x = 2, 3 -> False
    assert not np.any(result[..., 2:])


def test_kernel_mask_follows_reco_energy_selection():
    edisp = kernel_edisp(image_geom())
    mask = full_mask(True)
    mask[0] = False  # lowest reco energy bin is unsafe everywhere
    dataset = make_dataset(mask, edisp)

    result = on_edisp_grid(dataset.mask_safe_edisp, edisp)

    # kernel data axes are (energy, energy_true, lat, lon), with reco energy first
    # reco bin 0 -> False for every true energy and pixel
    assert not np.any(result[0])
    # reco bins 1 and 2 -> True
    assert np.all(result[1:])


@pytest.mark.parametrize("factory", [kernel_edisp, migra_edisp])
def test_mask_uses_edisp_spatial_grid(factory):
    # 2 pixels of 2 deg cover the same 4 deg field as 4 pixels of 1 deg
    edisp = factory(image_geom(npix=2, binsz=2.0))
    dataset = make_dataset(full_mask(True), edisp)

    result = dataset.mask_safe_edisp

    # spatial shape is that of the edisp map: (2, 2), not the counts (4, 4)
    assert result.data.shape[-2:] == (2, 2)
    # every counts bin is safe -> every edisp bin inside the field is safe
    assert np.all(result.data)


def test_mask_safe_is_not_modified():
    mask = full_mask(True)
    mask[0] = False
    mask[:, :, 3] = False
    dataset = make_dataset(mask, kernel_edisp(image_geom()))

    dataset.mask_safe_edisp

    # reading a derived mask leaves the dataset's own safe mask unchanged
    np.testing.assert_array_equal(dataset.mask_safe.data, mask)


# LOOKS WRONG: the class example shows "Predicted counts : 91507.69" against "Predicted background counts : 91507.70" with no models, where I would expect identical values, since there is no signal to add (possibly a summation precision effect).

# NOT SETTLED: for a migra-based EDispMap, the safe mask is in reconstructed energy but the map is in true energy; should a pixel be safe if any reco bin is safe, only if all are, or should the selection depend on true energy?
# NOT SETTLED: when the edisp spatial grid differs from the counts grid, should a partly safe or uncovered edisp pixel be True or False (nearest pixel, any overlap, or full overlap)?
