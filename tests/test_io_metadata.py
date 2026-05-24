"""Tests for VolumeData metadata properties and write_mask_mha geometry preservation."""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from src.inference.io import VolumeData, write_mask_mha


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sitk_image(
    shape: tuple[int, int, int] = (4, 6, 8),
    spacing: tuple[float, float, float] = (1.5, 2.0, 2.5),
    origin: tuple[float, float, float] = (-10.0, 20.0, 5.0),
    direction: tuple[float, ...] = (1, 0, 0, 0, 1, 0, 0, 0, 1),
) -> sitk.Image:
    """Create a synthetic SimpleITK image with explicit geometry."""
    # sitk.Image expects (x, y, z) size, but shape is (z, y, x) in numpy
    image = sitk.Image(shape[2], shape[1], shape[0], sitk.sitkFloat32)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)
    return image


# ---------------------------------------------------------------------------
# VolumeData property tests
# ---------------------------------------------------------------------------

def test_volume_data_spacing_from_image():
    spacing = (0.8, 0.8, 3.0)
    image = _make_sitk_image(spacing=spacing)
    array = sitk.GetArrayFromImage(image)
    vol = VolumeData(array=array, image=image)

    assert vol.spacing == spacing


def test_volume_data_origin_from_image():
    origin = (-100.5, 42.0, 7.25)
    image = _make_sitk_image(origin=origin)
    array = sitk.GetArrayFromImage(image)
    vol = VolumeData(array=array, image=image)

    assert vol.origin == origin


def test_volume_data_direction_from_image():
    # Identity direction
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    image = _make_sitk_image(direction=direction)
    array = sitk.GetArrayFromImage(image)
    vol = VolumeData(array=array, image=image)

    assert vol.direction == direction


def test_volume_data_direction_non_identity():
    # 90-degree rotation about z-axis
    direction = (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    image = _make_sitk_image(direction=direction)
    array = sitk.GetArrayFromImage(image)
    vol = VolumeData(array=array, image=image)

    assert vol.direction == direction


def test_volume_data_properties_are_plain_tuples():
    """Ensure properties return plain Python tuples, not sitk proxies."""
    image = _make_sitk_image()
    array = sitk.GetArrayFromImage(image)
    vol = VolumeData(array=array, image=image)

    assert isinstance(vol.spacing, tuple)
    assert isinstance(vol.origin, tuple)
    assert isinstance(vol.direction, tuple)
    assert all(isinstance(v, float) for v in vol.spacing)
    assert all(isinstance(v, float) for v in vol.origin)
    assert all(isinstance(v, float) for v in vol.direction)


# ---------------------------------------------------------------------------
# write_mask_mha geometry preservation tests
# ---------------------------------------------------------------------------

def test_write_mask_mha_preserves_reference_geometry(tmp_path):
    spacing = (1.5, 2.0, 2.5)
    origin = (-10.0, 20.0, 5.0)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    shape = (4, 6, 8)

    reference = _make_sitk_image(shape=shape, spacing=spacing, origin=origin, direction=direction)
    mask = np.ones(shape, dtype=np.uint8)

    output_path = tmp_path / "mask.mha"
    write_mask_mha(mask, reference, output_path)

    result = sitk.ReadImage(str(output_path))
    assert tuple(result.GetSpacing()) == spacing
    assert tuple(result.GetOrigin()) == origin
    assert tuple(result.GetDirection()) == direction
    assert result.GetSize() == (shape[2], shape[1], shape[0])


def test_write_mask_mha_preserves_non_identity_direction(tmp_path):
    direction = (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    shape = (3, 4, 5)

    reference = _make_sitk_image(shape=shape, direction=direction)
    mask = np.zeros(shape, dtype=np.uint8)

    output_path = tmp_path / "subdir" / "mask.mha"
    write_mask_mha(mask, reference, output_path)

    result = sitk.ReadImage(str(output_path))
    assert tuple(result.GetDirection()) == direction


def test_write_mask_mha_creates_parent_directories(tmp_path):
    shape = (2, 3, 4)
    reference = _make_sitk_image(shape=shape)
    mask = np.zeros(shape, dtype=np.uint8)

    output_path = tmp_path / "a" / "b" / "c" / "mask.mha"
    write_mask_mha(mask, reference, output_path)

    assert output_path.exists()
