"""Medical image IO for challenge inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk


@dataclass
class VolumeData:
    """Array + reference image metadata pair.

    Exposes spatial geometry (spacing, origin, direction) as first-class
    properties so that downstream consumers never need to call raw SimpleITK
    accessors on the embedded ``image``.
    """

    array: np.ndarray
    image: sitk.Image

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Voxel spacing in mm (x, y, z) as stored in the image header."""
        s = self.image.GetSpacing()
        return (float(s[0]), float(s[1]), float(s[2]))

    @property
    def origin(self) -> tuple[float, float, float]:
        """World-coordinate origin of the image volume."""
        o = self.image.GetOrigin()
        return (float(o[0]), float(o[1]), float(o[2]))

    @property
    def direction(self) -> tuple[float, ...]:
        """Direction cosine matrix flattened to a 9-element tuple."""
        return tuple(float(d) for d in self.image.GetDirection())


def read_mha(path: Path) -> VolumeData:
    """Read an MHA/MHD file and return the array with full image metadata."""
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    return VolumeData(array=array, image=image)


def write_mask_mha(mask: np.ndarray, reference_image: sitk.Image, output_path: Path) -> None:
    """Write a binary mask as MHA, copying geometry from *reference_image*.

    The output image inherits spacing, origin, and direction from
    ``reference_image`` via ``sitk.Image.CopyInformation``, ensuring the
    mask is correctly registered in the same physical coordinate space as
    the input CT/PET volumes.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(reference_image)
    sitk.WriteImage(image, str(output_path))
