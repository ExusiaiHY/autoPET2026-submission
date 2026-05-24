"""Click JSON parsing utilities for interactive inference."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Tuple


Point3D = Tuple[int, int, int]  # Stored internally as (z, y, x)
FOREGROUND_KEYS = ("foreground", "positive", "fg")
BACKGROUND_KEYS = ("background", "negative", "bg")


@dataclass
class ClickSet:
    """Accumulated foreground/background clicks for one interaction step."""

    foreground: List[Point3D] = field(default_factory=list)
    background: List[Point3D] = field(default_factory=list)

    @property
    def has_clicks(self) -> bool:
        return bool(self.foreground or self.background)

    def extend(self, other: "ClickSet") -> None:
        self.foreground.extend(other.foreground)
        self.background.extend(other.background)


def load_clicks(path: Path, coordinate_order: str = "xyz") -> ClickSet:
    """Load clicks from JSON, returning empty clicks when the file is absent."""
    path = Path(path)
    if not path.exists():
        return ClickSet()

    payload = json.loads(path.read_text())
    return ClickSet(
        foreground=_extract_clicks(payload, FOREGROUND_KEYS, coordinate_order),
        background=_extract_clicks(payload, BACKGROUND_KEYS, coordinate_order),
    )


def _extract_clicks(payload: Any, keys: Iterable[str], coordinate_order: str) -> List[Point3D]:
    for key in keys:
        if isinstance(payload, dict) and key in payload:
            return [_normalize_point(point, coordinate_order) for point in _normalize_point_list(payload[key])]
    return []


def _normalize_point_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        for nested_key in ("points", "clicks", "items"):
            if nested_key in value:
                nested_value = value[nested_key]
                return list(nested_value) if isinstance(nested_value, list) else []
        return [value]
    if isinstance(value, list):
        return value
    return []


def _normalize_point(point: Any, coordinate_order: str) -> Point3D:
    if isinstance(point, dict):
        if {"x", "y", "z"}.issubset(point.keys()):
            return (
                int(round(point["z"])),
                int(round(point["y"])),
                int(round(point["x"])),
            )
        raise ValueError(f"Point dict must contain x/y/z keys, got: {point}")

    if isinstance(point, Sequence) and len(point) == 3:
        if set(coordinate_order) != {"x", "y", "z"}:
            raise ValueError(f"coordinate_order must be a permutation of xyz, got {coordinate_order}")
        values = {axis: int(round(value)) for axis, value in zip(coordinate_order, point)}
        return (values["z"], values["y"], values["x"])

    raise ValueError(f"Unsupported point representation: {point!r}")
