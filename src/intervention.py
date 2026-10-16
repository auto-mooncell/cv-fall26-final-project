"""Serializable intervention specifications for physical video rollouts.

The representation deliberately keeps geometry and physics explicit. A renderer
or simulator may add derived fields, but an intervention JSON must be sufficient
to reconstruct the user operation without reading a target video.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class InterventionType(str, Enum):
    GEOMETRY_INSERT = "geometry_insert"
    REFERENCE_INSERT = "reference_insert"
    STROKE_PHYSICAL = "stroke_physical"
    DELETE = "delete"
    APPLY_FORCE = "apply_force"


@dataclass
class ShapeSpec:
    """Shape evidence supplied to the intervention.

    `mask_path` and `mesh_path` are project-relative paths. `polygon` is a
    list of 2-D points in normalized image or world coordinates, as declared by
    `coordinate_frame`.
    """

    kind: str = "none"
    mask_path: str | None = None
    polygon: list[list[float]] | None = None
    mesh_path: str | None = None
    reference_image: str | None = None
    coordinate_frame: str = "normalized_image"

    def __post_init__(self) -> None:
        if self.kind not in {"none", "mask", "polygon", "mesh", "reference"}:
            raise ValueError(f"unsupported shape kind: {self.kind}")
        if self.kind == "mask" and not self.mask_path:
            raise ValueError("mask shape requires mask_path")
        if self.kind == "polygon" and not self.polygon:
            raise ValueError("polygon shape requires polygon points")
        if self.kind == "mesh" and not self.mesh_path:
            raise ValueError("mesh shape requires mesh_path")
        if self.kind == "reference" and not self.reference_image:
            raise ValueError("reference shape requires reference_image")


@dataclass
class PhysicalProperties:
    mass_kg: float | None = None
    density_kg_m3: float | None = None
    friction: float = 0.5
    restitution: float = 0.0
    is_static: bool = False
    gravity_enabled: bool = True
    material: str | None = None

    def __post_init__(self) -> None:
        if self.mass_kg is not None and self.mass_kg < 0:
            raise ValueError("mass_kg must be non-negative")
        if self.density_kg_m3 is not None and self.density_kg_m3 <= 0:
            raise ValueError("density_kg_m3 must be positive")
        if not 0 <= self.friction <= 1 or not 0 <= self.restitution <= 1:
            raise ValueError("friction and restitution must be in [0, 1]")
        if self.is_static:
            self.gravity_enabled = False
            self.mass_kg = 0.0


@dataclass
class Timing:
    frame: int
    duration_frames: int = 1
    fps: float = 12.0

    def __post_init__(self) -> None:
        if self.frame < 0 or self.duration_frames <= 0 or self.fps <= 0:
            raise ValueError("invalid intervention timing")


@dataclass
class Intervention:
    type: InterventionType
    shape: ShapeSpec = field(default_factory=ShapeSpec)
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    depth: float | None = None
    physics: PhysicalProperties = field(default_factory=PhysicalProperties)
    timing: Timing = field(default_factory=lambda: Timing(frame=0))
    force: list[float] | None = None
    target_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.position) not in (2, 3):
            raise ValueError("position must have 2 or 3 coordinates")
        if self.type == InterventionType.APPLY_FORCE and self.force is None:
            raise ValueError("apply_force requires force")
        if self.type in (InterventionType.DELETE, InterventionType.APPLY_FORCE) and not self.target_id:
            raise ValueError(f"{self.type.value} requires target_id")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["type"] = self.type.value
        return value

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Intervention":
        raw = dict(value)
        raw["type"] = InterventionType(raw["type"])
        raw["shape"] = ShapeSpec(**raw.get("shape", {}))
        raw["physics"] = PhysicalProperties(**raw.get("physics", {}))
        raw["timing"] = Timing(**raw.get("timing", {"frame": 0}))
        return cls(**raw)

    @classmethod
    def from_json(cls, payload: str | Path) -> "Intervention":
        text = Path(payload).read_text() if isinstance(payload, Path) else payload
        return cls.from_dict(json.loads(text))


def _polyline_length(points: Sequence[Sequence[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def stroke_to_intervention(
    points: Iterable[Iterable[float]],
    *,
    line_width: float,
    frame: int,
    density_kg_m3: float = 600.0,
    thickness: float = 0.01,
    is_static: bool = False,
    coordinate_frame: str = "normalized_image",
    metadata: Mapping[str, Any] | None = None,
) -> Intervention:
    """Turn a drawn polyline into a physical capsule-like body.

    Rule: approximate swept area as `line_width * length + pi*r^2` (two rounded
    caps are approximated by one circle), then volume = area * thickness and
    mass = density * volume. A static stroke is represented by mass zero and
    gravity disabled; a dynamic stroke participates in gravity and collisions.
    The simulator may replace the polygon with a capsule mesh, but must retain
    these derived values in metadata for auditability.
    """

    pts = [[float(v) for v in p] for p in points]
    if len(pts) < 2 or line_width <= 0 or thickness <= 0:
        raise ValueError("a stroke needs at least two points and positive dimensions")
    length = _polyline_length(pts)
    radius = line_width / 2.0
    area = line_width * length + math.pi * radius * radius
    mass = density_kg_m3 * area * thickness
    physics = PhysicalProperties(
        mass_kg=0.0 if is_static else mass,
        density_kg_m3=density_kg_m3,
        is_static=is_static,
        gravity_enabled=not is_static,
    )
    meta = dict(metadata or {})
    meta.update({"stroke_length": length, "stroke_area": area, "stroke_thickness": thickness})
    return Intervention(
        type=InterventionType.STROKE_PHYSICAL,
        shape=ShapeSpec(kind="polygon", polygon=pts, coordinate_frame=coordinate_frame),
        position=list(pts[0]),
        physics=physics,
        timing=Timing(frame=frame),
        metadata=meta,
    )
