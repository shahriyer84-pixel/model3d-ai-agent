"""Core data models for the 3D Model AI Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

Vec3 = Tuple[float, float, float]
Face = Tuple[int, int, int]


@dataclass
class PrimitiveSpec:
    """A single geometric primitive in a structured 3D scene specification."""

    kind: str  # cube, box, cylinder, sphere, cone, torus
    name: str = "part"
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneSpec:
    """Structured plan produced by the planner before geometry synthesis."""

    prompt: str
    title: str
    category: str
    target_height: float = 2.0
    primitives: List[PrimitiveSpec] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "title": self.title,
            "category": self.category,
            "target_height": self.target_height,
            "notes": self.notes,
            "primitives": [
                {
                    "kind": p.kind,
                    "name": p.name,
                    "position": list(p.position),
                    "rotation_deg": list(p.rotation_deg),
                    "scale": list(p.scale),
                    "params": p.params,
                }
                for p in self.primitives
            ],
        }


@dataclass
class MeshData:
    """Indexed triangle mesh representation (0-based vertex indices)."""

    vertices: List[Vec3] = field(default_factory=list)
    faces: List[Face] = field(default_factory=list)
    name: str = "model"

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        return len(self.faces)


@dataclass
class ValidationReport:
    """Diagnostic results from mesh inspection."""

    is_valid: bool
    vertex_count: int
    face_count: int
    degenerate_faces: int
    out_of_bounds_indices: int
    bbox_min: Vec3
    bbox_max: Vec3
    dimensions: Vec3
    is_grounded: bool
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "degenerate_faces": self.degenerate_faces,
            "out_of_bounds_indices": self.out_of_bounds_indices,
            "bbox_min": list(self.bbox_min),
            "bbox_max": list(self.bbox_max),
            "dimensions": list(self.dimensions),
            "is_grounded": self.is_grounded,
            "issues": list(self.issues),
        }


@dataclass
class AgentStep:
    """A single recorded step in the agent's execution trace."""

    stage: str
    status: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationRequest:
    """Input configuration for a single 3D generation run."""

    prompt: str
    output_dir: Path = Path("outputs")
    formats: Tuple[str, ...] = ("obj", "stl")
    target_height: float = 2.0
    name: str | None = None
    auto_repair: bool = True
    max_attempts: int = 2


@dataclass
class GenerationResult:
    """Final output returned by Model3DAgent.run()."""

    scene: SceneSpec
    mesh: MeshData
    validation: ValidationReport
    exported_files: Dict[str, str]
    steps: List[AgentStep]
