"""3D Model AI Agent: plan, generate, validate, repair, and export 3D meshes."""

from .agent import Model3DAgent
from .models import (
    AgentStep,
    GenerationRequest,
    GenerationResult,
    MeshData,
    PrimitiveSpec,
    SceneSpec,
    ValidationReport,
)

__all__ = [
    "Model3DAgent",
    "AgentStep",
    "GenerationRequest",
    "GenerationResult",
    "MeshData",
    "PrimitiveSpec",
    "SceneSpec",
    "ValidationReport",
]
__version__ = "0.1.0"
