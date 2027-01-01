"""Main orchestrator for the plan -> generate -> validate -> repair -> export loop."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from .mesh_utils import (
    export_glb,
    export_gltf,
    export_obj,
    export_stl_ascii,
    repair_mesh,
    validate_mesh,
)
from .models import AgentStep, GenerationRequest, GenerationResult, MeshData
from .planner import OpenAIPlanner, RuleBasedPlanner
from .providers import Base3DProvider, ProceduralProvider


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return stem[:48] or "model"


class Model3DAgent:
    """Autonomous agent that turns a text prompt into validated 3D mesh files."""

    def __init__(
        self,
        planner: RuleBasedPlanner | OpenAIPlanner | None = None,
        provider: Base3DProvider | None = None,
    ) -> None:
        self.planner = planner or OpenAIPlanner()
        self.provider = provider or ProceduralProvider()

    def run(self, request: GenerationRequest) -> GenerationResult:
        steps: List[AgentStep] = []

        # 1. Plan
        scene = self.planner.plan(request.prompt, target_height=request.target_height)
        steps.append(
            AgentStep(
                stage="plan",
                status="ok",
                message=f"Planned '{scene.title}' ({len(scene.primitives)} primitives).",
                details={"category": scene.category, "notes": scene.notes},
            )
        )

        # 2. Generate
        mesh: MeshData = self.provider.generate(scene)
        steps.append(
            AgentStep(
                stage="generate",
                status="ok",
                message=f"Synthesized {mesh.vertex_count} vertices and {mesh.face_count} triangles.",
            )
        )

        # 3. Validate & optional normalize/auto-repair loop
        report = validate_mesh(mesh)
        steps.append(
            AgentStep(
                stage="validate",
                status="ok" if report.is_valid else "warn",
                message="Mesh passed validation." if report.is_valid else f"Found {len(report.issues)} issue(s).",
                details={"issues": report.issues},
            )
        )

        needs_resize = (
            request.target_height is not None
            and report.dimensions[1] > 1e-6
            and abs(report.dimensions[1] - request.target_height) > 1e-3
        )
        attempts = 0
        while request.auto_repair and (not report.is_valid or needs_resize) and attempts < request.max_attempts:
            attempts += 1
            mesh = repair_mesh(mesh, target_height=request.target_height)
            report = validate_mesh(mesh)
            needs_resize = False
            steps.append(
                AgentStep(
                    stage="repair",
                    status="ok" if report.is_valid else "warn",
                    message=(
                        f"Auto-repair/normalize pass {attempts} completed cleanly."
                        if report.is_valid
                        else f"Auto-repair pass {attempts} left {len(report.issues)} issue(s)."
                    ),
                    details={"issues": report.issues},
                )
            )

        # 4. Export requested formats + metadata manifest
        out_dir = Path(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _safe_stem(request.name or scene.title)
        exported: Dict[str, str] = {}

        exporters = {
            "obj": export_obj,
            "stl": export_stl_ascii,
            "glb": export_glb,
            "gltf": export_gltf,
        }
        for fmt in request.formats:
            fmt_lower = fmt.lower().lstrip(".")
            if fmt_lower not in exporters:
                raise ValueError(f"Unsupported export format: {fmt!r}")
            path = exporters[fmt_lower](mesh, out_dir / f"{stem}.{fmt_lower}")
            exported[fmt_lower] = str(path)

        meta_path = out_dir / f"{stem}.meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "scene": scene.to_dict(),
                    "validation": report.to_dict(),
                    "exported_files": exported,
                    "steps": [
                        {"stage": s.stage, "status": s.status, "message": s.message}
                        for s in steps
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        exported["meta"] = str(meta_path)
        steps.append(
            AgentStep(
                stage="export",
                status="ok",
                message=f"Exported {len(exported)} file(s) to {out_dir}.",
                details=exported,
            )
        )

        return GenerationResult(
            scene=scene,
            mesh=mesh,
            validation=report,
            exported_files=exported,
            steps=steps,
        )
