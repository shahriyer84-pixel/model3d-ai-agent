"""Optional FastAPI HTTP server for model3d-ai-agent.

Install optional dependencies with:
    pip install -e ".[api]"

Run with:
    uvicorn model3d_agent.api_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - optional extra
    raise ImportError(
        "FastAPI dependencies are not installed. Install them with: pip install -e '.[api]'"
    ) from exc

from .agent import Model3DAgent
from .models import GenerationRequest
from .planner import OpenAIPlanner, RuleBasedPlanner

app = FastAPI(
    title="model3d-ai-agent API",
    version="0.1.0",
    description="Generate, validate, auto-repair, and export 3D meshes (OBJ/STL/GLB/glTF) from text prompts.",
)


class GeneratePayload(BaseModel):
    prompt: str = Field(..., min_length=1, description="Text description of the 3D model.")
    output_dir: str = Field(default="outputs", description="Directory for exported files.")
    formats: List[str] = Field(default_factory=lambda: ["obj", "stl", "glb"], description="Export formats.")
    target_height: float = Field(default=2.0, gt=0.0, description="Normalized height.")
    name: Optional[str] = Field(default=None, description="Optional filename stem.")
    offline: bool = Field(default=False, description="Force local deterministic planner.")
    auto_repair: bool = Field(default=True, description="Enable mesh repair and normalization.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}


@app.get("/templates")
def templates() -> dict:
    return {"templates": sorted(RuleBasedPlanner.TEMPLATES.keys())}


@app.post("/generate")
def generate(payload: GeneratePayload) -> dict:
    allowed = {"obj", "stl", "glb", "gltf"}
    bad = [f for f in payload.formats if f.lower().lstrip(".") not in allowed]
    if bad:
        raise HTTPException(status_code=400, detail=f"Unsupported format(s): {bad}. Allowed: {sorted(allowed)}")

    planner = RuleBasedPlanner() if payload.offline else OpenAIPlanner()
    agent = Model3DAgent(planner=planner)
    result = agent.run(
        GenerationRequest(
            prompt=payload.prompt,
            output_dir=Path(payload.output_dir),
            formats=tuple(payload.formats),
            target_height=payload.target_height,
            name=payload.name,
            auto_repair=payload.auto_repair,
        )
    )
    return {
        "scene": result.scene.to_dict(),
        "validation": result.validation.to_dict(),
        "exported_files": result.exported_files,
        "steps": [
            {"stage": s.stage, "status": s.status, "message": s.message}
            for s in result.steps
        ],
    }
