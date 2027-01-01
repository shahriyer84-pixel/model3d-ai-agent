"""Prompt-to-scene planner with optional LLM support and deterministic fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import List

from .models import PrimitiveSpec, SceneSpec


def _slug_title(prompt: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", "", prompt).strip()
    return cleaned.title()[:48] or "Generated Model"


def _build_rocket() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("cylinder", "body", (0.0, 1.0, 0.0), params={"radius": 0.34, "height": 1.6, "segments": 24}),
        PrimitiveSpec("cone", "nose_cone", (0.0, 2.15, 0.0), params={"radius": 0.34, "height": 0.7, "segments": 24}),
        PrimitiveSpec("cylinder", "nozzle", (0.0, 0.1, 0.0), params={"radius": 0.22, "height": 0.2, "segments": 20}),
        PrimitiveSpec("box", "fin_1", (0.38, 0.35, 0.0), (0.0, 0.0, -18.0), params={"sx": 0.28, "sy": 0.55, "sz": 0.05}),
        PrimitiveSpec("box", "fin_2", (-0.38, 0.35, 0.0), (0.0, 0.0, 18.0), params={"sx": 0.28, "sy": 0.55, "sz": 0.05}),
        PrimitiveSpec("box", "fin_3", (0.0, 0.35, 0.38), (18.0, 0.0, 0.0), params={"sx": 0.05, "sy": 0.55, "sz": 0.28}),
        PrimitiveSpec("box", "fin_4", (0.0, 0.35, -0.38), (-18.0, 0.0, 0.0), params={"sx": 0.05, "sy": 0.55, "sz": 0.28}),
        PrimitiveSpec("torus", "porthole", (0.0, 1.35, 0.33), (90.0, 0.0, 0.0), params={"major_radius": 0.12, "minor_radius": 0.03}),
    ]


def _build_robot() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("box", "torso", (0.0, 1.2, 0.0), params={"sx": 0.85, "sy": 0.95, "sz": 0.55}),
        PrimitiveSpec("box", "head", (0.0, 1.98, 0.0), params={"sx": 0.58, "sy": 0.5, "sz": 0.48}),
        PrimitiveSpec("cylinder", "neck", (0.0, 1.7, 0.0), params={"radius": 0.11, "height": 0.14}),
        PrimitiveSpec("sphere", "eye_left", (-0.14, 2.02, 0.25), params={"radius": 0.07}),
        PrimitiveSpec("sphere", "eye_right", (0.14, 2.02, 0.25), params={"radius": 0.07}),
        PrimitiveSpec("cylinder", "antenna", (0.0, 2.38, 0.0), params={"radius": 0.025, "height": 0.32}),
        PrimitiveSpec("sphere", "antenna_tip", (0.0, 2.55, 0.0), params={"radius": 0.06}),
        PrimitiveSpec("cylinder", "arm_left", (-0.6, 1.18, 0.0), (0.0, 0.0, 12.0), params={"radius": 0.12, "height": 0.78}),
        PrimitiveSpec("cylinder", "arm_right", (0.6, 1.18, 0.0), (0.0, 0.0, -12.0), params={"radius": 0.12, "height": 0.78}),
        PrimitiveSpec("box", "leg_left", (-0.23, 0.4, 0.0), params={"sx": 0.22, "sy": 0.72, "sz": 0.24}),
        PrimitiveSpec("box", "leg_right", (0.23, 0.4, 0.0), params={"sx": 0.22, "sy": 0.72, "sz": 0.24}),
        PrimitiveSpec("box", "foot_left", (-0.23, 0.05, 0.06), params={"sx": 0.26, "sy": 0.1, "sz": 0.38}),
        PrimitiveSpec("box", "foot_right", (0.23, 0.05, 0.06), params={"sx": 0.26, "sy": 0.1, "sz": 0.38}),
    ]


def _build_chair() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("box", "seat", (0.0, 0.75, 0.0), params={"sx": 0.9, "sy": 0.1, "sz": 0.85}),
        PrimitiveSpec("box", "backrest", (0.0, 1.35, -0.37), params={"sx": 0.9, "sy": 1.1, "sz": 0.1}),
        PrimitiveSpec("cylinder", "leg_fl", (-0.36, 0.37, 0.34), params={"radius": 0.06, "height": 0.74}),
        PrimitiveSpec("cylinder", "leg_fr", (0.36, 0.37, 0.34), params={"radius": 0.06, "height": 0.74}),
        PrimitiveSpec("cylinder", "leg_bl", (-0.36, 0.37, -0.34), params={"radius": 0.06, "height": 0.74}),
        PrimitiveSpec("cylinder", "leg_br", (0.36, 0.37, -0.34), params={"radius": 0.06, "height": 0.74}),
    ]


def _build_table() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("box", "top", (0.0, 0.95, 0.0), params={"sx": 1.8, "sy": 0.1, "sz": 1.0}),
        PrimitiveSpec("cylinder", "leg_fl", (-0.75, 0.45, 0.38), params={"radius": 0.06, "height": 0.9}),
        PrimitiveSpec("cylinder", "leg_fr", (0.75, 0.45, 0.38), params={"radius": 0.06, "height": 0.9}),
        PrimitiveSpec("cylinder", "leg_bl", (-0.75, 0.45, -0.38), params={"radius": 0.06, "height": 0.9}),
        PrimitiveSpec("cylinder", "leg_br", (0.75, 0.45, -0.38), params={"radius": 0.06, "height": 0.9}),
    ]


def _build_tree() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("cylinder", "trunk", (0.0, 0.55, 0.0), params={"radius": 0.16, "height": 1.1}),
        PrimitiveSpec("cone", "canopy_low", (0.0, 1.15, 0.0), params={"radius": 0.85, "height": 0.9}),
        PrimitiveSpec("cone", "canopy_mid", (0.0, 1.65, 0.0), params={"radius": 0.65, "height": 0.8}),
        PrimitiveSpec("cone", "canopy_top", (0.0, 2.1, 0.0), params={"radius": 0.42, "height": 0.65}),
    ]


def _build_house() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("box", "walls", (0.0, 0.6, 0.0), params={"sx": 1.5, "sy": 1.2, "sz": 1.2}),
        PrimitiveSpec("cone", "roof", (0.0, 1.65, 0.0), (0.0, 45.0, 0.0), params={"radius": 1.15, "height": 0.9, "segments": 4}),
        PrimitiveSpec("box", "door", (0.0, 0.35, 0.61), params={"sx": 0.32, "sy": 0.7, "sz": 0.06}),
        PrimitiveSpec("cylinder", "chimney", (0.42, 1.55, -0.25), params={"radius": 0.1, "height": 0.6}),
    ]


def _build_lamp() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("cylinder", "base", (0.0, 0.06, 0.0), params={"radius": 0.42, "height": 0.12}),
        PrimitiveSpec("cylinder", "stem", (0.0, 0.95, 0.0), params={"radius": 0.05, "height": 1.7}),
        PrimitiveSpec("cone", "shade", (0.0, 1.85, 0.0), params={"radius": 0.55, "height": 0.55}),
    ]


def _build_sculpture() -> List[PrimitiveSpec]:
    return [
        PrimitiveSpec("cylinder", "pedestal", (0.0, 0.2, 0.0), params={"radius": 0.55, "height": 0.4}),
        PrimitiveSpec("torus", "ring", (0.0, 1.1, 0.0), (65.0, 20.0, 0.0), params={"major_radius": 0.58, "minor_radius": 0.12}),
        PrimitiveSpec("sphere", "core", (0.0, 1.1, 0.0), params={"radius": 0.26}),
    ]


class RuleBasedPlanner:
    """Deterministic prompt-to-3D scene planner requiring zero external APIs."""

    TEMPLATES = {
        "rocket": (_build_rocket, "spacecraft"),
        "spaceship": (_build_rocket, "spacecraft"),
        "robot": (_build_robot, "character"),
        "bot": (_build_robot, "character"),
        "mech": (_build_robot, "character"),
        "chair": (_build_chair, "furniture"),
        "seat": (_build_chair, "furniture"),
        "table": (_build_table, "furniture"),
        "desk": (_build_table, "furniture"),
        "tree": (_build_tree, "nature"),
        "pine": (_build_tree, "nature"),
        "house": (_build_house, "architecture"),
        "cabin": (_build_house, "architecture"),
        "building": (_build_house, "architecture"),
        "lamp": (_build_lamp, "object"),
    }

    def plan(self, prompt: str, target_height: float = 2.0) -> SceneSpec:
        lower = prompt.lower()
        for keyword, (builder, category) in self.TEMPLATES.items():
            if re.search(rf"\b{re.escape(keyword)}\b", lower):
                return SceneSpec(
                    prompt=prompt,
                    title=_slug_title(prompt),
                    category=category,
                    target_height=target_height,
                    primitives=builder(),
                    notes=f"Planned via rule-based template '{keyword}'.",
                )

        # Fallback: parse explicit primitive keyword if present, else sculpture
        for prim in ("cube", "box", "sphere", "cylinder", "cone", "torus"):
            if re.search(rf"\b{prim}\b", lower):
                return SceneSpec(
                    prompt=prompt,
                    title=_slug_title(prompt),
                    category="primitive",
                    target_height=target_height,
                    primitives=[PrimitiveSpec(prim, prim, (0.0, 0.5, 0.0))],
                    notes=f"Planned single primitive '{prim}'.",
                )

        return SceneSpec(
            prompt=prompt,
            title=_slug_title(prompt),
            category="sculpture",
            target_height=target_height,
            primitives=_build_sculpture(),
            notes="No template matched; generated composite geometric sculpture.",
        )


class OpenAIPlanner:
    """Optional OpenAI-compatible chat completions planner (stdlib urllib).

    Reads `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, and `OPENAI_MODEL`.
    Automatically falls back to `RuleBasedPlanner` if unconfigured or unreachable.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fallback: RuleBasedPlanner | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.fallback = fallback or RuleBasedPlanner()

    def plan(self, prompt: str, target_height: float = 2.0) -> SceneSpec:
        if not self.api_key:
            return self.fallback.plan(prompt, target_height=target_height)

        system_msg = (
            "You are a 3D scene planner. Respond ONLY with valid JSON matching: "
            '{"title": str, "category": str, "primitives": ['
            '{"kind": "box|cylinder|cone|sphere|torus", "name": str, '
            '"position": [x,y,z], "rotation_deg": [rx,ry,rz], "scale": [sx,sy,sz], "params": {}}]}. '
            "Keep y-up coordinates and at least 3 well-proportioned primitives."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": f"Design a 3D model for: {prompt}"},
                ],
                "temperature": 0.2,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
            parsed = json.loads(content)
            prims = [
                PrimitiveSpec(
                    kind=str(p["kind"]),
                    name=str(p.get("name", f"part_{idx}")),
                    position=tuple(float(v) for v in p.get("position", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
                    rotation_deg=tuple(float(v) for v in p.get("rotation_deg", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
                    scale=tuple(float(v) for v in p.get("scale", (1.0, 1.0, 1.0))),  # type: ignore[arg-type]
                    params=dict(p.get("params", {})),
                )
                for idx, p in enumerate(parsed.get("primitives", []))
            ]
            if not prims:
                return self.fallback.plan(prompt, target_height=target_height)
            return SceneSpec(
                prompt=prompt,
                title=str(parsed.get("title") or _slug_title(prompt)),
                category=str(parsed.get("category", "custom")),
                target_height=target_height,
                primitives=prims,
                notes=f"Planned via LLM model '{self.model}'.",
            )
        except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError, TimeoutError):
            return self.fallback.plan(prompt, target_height=target_height)
