"""Geometry generation providers for the 3D Model AI Agent."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict

from .mesh_utils import build_primitive, merge_meshes
from .models import MeshData, SceneSpec


class Base3DProvider(ABC):
    """Abstract interface for turning a SceneSpec into a triangle mesh."""

    @abstractmethod
    def generate(self, scene: SceneSpec) -> MeshData:
        """Synthesize a MeshData object for the given scene specification."""


class ProceduralProvider(Base3DProvider):
    """Local zero-dependency provider that composes primitives into a mesh."""

    def generate(self, scene: SceneSpec) -> MeshData:
        parts = [build_primitive(spec) for spec in scene.primitives]
        safe_name = "_".join(scene.title.lower().split()) or "model"
        return merge_meshes(parts, name=safe_name)


def _http_json(
    url: str,
    api_key: str,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class MeshyProvider(Base3DProvider):
    """Adapter for Meshy Text-to-3D API v2.

    Docs: https://docs.meshy.ai/en/api/v2/text-to-3d
    Requires `MESHY_API_KEY` environment variable or constructor argument.
    """

    DEFAULT_ENDPOINT = "https://api.meshy.ai/openapi/v2/text-to-3d"

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = DEFAULT_ENDPOINT,
        art_style: str = "realistic",
        poll_interval: float = 5.0,
        max_wait_seconds: float = 180.0,
    ) -> None:
        self.api_key = api_key or os.getenv("MESHY_API_KEY", "")
        self.endpoint = endpoint.rstrip("/")
        self.art_style = art_style
        self.poll_interval = poll_interval
        self.max_wait_seconds = max_wait_seconds

    def submit_task(self, prompt: str, mode: str = "preview") -> str:
        if not self.api_key:
            raise ValueError("MESHY_API_KEY is required to call MeshyProvider.")
        body = {"mode": mode, "prompt": prompt[:800], "art_style": self.art_style}
        resp = _http_json(self.endpoint, self.api_key, method="POST", payload=body)
        task_id = resp.get("result")
        if not task_id:
            raise RuntimeError(f"Unexpected Meshy response: {resp}")
        return str(task_id)

    def poll_task(self, task_id: str) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("MESHY_API_KEY is required to poll MeshyProvider.")
        deadline = time.monotonic() + self.max_wait_seconds
        url = f"{self.endpoint}/{task_id}"
        while True:
            data = _http_json(url, self.api_key, method="GET")
            status = str(data.get("status", "")).upper()
            if status in ("SUCCEEDED", "FAILED", "CANCELED"):
                return data
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Meshy task {task_id} timed out after {self.max_wait_seconds}s.")
            time.sleep(self.poll_interval)

    def generate(self, scene: SceneSpec) -> MeshData:
        """Submit and poll a Meshy task, returning downloaded mesh or raising with model URLs."""
        task_id = self.submit_task(scene.prompt)
        result = self.poll_task(task_id)
        if str(result.get("status", "")).upper() != "SUCCEEDED":
            raise RuntimeError(f"Meshy generation failed: {result}")
        model_urls = result.get("model_urls", {})
        raise NotImplementedError(
            f"Meshy task {task_id} succeeded. Remote assets ready at: {model_urls}. "
            "Add your preferred GLB/OBJ downloader or parse step to load into MeshData."
        )


class TripoProvider(Base3DProvider):
    """Adapter for Tripo 3D OpenAPI text-to-model endpoint.

    Docs: https://developers.tripo3d.ai/en/docs/quick-start
    Requires `TRIPO_API_KEY` environment variable or constructor argument.
    """

    DEFAULT_ENDPOINT = "https://openapi.tripo3d.ai/v3/generation/text-to-model"

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = DEFAULT_ENDPOINT,
        poll_interval: float = 5.0,
        max_wait_seconds: float = 180.0,
    ) -> None:
        self.api_key = api_key or os.getenv("TRIPO_API_KEY", "")
        self.endpoint = endpoint.rstrip("/")
        self.poll_interval = poll_interval
        self.max_wait_seconds = max_wait_seconds

    def submit_task(self, prompt: str) -> str:
        if not self.api_key:
            raise ValueError("TRIPO_API_KEY is required to call TripoProvider.")
        resp = _http_json(self.endpoint, self.api_key, method="POST", payload={"prompt": prompt})
        data = resp.get("data", {})
        task_id = data.get("task_id") or resp.get("task_id")
        if not task_id:
            raise RuntimeError(f"Unexpected Tripo response: {resp}")
        return str(task_id)

    def poll_task(self, task_id: str, status_base_url: str = "https://openapi.tripo3d.ai/v3/task") -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("TRIPO_API_KEY is required to poll TripoProvider.")
        deadline = time.monotonic() + self.max_wait_seconds
        url = f"{status_base_url.rstrip('/')}/{task_id}"
        while True:
            resp = _http_json(url, self.api_key, method="GET")
            data = resp.get("data", resp)
            status = str(data.get("status", "")).lower()
            if status in ("success", "failed", "cancelled", "canceled"):
                return data
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Tripo task {task_id} timed out after {self.max_wait_seconds}s.")
            time.sleep(self.poll_interval)

    def generate(self, scene: SceneSpec) -> MeshData:
        """Submit and poll a Tripo task, raising with output URLs once complete."""
        task_id = self.submit_task(scene.prompt)
        result = self.poll_task(task_id)
        if str(result.get("status", "")).lower() != "success":
            raise RuntimeError(f"Tripo generation failed: {result}")
        output = result.get("output", {})
        raise NotImplementedError(
            f"Tripo task {task_id} succeeded. Remote assets ready at: {output}. "
            "Add your preferred GLB downloader or parse step to load into MeshData."
        )
