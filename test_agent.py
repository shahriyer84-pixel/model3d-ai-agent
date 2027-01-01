"""Unit tests for model3d-ai-agent (runs with stdlib unittest or pytest)."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model3d_agent import GenerationRequest, MeshData, Model3DAgent
from model3d_agent.mcp_server import handle_request
from model3d_agent.mesh_utils import (
    export_glb,
    export_gltf,
    make_box,
    make_cone,
    make_cylinder,
    make_sphere,
    make_torus,
    repair_mesh,
    validate_mesh,
)
from model3d_agent.planner import RuleBasedPlanner
from model3d_agent.providers import MeshyProvider, TripoProvider


class TestMeshUtils(unittest.TestCase):
    def test_primitives_have_valid_geometry(self) -> None:
        for mesh in (make_box(), make_cylinder(), make_cone(), make_sphere(), make_torus()):
            self.assertGreater(mesh.vertex_count, 0)
            self.assertGreater(mesh.face_count, 0)
            repaired = repair_mesh(mesh, target_height=2.0)
            report = validate_mesh(repaired)
            self.assertTrue(report.is_valid, f"{mesh.name} invalid: {report.issues}")
            self.assertAlmostEqual(report.dimensions[1], 2.0, places=3)

    def test_repair_removes_degenerate_and_oob_faces(self) -> None:
        bad = MeshData(
            vertices=[(0, 1, 0), (1, 1, 0), (0, 2, 0), (0, 1, 1)],
            faces=[
                (0, 1, 2),
                (0, 1, 3),
                (0, 0, 1),    # degenerate
                (0, 1, 99),   # out of bounds
            ],
            name="bad_mesh",
        )
        before = validate_mesh(bad)
        self.assertFalse(before.is_valid)
        self.assertEqual(before.degenerate_faces, 1)
        self.assertEqual(before.out_of_bounds_indices, 1)

        fixed = repair_mesh(bad, target_height=1.5)
        after = validate_mesh(fixed)
        self.assertEqual(after.degenerate_faces, 0)
        self.assertEqual(after.out_of_bounds_indices, 0)
        self.assertTrue(after.is_grounded)
        self.assertAlmostEqual(after.dimensions[1], 1.5, places=3)

    def test_export_glb_and_gltf_structure(self) -> None:
        box = repair_mesh(make_box(), target_height=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = export_glb(box, Path(tmp) / "box.glb")
            raw = glb_path.read_bytes()
            magic, version, total_len = struct.unpack("<4sII", raw[:12])
            self.assertEqual(magic, b"glTF")
            self.assertEqual(version, 2)
            self.assertEqual(total_len, len(raw))

            json_len, json_type = struct.unpack("<II", raw[12:20])
            self.assertEqual(json_type, 0x4E4F534A)
            doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
            self.assertEqual(doc["asset"]["version"], "2.0")
            self.assertEqual(doc["accessors"][0]["count"], box.vertex_count)

            gltf_path = export_gltf(box, Path(tmp) / "box.gltf")
            gltf_doc = json.loads(gltf_path.read_text(encoding="utf-8"))
            self.assertTrue(gltf_doc["buffers"][0]["uri"].startswith("data:application/octet-stream;base64,"))


class TestPlannerAndAgent(unittest.TestCase):
    def test_rule_based_planner_templates(self) -> None:
        planner = RuleBasedPlanner()
        rocket = planner.plan("a retro rocket ship")
        self.assertEqual(rocket.category, "spacecraft")
        self.assertGreaterEqual(len(rocket.primitives), 5)

        robot = planner.plan("cute small robot")
        self.assertEqual(robot.category, "character")

        fallback = planner.plan("an abstract alien monolith")
        self.assertEqual(fallback.category, "sculpture")

    def test_agent_end_to_end_export(self) -> None:
        agent = Model3DAgent(planner=RuleBasedPlanner())
        with tempfile.TemporaryDirectory() as tmp:
            req = GenerationRequest(
                prompt="miniature rocket",
                output_dir=Path(tmp),
                formats=("obj", "stl", "glb", "gltf"),
                target_height=3.0,
                name="test_rocket",
            )
            result = agent.run(req)
            self.assertTrue(result.validation.is_valid)
            self.assertAlmostEqual(result.validation.dimensions[1], 3.0, places=3)

            for key in ("obj", "stl", "glb", "gltf", "meta"):
                self.assertTrue(Path(result.exported_files[key]).exists(), f"Missing {key}")

            obj_text = Path(result.exported_files["obj"]).read_text(encoding="utf-8")
            stl_text = Path(result.exported_files["stl"]).read_text(encoding="utf-8")
            self.assertIn("v ", obj_text)
            self.assertIn("solid ", stl_text)
            self.assertEqual(Path(result.exported_files["glb"]).read_bytes()[:4], b"glTF")

    def test_cloud_providers_validation_and_submit(self) -> None:
        meshy = MeshyProvider(api_key="")
        with self.assertRaises(ValueError):
            meshy.submit_task("robot")

        tripo = TripoProvider(api_key="")
        with self.assertRaises(ValueError):
            tripo.submit_task("robot")

        with patch("model3d_agent.providers._http_json", return_value={"result": "meshy_123"}):
            self.assertEqual(MeshyProvider(api_key="test-key").submit_task("robot"), "meshy_123")

        with patch("model3d_agent.providers._http_json", return_value={"data": {"task_id": "tripo_456"}}):
            self.assertEqual(TripoProvider(api_key="test-key").submit_task("robot"), "tripo_456")

    def test_mcp_server_jsonrpc(self) -> None:
        init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "model3d-ai-agent")

        list_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertIn("generate_3d_model", tool_names)
        self.assertIn("list_templates", tool_names)

        with tempfile.TemporaryDirectory() as tmp:
            call_resp = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "generate_3d_model",
                        "arguments": {
                            "prompt": "simple chair",
                            "output_dir": tmp,
                            "formats": ["obj", "glb"],
                            "offline": True,
                        },
                    },
                }
            )
            self.assertFalse(call_resp["result"]["isError"])
            payload = json.loads(call_resp["result"]["content"][0]["text"])
            self.assertTrue(payload["validation"]["is_valid"])
            self.assertTrue(Path(payload["exported_files"]["glb"]).exists())


if __name__ == "__main__":
    unittest.main()
