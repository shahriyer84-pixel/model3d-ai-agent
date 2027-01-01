"""Zero-dependency stdio MCP (Model Context Protocol) server for model3d-ai-agent.

Connect this server to Claude Desktop, Cursor, or any MCP-compatible client using:
    python3 -m model3d_agent.mcp_server
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from .agent import Model3DAgent
from .models import GenerationRequest
from .planner import OpenAIPlanner, RuleBasedPlanner

PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "generate_3d_model",
        "description": (
            "Generate, validate, auto-repair, and export a 3D model (.obj, .stl, .glb, .gltf) "
            "from a text prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Description of the 3D model to generate."},
                "output_dir": {
                    "type": "string",
                    "description": "Directory to write exported 3D files (default: outputs).",
                    "default": "outputs",
                },
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["obj", "stl", "glb", "gltf"]},
                    "description": "Export formats (default: ['obj', 'stl', 'glb']).",
                    "default": ["obj", "stl", "glb"],
                },
                "target_height": {
                    "type": "number",
                    "description": "Normalized target height in scene units (default: 2.0).",
                    "default": 2.0,
                },
                "name": {"type": "string", "description": "Optional output filename stem."},
                "offline": {
                    "type": "boolean",
                    "description": "Force deterministic local planner without LLM calls.",
                    "default": False,
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "list_templates",
        "description": "List built-in offline procedural 3D templates supported by RuleBasedPlanner.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _handle_tool_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name == "list_templates":
        templates = sorted(RuleBasedPlanner.TEMPLATES.keys())
        return {
            "content": [{"type": "text", "text": json.dumps({"templates": templates}, indent=2)}],
            "isError": False,
        }

    if name == "generate_3d_model":
        prompt = str(arguments.get("prompt", "")).strip()
        if not prompt:
            return {
                "content": [{"type": "text", "text": "Error: 'prompt' is required."}],
                "isError": True,
            }
        offline = bool(arguments.get("offline", False))
        formats = tuple(arguments.get("formats") or ("obj", "stl", "glb"))
        output_dir = Path(str(arguments.get("output_dir", "outputs")))
        target_height = float(arguments.get("target_height", 2.0))
        model_name = arguments.get("name")

        planner = RuleBasedPlanner() if offline else OpenAIPlanner()
        agent = Model3DAgent(planner=planner)
        result = agent.run(
            GenerationRequest(
                prompt=prompt,
                output_dir=output_dir,
                formats=formats,
                target_height=target_height,
                name=model_name,
            )
        )
        payload = {
            "title": result.scene.title,
            "category": result.scene.category,
            "validation": result.validation.to_dict(),
            "exported_files": result.exported_files,
        }
        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
            "isError": False,
        }

    return {
        "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
        "isError": True,
    }


def handle_request(message: Dict[str, Any]) -> Dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    method = message.get("method", "")
    msg_id = message.get("id")
    params = message.get("params") or {}

    if msg_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "model3d-ai-agent", "version": "0.1.0"},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": TOOLS},
        }

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": _handle_tool_call(tool_name, args),
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio() -> None:
    """Run the MCP server loop over stdin/stdout (newline-delimited JSON-RPC)."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        response = handle_request(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio()
