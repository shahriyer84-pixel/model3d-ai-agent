"""Command-line interface for model3d-ai-agent."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .agent import Model3DAgent
from .models import GenerationRequest
from .planner import OpenAIPlanner, RuleBasedPlanner
from .providers import MeshyProvider, ProceduralProvider, TripoProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model3d-agent",
        description="Generate, validate, repair, and export 3D models from text prompts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate a 3D model from a prompt.")
    gen.add_argument("prompt", help="Text description of the 3D model to create.")
    gen.add_argument("--out", default="outputs", help="Output directory (default: outputs).")
    gen.add_argument(
        "--format",
        dest="formats",
        nargs="+",
        default=["obj", "stl", "glb"],
        choices=["obj", "stl", "glb", "gltf"],
        help="Export formats (default: obj stl glb).",
    )
    gen.add_argument(
        "--provider",
        default="procedural",
        choices=["procedural", "meshy", "tripo"],
        help="Geometry backend provider (default: procedural).",
    )
    gen.add_argument("--height", type=float, default=2.0, help="Target normalized height (default: 2.0).")
    gen.add_argument("--name", default=None, help="Optional output filename stem.")
    gen.add_argument("--offline", action="store_true", help="Force deterministic local planner.")
    gen.add_argument("--no-repair", action="store_true", help="Disable automatic mesh repair.")

    sub.add_parser("mcp", help="Run the zero-dependency stdio MCP server.")

    serve = sub.add_parser("serve", help="Run the optional FastAPI HTTP server.")
    serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "mcp":
        from .mcp_server import run_stdio

        run_stdio()
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print("FastAPI/uvicorn not installed. Run: pip install -e '.[api]'")
            return 1
        uvicorn.run("model3d_agent.api_server:app", host=args.host, port=args.port)
        return 0

    if args.command == "generate":
        planner = RuleBasedPlanner() if args.offline else OpenAIPlanner()
        if args.provider == "meshy":
            provider = MeshyProvider()
        elif args.provider == "tripo":
            provider = TripoProvider()
        else:
            provider = ProceduralProvider()

        agent = Model3DAgent(planner=planner, provider=provider)
        req = GenerationRequest(
            prompt=args.prompt,
            output_dir=Path(args.out),
            formats=tuple(args.formats),
            target_height=args.height,
            name=args.name,
            auto_repair=not args.no_repair,
        )
        result = agent.run(req)
        print(f"Title: {result.scene.title} ({result.scene.category})")
        print(f"Vertices: {result.validation.vertex_count} | Triangles: {result.validation.face_count}")
        print(f"Valid: {result.validation.is_valid}")
        for key, path in result.exported_files.items():
            print(f"  [{key}] {path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
