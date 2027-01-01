# model3d-ai-agent

![model3d-ai-agent banner](assets/banner.jpg)

<img width="1344" height="756" alt="Gemini_Generated_Image (1)" src="https://github.com/user-attachments/assets/a2e2fe84-8acd-4246-acc9-ed0314f247e6" />


A lightweight, extensible AI agent that **plans → generates → validates → auto-repairs → exports** 3D models (`.obj`, ASCII `.stl`, `.glb`, `.gltf`, and JSON metadata) from text prompts. Works completely offline with zero runtime dependencies, and includes optional OpenAI-compatible LLM planning, a **stdio MCP server**, a **FastAPI endpoint**, and cloud adapters for Meshy and Tripo.

## Features

- **Autonomous Agent Loop (`Model3DAgent`)**: Decomposes prompts into structured `SceneSpec` plans, synthesizes triangle meshes, validates geometry, runs auto-repair/height normalization, and exports artifacts with a full execution trace.
- **Multi-Format Export (Pure Python)**: Exports `.obj`, ASCII `.stl`, binary **glTF 2.0 (`.glb`)**, and self-contained **`.gltf`** (with area-weighted vertex normals and embedded base64 buffer).
- **Zero-Dependency MCP Server**: Built-in stdio JSON-RPC 2.0 server (`python3 -m model3d_agent.mcp_server` or `model3d-agent mcp`) for Claude Desktop, Cursor, and MCP clients.
- **Optional FastAPI Server**: REST endpoints (`/health`, `/templates`, `/generate`) via `pip install -e ".[api]"` and `model3d-agent serve`.
- **Optional LLM Planning**: Set `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL` / `OPENAI_MODEL`) to let an OpenAI-compatible model design custom primitive assemblies. Automatically falls back to local planning if unconfigured or unreachable.
- **Cloud 3D API Adapters**: Includes `MeshyProvider` ([Meshy API v2](https://docs.meshy.ai/en/api/v2/text-to-3d)) and `TripoProvider` ([Tripo OpenAPI](https://developers.tripo3d.ai/en/docs/quick-start)) behind `Base3DProvider`.
- **Browser Previewer**: Open `viewer/index.html` and drag in any generated `.obj` or ASCII `.stl` file to orbit, zoom, and toggle shaded/wireframe views.

## Quick Start

```bash
git clone https://github.com/[your-username]/model3d-ai-agent.git
cd model3d-ai-agent

# Generate a 3D rocket offline (exports .obj, .stl, .glb, and .meta.json)
python3 -m model3d_agent.cli generate "a retro rocket" --offline --out outputs/
```

## Use with AI Assistants (MCP)

Add this to your MCP client config (e.g. Claude Desktop or Cursor):

```json
{
  "mcpServers": {
    "model3d-ai-agent": {
      "command": "python3",
      "args": ["-m", "model3d_agent.mcp_server"]
    }
  }
}
```

Exposed tools: `generate_3d_model` and `list_templates`.

## Run the FastAPI Server

```bash
pip install -e ".[api]"
model3d-agent serve --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "small robot", "formats": ["obj", "glb"], "offline": true}'
```

## Cloud Provider Adapters (Meshy & Tripo)

```bash
export MESHY_API_KEY="your-meshy-key"
model3d-agent generate "cyberpunk helmet" --provider meshy

export TRIPO_API_KEY="your-tripo-key"
model3d-agent generate "low poly treasure chest" --provider tripo
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Publishing to GitHub

1. Update `[your-username]` in `README.md` / `CONTRIBUTING.md` and `[Your Name]` in `LICENSE`.
2. Initialize and push:

```bash
git init
git add .
git commit -m "Initial release: model3d-ai-agent"
git branch -M main
git remote add origin https://github.com/[your-username]/model3d-ai-agent.git
git push -u origin main
```

## License

MIT — see [LICENSE](LICENSE).
