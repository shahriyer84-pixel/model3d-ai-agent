# model3d-ai-agent
Lightweight Python AI agent that plans, generates, validates, auto-repairs, and exports 3D models (OBJ, STL, GLB, glTF) from text prompts—works offline with zero dependencies, plus optional LLM planning and Meshy/Tripo API adapters.



<img width="1344" height="756" alt="Gemini_Generated_Image (1)" src="https://github.com/user-attachments/assets/f9db5027-6835-4663-b0fe-5da799c1ae67" />


**model3d-ai-agent** is an open-source, lightweight Python AI agent that turns text prompts into validated, normalized 3D models through an autonomous **plan → generate → validate → auto-repair → export** pipeline. It runs completely offline on the Python 3.9+ standard library with zero required runtime dependencies, and cleanly extends to LLMs, cloud 3D APIs, MCP clients, and HTTP services.

### Key Capabilities
- **Autonomous Agent Pipeline (`Model3DAgent`)**: Converts natural-language prompts into structured `SceneSpec` plans, builds triangle meshes, runs geometry validation (degenerate faces, out-of-bounds indices, grounding at `y=0`), performs auto-repair and target-height normalization, and writes a `.meta.json` execution trace alongside exported files.
- **Pure-Python Multi-Format Export**: Generates **OBJ**, **ASCII STL**, binary **glTF 2.0 (GLB)**, and self-contained **glTF** (with area-weighted vertex normals and embedded base64 buffers) without external 3D libraries.
- **Offline Rule-Based Mode + Optional LLM Planning**: Ships with built-in procedural templates (`rocket`, `robot`, `chair`, `table`, `tree`, `house`, `lamp`, basic primitives, and a composite sculpture fallback). Setting `OPENAI_API_KEY` (with optional `OPENAI_BASE_URL` and `OPENAI_MODEL`) enables dynamic OpenAI-compatible scene planning with automatic offline fallback.
- **Cloud Text-to-3D Adapters**: Includes `MeshyProvider` (Meshy API v2) and `TripoProvider` (Tripo OpenAPI) behind a pluggable `Base3DProvider` interface for remote async job submission and polling.
- **Zero-Dependency MCP Server**: Built-in stdio JSON-RPC 2.0 server (`model3d-agent mcp` or `python3 -m model3d_agent.mcp_server`) exposing `generate_3d_model` and `list_templates` for AI assistants like Claude Desktop and Cursor.
- **Optional FastAPI Server**: REST API (`model3d-agent serve` after `pip install -e ".[api]"`) with `/health`, `/templates`, and `/generate` endpoints.
- **Local Browser Previewer**: Drag-and-drop HTML5 Canvas viewer (`viewer/index.html`) to inspect generated `.obj` and ASCII `.stl` meshes with orbit, zoom, and shaded/wireframe toggles.
- **GitHub-Ready Packaging**: Includes a unit test suite (`unittest`), GitHub Actions CI (Python 3.10–3.12), `pyproject.toml`, `.env.example`, `.gitignore`, `CONTRIBUTING.md`, MIT `LICENSE`, and a bundled hero banner (`assets/banner.jpg`).
