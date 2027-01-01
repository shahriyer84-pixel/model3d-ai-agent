# Contributing

Thanks for contributing to `model3d-ai-agent`!

## Local Setup

```bash
git clone https://github.com/[your-username]/model3d-ai-agent.git
cd model3d-ai-agent
python3 -m unittest discover -s tests -v
```

## Guidelines

1. Keep core runtime code free of mandatory third-party dependencies unless discussed in an issue.
2. Add unit tests in `tests/` for new planners, primitives, validators, or exporters.
3. Run `python3 -m unittest discover -s tests -v` before opening a pull request.
4. Keep new cloud providers behind `Base3DProvider` in `model3d_agent/providers.py` and never commit API keys.
