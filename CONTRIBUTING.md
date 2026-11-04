# Contributing to ARBITER

We welcome contributions to ARBITER! This project aims to build production-grade, statistically rigorous trust infrastructure for LLM evaluation.

## Development Workflow

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/TEKURU-ZENO/ARBITER.git
   cd ARBITER
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   ```

3. Run the test suite:
   ```bash
   pytest tests/ -v
   ```

## Coding Standards

- Type annotations are required on public functions and classes.
- Follow PEP 8 style guidelines.
- Add unit tests for every new judge persona, statistical metric, or pipeline component.
- All docs and specifications should be updated under `docs/` when introducing structural changes.
