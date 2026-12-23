# Contributing to APYROBO

Thanks for your interest in APYROBO! Bug reports, fixes, docs and new
adapters are all welcome.

## Where to Start

The [ROADMAP.md](ROADMAP.md#where-to-start-contributing) section "Where to
start contributing" lists the open work:

- **Registry seeding** (Phase 3) is labeled
  ![help wanted](https://img.shields.io/badge/-help%20wanted-008672) and is
  mentored: the hosted registry service and the first community skills.
- **An adapter for hardware you own.**
  [docs/adapter_authoring.md](docs/adapter_authoring.md) takes you from zero
  to a conformance-passing adapter.
- **Anything else:** open an issue with the use case and the approach you
  have in mind before you write a lot of code.

For a small first task, look for
[issues labeled good first issue](https://github.com/apyrobo/Apyrobo/labels/good%20first%20issue);
if none is open, ask on [Discord](https://discord.gg/n3uX7VmrUr) or in an issue.

### Other Contributions

We also welcome:

- **Bug reports and fixes**
- **Documentation improvements**
- **New capability adapters** for additional robot platforms
- **Skill definitions** — reusable skill JSON files for common tasks

### Spec Changes (RFC Process)

The protocol spec ([spec/](spec/)) is frozen at 1.0 — changes to it go
through a public RFC, not a regular PR. Open an issue with the **RFC: spec
change proposal** template; the lifecycle (14-day comment window, final
comment period, ADR record) is described in
[docs/rfc_process.md](docs/rfc_process.md). Everything *outside* `spec/`
follows the normal PR flow below.

## Development Setup

```bash
# Clone the repo
git clone https://github.com/apyrobo/apyrobo.git
cd apyrobo

# Option A: Local (Python only, no ROS 2 / Gazebo)
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Option B: Docker (Python only, the image CI builds; your checkout is
# copied in at build time, so rebuild after changing files)
docker compose -f docker/docker-compose.ci.yml build
docker compose -f docker/docker-compose.ci.yml run --rm apyrobo bash

# Run tests
pytest

# Lint and format the files you changed (not the whole tree)
ruff check path/to/changed_file.py
ruff format path/to/changed_file.py
```

`ruff check .` and `mypy apyrobo/` still report errors that are already on
`main`, and CI does not fail on lint or type errors yet, so a clean run of
either over the whole tree is not expected. `ruff format .` would reformat
hundreds of files you did not touch; keep formatting to your own changes.

For ROS 2 and Gazebo, the Docker profiles in `docker/docker-compose.yml` run
the simulated stack and its tests: see
[docs/pilot_quickstart.md](docs/pilot_quickstart.md).

## Code Style

- **Python 3.10+** — use modern syntax (type unions with `|`, etc.)
- **Ruff** for linting and formatting (config in `pyproject.toml`)
- **Pydantic v2** for all data schemas
- **Docstrings** on all public classes and functions
- **Tests** for all new functionality — target 80% coverage

## Commit Messages

Use clear, descriptive commit messages:

```
feat(core): add TurtleBot4 capability adapter
fix(safety): enforce speed cap on all move commands
test(skills): add skill chaining integration test
docs: update architecture diagram
```

## Questions?

Join our [Discord](https://discord.gg/n3uX7VmrUr) or
[open an issue](https://github.com/apyrobo/Apyrobo/issues).
