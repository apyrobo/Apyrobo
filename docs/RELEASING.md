# Releasing apyrobo

A release is: bump the version, check, tag, upload.
`scripts/release_check.py` does the checking; it never bumps, tags or uploads.

## 1. Bump the version

```bash
scripts/bump_version.sh X.Y.Z
```

This updates `pyproject.toml`, `apyrobo/__version__.py` and both `"version"`
fields in `server.json` (the MCP Registry reads them). It also renames the
`CHANGELOG.md` `[Unreleased]` section to `## [X.Y.Z] - <today>` and starts a new
empty `[Unreleased]` above it. If `[Unreleased]` is empty, or `X.Y.Z` already
has a section, it refuses and changes nothing. It never commits or tags.

## 2. Check

```bash
pip install build twine
python scripts/release_check.py
```

Every line must say `PASS`; the script exits 1 otherwise. It checks that:

| Check | What a FAIL usually means |
| --- | --- |
| pyproject.toml and server.json versions match | the version was edited by hand in one place only |
| CHANGELOG.md has a section for this version, with entries | `[Unreleased]` was not renamed, or the section is empty or holds placeholder comments, so the release notes would ship blank |
| mcp-name marker in README.md | the `<!-- mcp-name: … -->` line was removed |
| sdist and wheel build | packaging error (`python -m build`) |
| twine check | the README does not render on PyPI |
| mcp-name marker in wheel METADATA | the README is not the package description |
| wheel installs in a fresh venv | a dependency or packaging problem |
| apyrobo mcp answers initialize | the installed server does not start, or `apyrobo/__version__.py` disagrees with `pyproject.toml` |
| apyrobo mcp lists its tools | the server starts but serves no tools |
| an over-limit move is clamped | the safety clamp is not applied in the installed package |

The last four install the wheel in a temporary venv (dependencies come from
PyPI, so this needs network) and talk to `apyrobo mcp` over stdio on
`mock://`, with no robot. `--static` runs only the first three checks;
`--keep` leaves the built files and venv in the temp folder.

## 3. Tag

```bash
git tag vX.Y.Z && git push origin vX.Y.Z
```

Pushing a `v*` tag runs `.github/workflows/python-package.yml`, which builds,
publishes to PyPI through a Trusted Publisher (the `pypi` environment must be
set up on GitHub and pypi.org, see the comment at the top of that file) and
creates the GitHub Release. Without the Trusted Publisher, upload by hand
with `python -m twine upload dist/*`.

The GitHub Release starts with generated notes, which list merged pull requests
only, so a change pushed without one is missing. Edit the release and paste the
`### Highlights` block above them, not the whole version section, which is too
long to read there. This prints the block with links that work on the release
page (put the version in `TAG`):

```bash
TAG=vX.Y.Z
awk '/^### /{if (f) exit; f = /Highlights/; next} f' CHANGELOG.md |
  sed "s#](#](https://github.com/apyrobo/Apyrobo/blob/$TAG/#g"
```

Below it, link the full list:
`https://github.com/apyrobo/Apyrobo/blob/vX.Y.Z/CHANGELOG.md`.

## 4. Check the published package

Once the upload is on PyPI, from any machine with Python 3.10+:

```bash
python scripts/release_smoke.py X.Y.Z
```

It installs `apyrobo==X.Y.Z` from PyPI in a fresh temp venv with the official
MCP Python SDK, starts `apyrobo mcp --max-speed 0.5 --no-go 2,2,4,4` on
`mock://` and drives it with the SDK's client. Every line must say `PASS`
(exit 1 otherwise): the package installs, the installed version is X.Y.Z, the
server answers and lists `move_to`, a 2 m/s move is clamped to 0.5 m/s, a move
to (3, 3) inside the zone is refused, and the robot did not move on that
refusal. `--wheel dist/apyrobo-X.Y.Z-py3-none-any.whl` runs the same checks on
a local wheel before the upload. It never tags or uploads anything.

## 5. Publish to the MCP Registry

After the PyPI release, publish `server.json` to the MCP Registry with
`mcp-publisher` (the registry checks the `mcp-name` marker on PyPI).

## 6. After PyPI shows the release: switch installs back

PyPI 4.0.0 has no `apyrobo mcp`, so until a newer release is on PyPI the pages
below install from GitHub (`git+https://github.com/apyrobo/Apyrobo`). Once
`pip index versions apyrobo` shows the new version, change each one back to
`pip install apyrobo` (or `uvx apyrobo mcp …` in place of
`uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp …`), and drop
the sentence that explains why the page installs from GitHub:

- `README.md`
- `ROADMAP.md`
- `llms.txt`
- `demos/drone_survey/README.md`
- `docs/QUICKSTART.md`
- `docs/TURTLEBOT4.md`
- `docs/adapter_authoring.md`
- `docs/conformance.md`
- `docs/conformance_results.md`
- `docs/first-real-robot.md`
- `docs/mcp.md`
- `docs/quickstart_5min.md`
- `docs/skill_packaging.md`
- `packaging/mcpb/pyproject.toml`

In `packaging/mcpb/pyproject.toml` (the Claude Desktop bundle) the pinned git
dependency becomes `"apyrobo>=4.2"` (the new release's version) and the
comment above it that explains the pin goes. Set the bundle's `version` in
`packaging/mcpb/manifest.json` if it should match the release. Then build the bundle and attach `apyrobo.mcpb` to the GitHub Release
by hand (nothing publishes it):

```bash
npx @anthropic-ai/mcpb validate packaging/mcpb/manifest.json
npx @anthropic-ai/mcpb pack packaging/mcpb apyrobo.mcpb
```

Try the packed file in Claude Desktop before attaching it.

Then flip `INSTALL_MARKERS` in `tests/test_docs_install_guard.py` to the PyPI
form and update the page tests that check for the git form
(`git grep -l "git+https://github.com/apyrobo/Apyrobo" tests/`). `apyrobo mcp
config` needs no change: it prints the PyPI form by itself for installs at or
above `FIRST_PYPI_MCP_RELEASE` in `apyrobo/mcp_clients.py`. `CHANGELOG.md`
keeps its old lines; they describe what shipped.

`tests/test_releasing_after_release.py` fails if a file in `README.md`,
`ROADMAP.md`, `llms.txt`, `docs/`, `demos/` or `packaging/` carries the git
install form and is missing from this list.

### Sentences that say the release is not out

These pages also tell the reader that PyPI still has 4.0.0 or that a command
is not in a PyPI release yet. Delete or reword each one in the same pass, or a
newcomer reads "not on PyPI yet" after it is:

- `README.md` under "### Try it in 60 seconds (no robot, no ROS)": the line under the one-liner
- `README.md` under "### Install": the note that the last release (4.0.0) is older
- `README.md` under "## Roadmap": "The safety layer, released." (the next PyPI release item)
- `ROADMAP.md` under "## Now — Agent safety / MCP (October 2026 →)": "not yet in a PyPI release" in the `apyrobo mcp` row, "after the next release" in the One-command try-out row, and "The next PyPI release" under **Next**
- `llms.txt` under "## MCP server (start here)": the not-in-a-PyPI-release line
- `demos/drone_survey/README.md` under "# Demo: 10-Drone Coordinated Survey": the "To run on real hardware" paragraph
- `demos/ts_interop/README.md` under "## Run it (mock robot, laptop, seconds)": "Execute mode is newer than the 4.0.0 release"
- `docs/adapter_authoring.md` under "## Step 1 — Scaffold (2 minutes)": why the first line installs from GitHub
- `docs/adapter_authoring.md` under "## Step 4 — Verify like CI will (2 minutes)": the scaffold CI step that fails until a newer release
- `docs/conformance.md` under "## Quick start": why the install lines use GitHub
- `docs/conformance_results.md` under "## Reproduce any row": why the line installs from GitHub
- `docs/first-real-robot.md` under "## 3. Check it on `mock://`": the PyPI release (4.0.0) note
- `docs/mcp.md` under "## Try it in a minute": the Availability note
- `docs/mcp.md` under "## How APYROBO fits with other robot MCP servers": "`uvx apyrobo mcp` after the next release" in the APYROBO row
- `docs/mcp.md` under "### Let apyrobo print the snippet": "until `apyrobo mcp` is in a PyPI release"
- `docs/quickstart_5min.md` under "## What's Next": the MCP row's not-in-PyPI note
- `docs/skill_packaging.md` under "## 5. Testing": the last PyPI release (4.0.0) paragraph
- `packaging/mcpb/README.md` under "# Claude Desktop bundle (.mcpb)": "Until a release with `apyrobo mcp` is on PyPI" in the `pyproject.toml` bullet

The tests that check this wording name 4.0.0 too
(`git grep -l "4\.0\.0" tests/`); update them with the pages. The scaffold
from `apyrobo init --adapter` needs no change: its `apyrobo>=` floor is the
version that wrote it. `tests/test_releasing_after_release.py` also fails if
one of these sentences appears in a page or under a heading missing from this
list.
