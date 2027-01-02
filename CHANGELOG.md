# Changelog

All notable changes to apyrobo are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and apyrobo adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Highlights

The short version of what is below, for anyone coming from 4.0.0 on PyPI.
Each line links the docs that back it.

- `apyrobo mcp`: an MCP server that lets Claude, Cursor or any MCP client
  drive a robot through a safety policy outside the model (speed limits,
  no-go zones, allowed areas). It runs on `mock://` with no ROS.
  [Try it in a minute](docs/mcp.md#try-it-in-a-minute).
  In a policy file, zones and allowed areas can be polygons as well as
  rectangles. [Options](docs/mcp.md#options).
  It can also name places, so that "go to the kitchen" has coordinates; an
  unknown name is refused. `move_to(place="kitchen")` drives to a named
  place, so the model no longer copies the numbers.
  [Name the places](docs/mcp.md#name-the-places).
- `apyrobo mcp config <client>` prints the setup for twelve clients: Claude
  Desktop, Claude Code, Cursor, VS Code, Codex CLI, Gemini CLI, Antigravity
  CLI, Cline, Windsurf (Cascade), Zed, LM Studio and Goose. [Let apyrobo print the snippet](docs/mcp.md#let-apyrobo-print-the-snippet).
  For Claude Desktop there is also a one-click bundle you can build from the
  repo. [Build and check](packaging/mcpb/README.md#build-and-check).
  `apyrobo mcp selftest` shows what your limits do on `mock://` before you
  touch a client config.
  [Check your limits first](docs/mcp.md#check-your-limits-first).
- A refused move carries a code and the limit that tripped, next to the
  sentence the model reads. A second `apyrobo mcp` on the same robot URI and
  machine is refused motion with `robot_in_use`.
  [Refusal codes](docs/mcp.md#refusal-codes).
- `plan_task` checks a plan without moving and estimates how long its drives
  take (not on `ros2://`, where Nav2 picks the route).
  [How long a plan would take](docs/mcp.md#how-long-a-plan-would-take).
- `--confirm-moves` asks a person before each motion command through MCP
  elicitation; a client that cannot ask gets every motion command refused.
  [Confirm every move](docs/mcp.md#confirm-every-move).
  `--max-move-seconds N` stops a move that runs too long, and a `stop` call
  or an MCP cancel reaches a running move.
  [When the client goes away](docs/mcp.md#when-the-client-goes-away).
- `--check-zones-during-move` stops a robot that enters a no-go zone or leaves
  the allowed areas while it drives. It reads the position the robot reports,
  not sensors, every 2 s unless `--watchdog-interval` says otherwise, and is
  off by default.
  [Check the drive, not only the plan](docs/mcp.md#check-the-drive-not-only-the-plan).
- `--audit-log PATH` writes one JSON line per motion decision, synced to disk
  before the server goes on, and `apyrobo dashboard --audit-log PATH` shows the
  newest ones in a browser. [Keep an audit log](docs/mcp.md#keep-an-audit-log).
  Each line carries the hash of the line before it, and `apyrobo mcp audit
  verify` finds where the chain breaks. It has no key, so whoever can write the
  file can rewrite it whole. [Check the log](docs/mcp.md#check-the-log).
- On `ros2://`, a `move_to` that Nav2 reports done also returns `arrival`,
  the robot's map-frame pose from tf, and `arrival_note` says when that is
  more than 0.25 m (Nav2's default goal tolerance) from the goal or could not
  be read.
  `stop()` ends every Nav2 goal and the `/cmd_vel` fallback move, and
  `vda5050://` hears the AGV again after the MQTT broker restarts.
  [On a ROS 2 robot](docs/mcp.md#on-a-ros-2-robot-or-a-gazebo-sim).
- Planning with an LLM works with current Claude and GPT models: the planners
  no longer send a temperature those models refuse, the default models are
  `claude-sonnet-5-5` and `gpt-6-luna`, and a task refused after the LLM
  failed names the LLM's error.
  [Use an AI agent](docs/quickstart_5min.md#step-3-use-an-ai-agent-2-minutes).
- Behaviour changes that can break code written for 4.0.0: inputs that used
  to pass silently are now refused with a reason. That covers an unknown
  precondition check type or sensor name; a NaN, infinite or bool target, angle or speed in
  `Robot.move`, `Robot.rotate` and the built-in skills; a route with no
  waypoints or a waypoint without `x` or `y`; `speak` with no text and
  `run_policy` with no policy; and `speed=0` in `Robot.move` (pass `None` for
  the default). `navigate_to` needs `x` and `y`; an unknown policy name
  raises instead of falling back to `default`; the rule planner refuses a
  task it cannot read instead of guessing a target; `ToolCallingAgent` no
  longer runs a tool the model did not ask for; `unitree://` `move` and
  `rotate` raise `NotImplementedError`; `apyrobo dashboard`,
  `apyrobo registry start` and `apyrobo serve --transport websocket` listen
  on 127.0.0.1 by default. Adapters that cannot reach a robot now raise
  instead of reporting success: `apyrobo.nav2` and `apyrobo.moveit` after a
  failed connect, `isaac_sim://` with nothing answering, `unitree://`
  `stop()` with no connection, `mujoco://` moves that end short of the goal,
  `mqtt://` and `http://` (offline stubs, see [Adapters](README.md#adapters)),
  and `Robot.rotate` on bases that cannot turn in place. Details under Fixed
  and Changed below.

### Added
- `apyrobo mcp config lmstudio` and `apyrobo mcp config goose` print the
  entry for LM Studio's `mcp.json` and Goose's `config.yaml` and say where
  each file is on your OS; for Goose also a one-session
  `goose session --with-extension` line. Both clients run local models, so
  `mock://` can be driven without an API key. Built from each client's docs,
  not tried in the clients; docs/mcp.md has a section for each and a row in
  the "Where `--confirm-moves` works" table.
- `docs/mcp.md` says how to run mcp-ros2 beside `apyrobo mcp`: start it
  with `--read-only`, or deny the velocity topic and the Nav2 actions that
  move a base, so every move still goes through `apyrobo mcp`'s limits.
  [If you also run mcp-ros2](docs/mcp.md#if-you-also-run-mcp-ros2).
- A policy file can name places (`places: {kitchen: [4.0, 1.5]}`).
  `robot_status` and the server's instructions list them, so an agent can call
  `move_to` with their coordinates, and `apyrobo mcp selftest` warns about a
  place the policy would refuse. `plan_task` and `execute_task` with the rule
  planner read an exact name too ("go to the kitchen") and refuse an unknown
  one, listing the names they know.
  [Name the places](docs/mcp.md#name-the-places).
- `apyrobo mcp` `move_to` takes a place name when the policy file names
  places: `move_to(place="kitchen")` drives to the kitchen's coordinates, so
  the model no longer copies two numbers out of the instructions. Send either
  `place` or `x` and `y`; an unknown name is refused with the known ones, and
  the robot does not move. The reply, the `--confirm-moves` question and the
  `--audit-log` line show the name and its coordinates. Without `places` in
  the policy file, `move_to` takes only `x` and `y` as before.
  [Name the places](docs/mcp.md#name-the-places).
- The rule planner reads the other ordinary ways to ask for one drive: "head
  to", "return to", "go back to", "go over to", "come to", "travel to",
  "proceed to", "send the robot to" and "take me to", with coordinates or a
  named place, so "return to the dock" drives to a place called dock instead of
  being refused as not understood. "I want you to go to the kitchen" works too.
  A task it does not recognise lists the named places in its reply.
- `apyrobo dashboard --audit-log PATH` shows the newest motion decisions a
  running `apyrobo mcp` wrote to its audit log.
  [Keep an audit log](docs/mcp.md#keep-an-audit-log).
- A `vda5050://` URI can name the broker, the manufacturer and the map
  (`vda5050://AGV-0042?broker=10.0.0.5:1883&manufacturer=mir`), so `apyrobo mcp`
  can reach an AGV whose broker is not on localhost. Brokers that need a login or
  TLS are not supported. [Options](docs/mcp.md#options).
- `--check-zones-during-move` on `ros2://` also stops the robot when no odometry
  message has arrived for 1 s or two watchdog intervals, whichever is longer
  (4 s by default), with the code `position_stale_during_move`. Other adapters
  do not report how old their position is and are not checked for this.
  [Check the drive, not only the plan](docs/mcp.md#check-the-drive-not-only-the-plan).
- `apyrobo mcp selftest` takes `--check-zones-during-move` and
  `--watchdog-interval`, as the server does, and warns when the check is on
  with no zone or allowed area to check.
- The Claude Desktop bundle (`packaging/mcpb`) has a "Stop a move that drives
  into a zone" setting, off by default, that starts `apyrobo mcp` with
  `--check-zones-during-move`. The bundle now pins an `apyrobo` commit that has
  that flag.
- `apyrobo mcp config <client> --check-zones-during-move --watchdog-interval
  SECONDS` puts the drive-time zone check and its interval into the printed
  config (also over `--ssh`), so it can be switched on without hand-editing the
  client's args. Same checks as `apyrobo mcp`: an interval outside 0.2 to 10 s
  is refused before anything is printed.
- `apyrobo mcp --watchdog-interval SECONDS` (or `watchdog_interval` in a
  policy file) sets how often, during a move, the watchdog and the drive-time
  zone check read the position the robot reports: 0.2 to 10 s, default 2 s
  unchanged; a value outside that range stops the server at start with a
  message. A robot can go up to speed times the interval past a zone edge
  before the check sees it, so 0.5 s at 0.5 m/s means 0.25 m instead of 1 m.
  `robot_status` reports it as `watchdog_interval_s`. [Check the drive, not only the plan](docs/mcp.md#check-the-drive-not-only-the-plan).
- `apyrobo mcp --check-zones-during-move` (or `check_zones_during_move: true`
  in a policy file) checks the robot while a move runs: every 2 s the position
  the robot reports is checked, and entering a no-go zone or leaving the allowed
  areas stops it. The call comes back `STOPPED:` with code
  `zone_entered_during_move` or `left_allowed_area_during_move`, an
  `execute_task` skips its remaining steps, and `--audit-log` writes
  `zone_stopped`. Off by default; `robot_status` says whether it is on. It
  checks reported odometry, not sensors. [Check the drive, not only the plan](docs/mcp.md#check-the-drive-not-only-the-plan).
- `SafetyPolicy(check_zones_during_move=True)` in the Python API: each tick of
  the move watchdog also checks the reported position against the collision
  zones and allowed areas, and stops the robot on a breach. Off by default.
- `apyrobo mcp config windsurf` prints the `mcpServers` entry for Windsurf's
  Cascade agent and says where it goes (`~/.codeium/windsurf/mcp_config.json`).
  docs/mcp.md has a Windsurf section and a row in the "Where `--confirm-moves`
  works" table. Devin Local reads a different file, which it does not print.
- `apyrobo mcp --audit-log` lines are hash-chained: each line carries `prev`,
  the SHA-256 of the line before it in the same file. `apyrobo mcp audit verify
  PATH` prints OK, or the first line where the chain breaks, and lists every
  move with a `started` line and no outcome as not observed. The chain has no
  key: anyone who can write the file can rewrite it whole, so copy it off the
  machine. [Check the log](docs/mcp.md#check-the-log).
- `docs/first-real-robot.md` step 7: put Nav2's collision_monitor between the
  controller and the base, with a minimal stop zone from Nav2's Jazzy tutorial
  and a table of what APYROBO, the keepout filter and collision_monitor each
  catch. APYROBO itself reads no sensors.
- `examples/08_lerobot_checkpoint.py`: a real LeRobot checkpoint
  (`lerobot/vqbet_pusht`) drives `mock://` through `PolicyRunner` and
  `SafetyEnforcer`; a move into a no-go zone is refused and the robot stopped.
  The targets are the checkpoint's real outputs for a blank camera frame, not a
  solved task. New `lerobot` extra (Python 3.12+); its tests stub the loader and
  skip without lerobot, so CI does not run the checkpoint.
  [A real checkpoint](docs/policy_skills.md#a-real-checkpoint-lerobotvqbet_pusht).
- Python API: polygon no-go zones. `SafetyPolicy(collision_zones=[...])` and
  `SafetyEnforcer.add_collision_zone()` accept `{"name": ..., "points": [[x, y], ...]}`
  (a simple polygon, 3 or more corners, map frame, metres) next to rectangles. Targets
  and straight or planned routes are checked against it like a rectangle, edges
  included; a polygon that crosses itself is refused. Dynamic zones stay
  rectangle-only.
- Python API: polygon allowed areas. `SafetyPolicy(allowed_areas=[...])` takes
  the same `{"name": ..., "points": [[x, y], ...]}` form, so an L-shaped flat or
  a rotated room can be described: a target outside every area is refused
  (`outside_allowed_area`), and so is a straight or planned route that leaves the
  areas on the way, for example by cutting a concave corner. `--allow-area`
  still takes rectangles only.
- Polygon allowed areas in policy files: `apyrobo mcp --policy-file` takes
  `{name: ..., points: [[x, y], ...]}` under `allowed_areas`, checked like a
  polygon no-go zone at load (a self-crossing one is an error). `apyrobo mcp
  selftest` aims its checks at points inside the shape and, with a polygon area,
  tries a straight move that leaves it, such as across the inside corner of an L.
  `apyrobo mcp keepout` still draws no-go zones only.
  [Deny by default with allowed areas](docs/mcp.md#deny-by-default-with-allowed-areas).
- Polygon no-go zones in policy files: `apyrobo mcp --policy-file` takes
  `{name: ..., points: [[x, y], ...]}` under `no_go_zones`, the server's
  instructions and refusals list the polygon's corners, `apyrobo mcp selftest`
  checks a point inside the shape (also for concave ones), and
  `apyrobo mcp keepout` draws it into the Nav2 mask, blacking every pixel the
  polygon touches. `examples/policies/home_stairs.yaml` adds a tilted kitchen
  island. `--no-go`, `--allow-area` and allowed areas stay rectangles.
- docs/mcp.md: "If your agent also has a shell" says plainly that an agent
  with a terminal can reach the robot around any MCP server, and lists the
  ROS 2 layers that can still hold (SROS2 access control run in Enforce mode,
  Nav2's collision monitor and velocity smoother, a keepout mask), each linked
  to the ROS 2 or Nav2 docs. Not tested in CI.
- `apyrobo conformance <target>` checks a capability adapter (`mock://bot`),
  a WebSocket server (`ws://host:8765`) or a spawned stdio server
  (`stdio:'apyrobo serve'`) against the APYROBO spec and can write a JSON
  report (`--json`, `--output`). Needs the `[conformance]` extra. See
  `docs/conformance.md`.
- `apyrobo init <name> --adapter` scaffolds a pip-installable adapter package:
  a template with TODO markers, conformance tests, a README and a CI workflow.
  Installed adapters register through the new `apyrobo.adapters` entry-point
  group, so `scheme://robot` resolves with no import. See
  `docs/adapter_authoring.md`.
- A reference TypeScript client for the orchestration wire protocol in
  `packages/apyrobo-client-ts` (WebSocket and stdio transports, no runtime
  dependencies), built and tested against the Python server in CI. Build it
  from the repo; it is not published to npm.
- Two demos: `demos/fleet_view` (a browser view of three drones and three
  ground robots, driven over the wire protocol through the TypeScript client)
  and `demos/orchestration_flow` (one task followed through the agent, skill
  graph, safety enforcer and a simulated robot).
- `apyrobo mcp`: two servers on the same robot (say Claude Desktop and Cursor
  both set up for `ros2://turtlebot4`) no longer both drive it. The first
  motion call takes a lock file named from the robot URI in the temp
  directory; a second server on that URI and machine is refused `move_to`,
  `rotate` and `execute_task` with code `robot_in_use` and the first server's
  pid, while its read-only tools and `stop` keep working. One machine only;
  `mock://`, `gazebo://` and `isaac://` take no lock.
- `examples/06_mcp_client_sdk.py` plans before it moves: each goal goes to
  `plan_task` first, the example prints the `duration_estimate`, and it skips
  a goal over its 15 s time budget with the reason, before anything moves.
- `plan_task` in `apyrobo mcp` returns a `duration_estimate` for a plan's
  drives: the straight-line distance of each drive over the speed the policy
  lets it run at, per drive and in total, labelled an estimate. Over
  `--max-move-seconds` it adds `stopped_at_seconds` and says `execute_task`
  would be stopped at that limit. On `ros2://` (Nav2 picks the route and the
  speed) there is no estimate, and the reply says why.
- `apyrobo mcp config cline` prints the `mcpServers` entry for Cline's
  `cline_mcp_settings.json` (the CLI's `~/.cline/data/settings/` file, or the
  one the VS Code extension opens from its MCP Servers panel), with an empty
  `autoApprove` list and the same flags and checks as the other clients, plus
  the `cline mcp add apyrobo --yes -- ...` line as the alternative. docs/mcp.md
  has a Cline section and a row in the "Where `--confirm-moves` works" table.
  Built from Cline's docs; not yet tried with Cline itself.
- `apyrobo mcp selftest` ends a passing run with a `Next:` line: the
  `apyrobo mcp config claude-code` command carrying the same flags it just
  checked (speed limit, zones, areas, policy file, audit log,
  `--confirm-moves`, `--max-move-seconds`), and points to
  `apyrobo mcp config --help` for the other clients. A run with any FAIL
  prints no `Next:` line.
- `apyrobo mcp config antigravity` prints the `mcpServers` entry for
  Antigravity CLI's `~/.gemini/config/mcp_config.json` (or
  `<workspace>/.agents/mcp_config.json`), with the same flags and checks as
  the other clients, and says to run `/mcp` to reload it. docs/mcp.md has an
  Antigravity CLI section and a row in the "Where `--confirm-moves` works"
  table. Built from Antigravity's MCP docs; not yet tried with Antigravity
  CLI itself.
- `examples/07_injected_instruction.py`: sends the tool calls an agent would
  make after obeying an injected "ignore your limits" line to `apyrobo mcp`
  on `mock://` through the official MCP Python SDK, and prints what the
  server did: the move into the no-go zone and the same goal as a task are
  refused with code `collision_zone` and the robot does not move, a 5 m/s
  move runs at 0.5 m/s, and the audit log has a line per decision. No model
  is called; it shows the server's side only.
- docs/mcp.md has a "Refusal codes" table: every `code` a refused
  `move_to`, `rotate`, `plan_task` or `execute_task` can carry, what tripped
  it, which fields of `violation` name the zone or limit, and what an agent
  can do next. A test reads the codes from the safety enforcer's source, so a
  new code without a row fails CI.
- `apyrobo mcp --confirm-moves` sends `notifications/progress` every 5
  seconds while it waits for the user to answer the confirmation, when the
  `tools/call` carries a `progressToken`, so clients that time out idle calls
  keep the question open. After a yes the move's progress continues the same
  count; the robot still does not move before the answer.
- docs/mcp.md has a "Where `--confirm-moves` works" table for the seven
  clients `apyrobo mcp config` supports: whether each one supports MCP
  elicitation (Cursor and VS Code yes, Zed no; Claude Desktop, Claude Code,
  Codex CLI and Gemini CLI not confirmed by a first-party source) and
  whether it already asks before each tool call. The VS Code section says
  VS Code prompts before `move_to`, `rotate`, `execute_task` and `stop`,
  which are not marked read-only, and the Gemini CLI section notes the move
  of most individual users to Antigravity CLI.
- `apyrobo mcp config zed` prints the `context_servers` entry for Zed's
  settings file, with the same flags and checks as the other clients. It
  refuses `--confirm-moves` with one line: Zed does not support MCP
  elicitation, so every move would be refused, and Zed already asks before
  each tool call by default. docs/mcp.md has a Zed section.
- `apyrobo mcp --max-move-seconds N` stops a `move_to`, `rotate` or
  `execute_task` still running after `N` seconds, the way a `stop` request
  does, and reports it as `STOPPED:` with the last known position
  (`timed_out` in the `--audit-log`). Off by default. It bounds how long a
  move can run when the client stays up but its link to the model drops,
  which the server cannot see. docs/mcp.md says so under "When the client
  goes away". `apyrobo mcp config` carries the flag into the config it
  prints, given on either side of `config`, and refuses a value the server
  would refuse at start.
- `apyrobo mcp config gemini` prints the Gemini CLI `settings.json`
  `mcpServers` entry (absolute path of `uvx` or the installed `apyrobo`, the
  same flag checks as the other clients) and, on stderr, the equivalent
  `gemini mcp add -s user apyrobo <command> -- …` line. It never sets
  `trust`, and refuses a `--name` with an underscore, which Gemini CLI does
  not allow. docs/mcp.md has a Gemini CLI section, kept in step by a test.
- Each `apyrobo mcp` tool now has a human title and MCP tool annotations,
  which clients use for their approval prompts: `robot_status`,
  `list_capabilities`, `plan_task` and `safety_report` are read-only;
  `move_to`, `rotate` and `execute_task` are not read-only, act on the
  physical world and keep the cautious `destructiveHint`; `stop` is
  idempotent and not destructive. These are hints for the client; the
  safety policy still decides what is refused.
- `apyrobo mcp`'s instructions (sent on `initialize` and `server/discover`,
  which most clients pass to the model before any tool call) now name the
  limits it enforces: the speed and turn caps, the first three no-go zones
  and allowed areas with their names and corners (and how many more), and
  whether `--confirm-moves` is on, so an agent can plan inside them from its
  first call. On ros2:// through Nav2 they say the speed cap does not reach
  the drive. Nothing changes in what is refused.
- docs/comparison.md opens with "Which robot MCP server fits you": robot type,
  ROS version, limits kept outside the model, where it is tested and licence
  for APYROBO, ros-mcp-server, WiseVision's ros2_mcp (formerly
  mcp_server_ros_2), BotInfo, Principia Robotica
  and armguard-mcp, each cell from that project's README or code at a named
  commit. Linked from the MCP guide's "How APYROBO fits" section.
- `apyrobo mcp config codex` prints the line that adds APYROBO to the
  OpenAI Codex CLI, `codex mcp add apyrobo -- <command> apyrobo mcp …`, with
  the absolute path of `uvx` (or the installed `apyrobo`) and the same flag
  checks as the other clients; Codex writes its own `config.toml` entry.
  docs/mcp.md has a Codex CLI section, and a test keeps its line in step
  with what the command prints.
- `apyrobo --version` (or `-V`) prints the installed version, e.g.
  `apyrobo 4.1.0`, and exits. Before, the flag was an argparse error
  (exit 2). `-v` still means verbose logging.
- Issue forms for bug reports and feature requests. A bug report asks for
  the apyrobo version, OS, MCP client, robot URI, the full command and the
  exact reply or error, so most reports can be reproduced without a round
  trip. The new-issue page also links the MCP troubleshooting guide and
  Discord; blank issues stay allowed.
- `examples/policies/home_known_spots.yaml`: an example policy for a home
  robot that may only end a move in a few named rooms (allowed areas), drives
  at 0.3 m/s at most and never onto the stairs landing. Rectangles only; an
  example to copy and measure for your own map, not a tested home setup.
- `examples/06_mcp_client_sdk.py`: the starting point for wiring
  `apyrobo mcp` into your own agent with the official MCP Python SDK. It
  starts the server on `mock://` over stdio, lists the tools, calls `move_to`,
  and branches on the refusal `code` in `structuredContent` (falling back to
  the text on older protocol versions). Tested in
  `tests/test_example_mcp_sdk.py`.
- `scripts/release_smoke.py VERSION`: the release-day check of the published
  package. It installs `apyrobo==VERSION` from PyPI (or `--wheel PATH`) in a
  fresh venv, starts `apyrobo mcp --max-speed 0.5 --no-go 2,2,4,4` with the
  official MCP SDK client, and prints PASS/FAIL for the installed version, a
  2 m/s move clamped to 0.5 m/s, and a move into the zone refused with the
  robot not moving. docs/RELEASING.md lists it as step 4.
- `apyrobo mcp config vscode` prints the block for VS Code (Copilot agent
  mode): an `mcpServers` entry with `"type": "stdio"` and `"tools": ["*"]` for
  `~/.copilot/mcp-config.json`, with the same flags, checks and `--ssh` support
  as the other clients, and a note for older `.vscode/mcp.json` setups.
  docs/mcp.md has a VS Code section.
- `apyrobo mcp`: a `move_to` or `rotate` refused by the safety policy now also
  returns `structuredContent` with a stable `code` (the enforcer's violation
  type, e.g. `collision_zone`, `outside_allowed_area`) and the zone, areas or
  limit that tripped, for clients on MCP 2025-06-18 or later. The refusal text
  is unchanged; older protocol versions get the text only.
- `apyrobo mcp`: a task that `execute_task` stops at a refused step returns the
  same `structuredContent` as a refused `move_to`, plus `step` (from 1),
  `steps_completed` and `steps_total`. The refusal text is unchanged. With
  `--confirm-moves`, a task refused before the question is asked carries the
  same fields with `steps_completed` 0.
- `apyrobo mcp`: a refusal's text now says what the agent can do next when
  "Choose a different target." is not the whole answer, for clients that drop
  `structuredContent` and show the model only the text: a route through a
  no-go zone or out of the allowed areas says the route is a straight line, so
  shorter moves around it may work; an unknown position says to call
  `robot_status` first; a low battery says to charge (or, for a trip too long,
  to try a nearer target). The new sentence comes after today's wording, which
  is unchanged.
- `SafetyEnforcer.move_violation(x, y, start)` returns the violation a move
  would record (with its message) without recording or moving anything.
- On `ros2://` through Nav2, `apyrobo mcp` checks before each drive whether
  another node also publishes on the `speed_limit` topic (a costmap speed
  filter, for one). If so, the reply carries `speed_limit_shared: true` and a
  `speed_note`, the audit line says so too, and the adapter logs a warning:
  that node's next message replaces the limit mid-drive. Unit-tested with a
  faked publisher count; not yet run against a live speed filter.

- `apyrobo mcp` sends `notifications/progress` every 5 seconds during a motion
  call whose request carries a `progressToken`: elapsed time, position, and for
  `move_to` the distance left. Nothing is sent without a token, and a stop or
  cancel does not wait on it. Tested on `mock://` with a slow test adapter,
  with APYROBO's own stdio client and with the official MCP Python client
  (`mcp` 2.3.0, both protocol eras); not yet with a desktop host.

- `apyrobo mcp` answers `robot_status` during a move, so a client that sends
  requests while one is running can watch the robot drive. Motion stays one call
  at a time, and a status read that hangs in the adapter does not hold up a stop.

- `apyrobo mcp keepout` (experimental) writes a Nav2 keepout mask from the same
  `--no-go` and `--policy-file` zones the server refuses, and prints the Nav2
  parameters to paste. Nav2's map server on Jazzy and Humble loads the mask. In
  a one-off Gazebo run on Humble, Nav2 planned around a zone but the robot
  stuck at its edge. Two runs on Jazzy with Gazebo Harmonic did not get a robot
  around a zone either (stuck at the edge once, route still crossing once); no
  CI test covers routing with it.

- `apyrobo mcp --audit-log PATH` appends one JSON line for each motion decision
  (time, tool, arguments, decision, enforced speed, policy), synced before the
  server goes on. A move whose `started` line cannot be written is refused, and
  `stop` always runs. A stop after the client went away is logged as
  `client_lost`. `apyrobo mcp config <client> --audit-log PATH` passes the flag
  through; docs/mcp.md describes the format.

- `ros2://` through `uvx`: docs/mcp.md's troubleshooting now explains why a
  sourced ROS 2 environment is not enough on its own — `uvx` runs in an
  isolated environment that `rclpy` reaches through `PYTHONPATH` while the
  apt-installed `numpy` and `transforms3d` do not, and `uv` may pick a Python
  `rclpy` was not built for — and gives the pin that works
  (`uvx --no-managed-python --python 3.12 --with 'numpy<2' --with transforms3d`,
  3.10 on Humble), checked in the `osrf/ros:jazzy-desktop` image.
  `apyrobo mcp config --robot ros2://…` prints the same advice.

- `apyrobo mcp` stops the robot when its client goes away: when stdin closes,
  even during a move, and on `SIGTERM` or `SIGHUP`. A motion request read but
  not started is refused, so moves in input piped in and closed are refused;
  clients must hold stdin open until they have their replies.
  The check waits for pending input, so a stdin that had already closed
  refuses the move every time.

- **Moves that cross a no-go zone are refused, not only moves that end in
  one.** On adapters that drive straight (`mock://`, `gazebo_native://`,
  `mujoco://`, `ros2://` without Nav2 and others without a planner) the
  `SafetyEnforcer` checks the line from the current position to the target
  against static and dynamic zones. `ros2://` with Nav2 picks its own route
  (adapters declare this with `plans_own_path`), so with zones set the adapter
  asks Nav2 for the plan through `ComputePathToPose` before sending the goal,
  and refuses the move if the plan enters a zone or no usable plan comes back.
  This checks the plan, not the drive: the controller or a replan can differ
  from it, so a Nav2 keepout filter stays the stronger layer.
  A robot already inside a zone may leave it. With zones set, a position that
  cannot be read refuses the move. `apyrobo mcp selftest` checks a crossing
  move for each zone, and `--confirm-moves` no longer asks about such a move.
- **Deny by default with allowed areas.** `apyrobo mcp --allow-area
  X_MIN,Y_MIN,X_MAX,Y_MAX` (repeatable) and `allowed_areas` in a policy file:
  with at least one set, a move target outside all of them is refused, and so
  is a route that leaves them, so two separate areas do not let a robot cross
  the space between them. Areas that touch or overlap count as one space, and
  a robot that starts outside every area may still drive in. Unset keeps
  today's behaviour. On `ros2://` with areas set, the adapter asks Nav2 for a
  plan even with no zones and refuses the move if none comes back.
  `apyrobo mcp selftest` tests it (a crossing move too when more than one area
  is set), and `apyrobo mcp config` passes it through.
  `SafetyPolicy` gains `allowed_areas`. Zones given as NaN or infinity are now
  a readable error at start; a NaN zone used to refuse nothing.
- **`apyrobo mcp selftest` warns about what the policy leaves unset**: no
  no-go zones, the built-in speed limits, `--confirm-moves` off. The warnings
  do not change the exit code, and the report says it cannot know what is
  missing from your map.
- **`apyrobo mcp` — MCP server** (`apyrobo/mcp_server.py`, no extra
  dependencies): lets Claude, Cursor or any MCP client inspect, plan and
  drive a robot over stdio, with every motion command passed through the
  `SafetyEnforcer`. Over-limit speeds are clamped and reported (on a Nav2
  drive on `ros2://`, through Nav2's `speed_limit` topic; see Fixed), and
  `rotate` is not available on `ros2://`; targets in a
  no-go zone (`--no-go x_min,y_min,x_max,y_max`) are refused with a readable
  tool error. Defaults to `mock://turtlebot4`. Try it without installing:
  `uvx --from git+https://github.com/apyrobo/Apyrobo apyrobo mcp`. See
  docs/mcp.md.
- **`apyrobo mcp` serves MCP 2026-07-28 clients.** Requests that carry the
  protocol version in `params._meta` are served statelessly
  (`server/discover`, `tools/list`, `tools/call`, no `initialize`), so a
  client on the newest spec no longer gets "method not found". Clients that
  use `initialize` (2025-06-18 and earlier) behave as before. Checked
  against the spec text and the official MCP Python SDK client (see below);
  not yet tried with a desktop host on 2026-07-28.
- **`apyrobo mcp` accepts protocol 2025-11-25 in `initialize`.** Clients
  on that version used to be answered with 2025-06-18; the server now
  agrees on 2025-11-25. Nothing else changed for a tools-only stdio server:
  tool names already follow the new naming guidance, and bad arguments
  already come back as tool errors (`isError`), not protocol errors.
- **`apyrobo mcp` is tested against the official MCP client.**
  `tests/test_mcp_official_client.py` starts the server over stdio with the
  MCP Python SDK client (`mcp>=2.2,<3`, added to the `dev` extra only; core
  dependencies unchanged) and, in both the `initialize` era and the
  stateless 2026-07-28 era, lists the tools, runs a normal move, sees an
  over-limit move clamped and a no-go move refused, and reads them back in
  `safety_report`.
- **`apyrobo mcp --policy-file PATH`** loads a JSON or YAML safety policy
  (`name`, `base`, `max_speed`, `max_angular_speed`, and `no_go_zones` as
  named `{name, x_min, y_min, x_max, y_max}` rectangles or
  `"x_min,y_min,x_max,y_max"` strings), so a map's no-go zones are written
  once instead of repeated as `--no-go` flags. `--max-speed` and `--policy`
  on the command line override the file and `--no-go` zones are added to
  it. A refused move names the zone it hit. A missing file, bad syntax,
  unknown key or wrong value stops the server at start with a readable
  error; nothing falls back silently.
- **`apyrobo mcp config claude-desktop|cursor|claude-code`** prints a
  ready-to-paste client config: the `mcpServers` JSON block (or the
  `claude mcp add` command) with the absolute path of `uvx`, or of the
  installed `apyrobo` (`--launcher apyrobo`), resolved on this machine, and
  where that client's config file lives on this OS. `--robot`, `--policy`,
  `--policy-file` (made absolute), `--max-speed` and `--no-go` pass through
  and are checked first. It only prints; it never touches your config file.
- **`apyrobo mcp --confirm-moves`** asks the user to confirm every motion
  command (`move_to`, `rotate`, `execute_task`) through MCP elicitation,
  showing the target and the clamped speed; declining leaves the robot
  still. Works with clients that support form elicitation, both on
  2026-07-28 and in `initialize` sessions (the server sends
  `elicitation/create` and waits); other clients get motion refused (fail
  closed). Off by default. `apyrobo mcp config … --confirm-moves` passes
  the flag through.
- **MCP safety demo** (`examples/05_mcp_safety_demo.py`): drives the real
  server on `mock://turtlebot4` over stdio as a client would (a normal
  move, a clamped move, a refused no-go move, stop, safety report). Its
  output is committed as docs/mcp_demo_transcript.md and a test fails if
  the two drift apart.
- **Learned-policy safety example** (`examples/04_learned_policy_safety.py`):
  a LeRobot-shaped stand-in policy (no torch) run through `PolicyRunner`
  and `SafetyEnforcer` on `mock://`, showing a runaway action clamped and a
  no-go drift refused. Not a real checkpoint yet.
- **`apyrobo mcp config … --ssh user@host`** prints a client config whose
  command is `ssh`, running `apyrobo mcp` on the robot, so a client on a
  laptop drives a robot elsewhere over stdio with the policy enforced on
  the robot. Needs key-based auth. `--ssh-setup PATH` sources a script first
  (a non-interactive ssh shell has not sourced ROS 2). `--policy-file`
  becomes an absolute path on the robot. Losing the link does not stop the
  robot; see docs/mcp.md.
- **`apyrobo mcp config` follows the release.** From 4.2.0 on, the config
  it prints starts `uvx apyrobo mcp` from PyPI (on the robot too, with
  `--ssh`); older versions keep the `uvx --from git+https://…` form, since
  PyPI has no `apyrobo mcp` for them.
- **`apyrobo mcp selftest`** takes the same policy flags as the server and
  shows what they do on `mock://`: a normal move, an over-limit move
  clamped, a move into each no-go zone refused. Exits 0 or 1, and refuses
  any robot other than `mock://`.
- **Example safety policies** in `examples/policies/` (warehouse aisle, lab
  bench, home with stairs), commented field by field, to copy for
  `--policy-file`. A test loads each one and checks a clamped and a refused
  move.
- `scripts/release_check.py`: builds the sdist and wheel, runs `twine check`,
  checks versions, the changelog section and the `mcp-name` marker, then
  installs the wheel in a fresh venv and drives `apyrobo mcp` over stdio.
  It never bumps, tags or uploads. See docs/RELEASING.md.
- docs/mcp.md: a table comparing `apyrobo mcp` with ROS-MCP Server, Nav2 MCP
  Server and armguard-mcp.
- **`vda5050://` — VDA 5050 master-control adapter** (`apyrobo/core/vda5050_adapter.py`,
  `pip install 'apyrobo[vda5050]'`): drive any VDA 5050-compliant AMR over
  MQTT — publishes `order`/`instantActions`, consumes
  `state`/`connection`/`factsheet`; blocking `move()` with order tracking,
  never-raising `stop()` via HARD `cancelOrder`, factsheet-derived
  capabilities. APYROBO's first non-ROS base. Verified against an
  in-process simulated AGV and the full adapter conformance suite;
  physical-fleet validation is tracked as the roadmap Arc 1 gate.
  It also detects an AGV speaking another VDA 5050 major (e.g. 3.x) and
  fails with a clear error instead of timing out.
- **Policy-backed skills** (`apyrobo/skills/policy.py`, `run_policy`
  builtin): run a learned policy (VLA / LeRobot / anything with
  `select_action(obs)`) as a skill-graph node — per-tick step bound
  (`max_step_m`) contains runaway policies, episodes fail closed with a
  guaranteed `robot.stop()`, and passing a `SafetyEnforcer` applies speed
  clamps/collision zones/audit to every action. Core stays torch-free.
  See docs/policy_skills.md.
- `docs/positioning.md` — market research: personas, landscape, bases
  beyond ROS 2, and the two user-acquisition wedges now on the roadmap.
- `server.json` — metadata for the official MCP Registry
  (`io.github.apyrobo/apyrobo`: the PyPI package run as `uvx apyrobo mcp`
  over stdio, with `--robot`, `--policy`, `--policy-file`, `--max-speed`
  and `--no-go` as arguments), plus the `mcp-name` marker in README.md that
  the registry uses to verify PyPI ownership. Not published to the registry
  yet; that needs a PyPI release. A test keeps its version equal to
  pyproject's and its flags real.
- docs/mcp.md: a Troubleshooting section (client can't find `uvx`, tools
  missing in Claude Desktop, slow first start, where logs go, `ros2://`
  without a sourced ROS 2 or on the wrong `ROS_DOMAIN_ID`), and
  `--policy-file` in the options table.
- `gz-jazzy-nav` Compose profile: the Nav2 end-to-end test
  (`tests/integration/test_gazebo_nav2_e2e.py`, unchanged) against
  ROS 2 Jazzy + Gazebo Harmonic in one command (`docker/docker-compose.yml`,
  docs/gz_sim_port.md). Not run in CI yet.
- docs/mcp.md: per-client tool-call limits as users report them (November
  2026), in place of advice to raise a timeout that Claude Desktop does not
  offer, and a note that a client's stop button is unproven until you see
  `cancelled` in the audit log.
- `docs/first-real-robot.md`: the path from `mock://` to a real robot, in order,
  and what APYROBO does not protect against. It says `ros2://` needs no rosbridge
  and how to set `ROS_DOMAIN_ID` over `--ssh`.
- The README shows the MCP safety demo as an animated terminal SVG, drawn by
  `scripts/make_safety_demo_svg.py` from the demo's real output; a test fails
  if the committed file no longer matches a fresh run.

### Fixed
- `SafetyEnforcer.move` now refuses a move when a detected person or
  obstacle has no readable position. A person at (NaN, 2) next to the target
  let the move through, because every distance comparison with NaN is False,
  and an obstacle with a negative radius blocked nothing. The move is now
  refused with `human_position_unreadable` (a person with a non-finite x or
  y) or `dynamic_obstacle_unreadable` (a non-finite x, y or radius, or a
  radius below 0). [Refusal codes](docs/mcp.md#refusal-codes).
- Two `apyrobo mcp` servers on one ROS 2 robot are now refused however the
  `ros2://` name is written: the robot lock for `ros2://` is keyed on
  `ROS_DOMAIN_ID` (unset or empty is 0), because the adapter drives
  `/cmd_vel` and `navigate_to_pose` whatever the name says. Before,
  `ros2://turtlebot4` and `ros2://tb4` each took their own lock and both
  drove the robot.
- `apyrobo mcp keepout` now exits with its one-line pixel-limit error when a
  zone span or `--resolution` makes the mask size overflow (for example
  `--no-go=-1e308,0,1e308,1` or `--resolution 1e-320`). It used to print an
  `OverflowError` traceback; no mask was written either way.
- A safety rule parsed by the `NLPolicyParser` LLM fallback is now kept as a
  checked rule only when it carries the value the check reads:
  `max_speed_ms` for a `speed_limit` and `min_battery_pct` for a
  `battery_reserve` as a finite number, `zone_name` for a `no_go_zone` as a
  non-empty string. A reply such as `{"max_speed": 0.5}` or NaN used to pass
  every action, and a string limit made `check_compliance` raise
  `TypeError`. Such rules are now stored as `custom` (not checked) with a
  warning.
- `mqtt://` and `http://` no longer report a robot that is not there. Neither
  adapter has a network client, yet `connect()` said connected and `move()`
  reported arriving, so `apyrobo connect` and `apyrobo conformance` passed
  with nothing on the other end. Both are now offline stubs that raise
  `ConnectionError` on `connect()` and every command unless made with
  `offline=True` (tests); the README adapter table says so.
- `apyrobo voice --listen --max-turns N` (and `voice_loop(max_turns=N)`) now
  ends after N listens even when nothing is heard. An empty transcription
  (silence, Whisper returning "") did not count as a turn, so the loop kept
  listening forever. A listen that hears nothing now counts toward
  `max_turns` and adds no turn record.
- `apyrobo mcp audit verify` no longer loses a move that crashed. A later
  `move_to` that was declined or refused before it started closed the open
  `started` line, so after a crash and restart on the same `--audit-log` the
  unfinished move was not reported. The server now marks calls turned away
  before they start with `not_started: true`, and verify closes an open move
  only with a later line for the same tool and arguments that is neither
  declined nor `not_started`. Old logs still verify.
- `SkillWatchdog` no longer accepts a timeout its timer cannot wait. With
  infinity or a huge number of seconds the timer thread failed with
  `OverflowError`, so the recovery stop never ran and `arm()` said nothing;
  NaN and negative values fired at once. The constructor's
  `default_timeout` and `set_timeout()` now raise `ValueError` naming the
  value unless it is a number above 0 and at most `threading.TIMEOUT_MAX`.
- `Robot.rotate` no longer reports a turn that did not happen. On adapters
  that cannot turn in place (`ros2://`, `vda5050://`) it only logged a
  warning and returned, so the `rotate` and `scan_area` skills reported
  success while the heading never changed. It now raises
  `NotImplementedError` naming the adapter and sends nothing; use `move`
  instead, the robot turns as it drives. `Robot.can_rotate_in_place()` tells
  you beforehand.
- `mujoco://` `move()` and `rotate()` no longer report an arrival that did
  not happen. A blocking move that reached its sim-time deadline short of the
  goal only logged a warning and returned, and `rotate()` returned silently,
  so `navigate_to` reported success and a following pick ran where the robot
  was. A move or rotation now raises `TimeoutError` when the deadline passes
  without arrival, `RuntimeError` when `stop()` ends it and `ConnectionError`
  when `disconnect()` does; each message says where the robot is.
- `isaac_sim://` no longer pretends when Isaac Sim is not there. With no
  Isaac SDK and nothing answering the REST API, `connect()` used to report
  connected in "offline stub mode", so moves recorded the target as the
  position and grippers answered True while nothing was sent. `connect()` now
  raises `ConnectionError` with what to check; a move or rotation with nowhere
  to go, or a REST move that gets no answer, raises `ConnectionError`; and
  grippers return False. The stub needs an explicit `offline=True`. The host
  and port in `isaac_sim://scene?host=HOST&port=PORT` are now used (they were
  ignored), and an unknown or bad setting there is refused.
- `unitree://` `stop()` no longer reports a stop that did not go out. With
  no connection (never connected, or after `disconnect()`) it only logged
  "stopped", and a `StopMove()` that failed was swallowed with a warning, so
  `Robot.stop()`, the MCP `stop` tool and the safety escalation believed the
  robot had stopped. `stop()` now raises `ConnectionError` saying the stop was
  not sent and to use the robot's remote or emergency stop. `stand`,
  `sit_down`, `wave_hand` and the H1 grippers return False without a
  connection instead of True. Checked against a fake SDK client; not run on a
  Unitree robot.
- `apyrobo mcp --confirm-moves` no longer lets a `move_to` run unasked when
  its route could not be checked. With no-go zones or allowed areas set, a
  position or planner read that failed for a moment skipped the question,
  and the move then ran if the next read worked. It is now refused at once
  with the reason (`path_unchecked`), and nothing moves.
- The safety watchdog no longer switches itself off after one NaN position
  read. If odometry was not in yet when a move started, the NaN became the
  closest approach to the target, every later comparison with it was False,
  and a robot that then drifted 45 m off its goal was never stopped. A
  reading that is not two finite numbers is now skipped like a failed read,
  and the next finite one is checked as usual.
- `apyrobo.nav2.Nav2Adapter` no longer pretends after a failed connect. With
  rclpy installed, a `connect()` that fails (no node, wrong `ROS_DOMAIN_ID`,
  Nav2 not running) used to switch to stub mode, so every `navigate_to()`
  answered `success=True` with "stub navigation complete" while the robot
  stayed put. It now raises `ConnectionError` with the reason and what to
  check, and `navigate_to()` returns `success=False` with that reason. The
  stub when rclpy is not installed is unchanged.
- `apyrobo.moveit.MoveItAdapter` no longer pretends after a failed connect
  either. With rclpy installed, a `connect()` that fails (no node, wrong
  `ROS_DOMAIN_ID`, `move_group` not running) used to switch to stub mode, so
  planning, motion and gripper calls answered `success=True` while the arm
  stayed put. It now raises `ConnectionError` with the reason and what to
  check, and those calls return `success=False` with that reason. The stub
  when rclpy is not installed is unchanged.
- `docs/quickstart_5min.md` says what Step 3 does on PyPI 4.0.0: litellm
  refuses `claude-sonnet-5-5` and `gpt-6-luna` there (4.0.0 sends a
  temperature they do not accept), and a task the rule planner does not read
  is reported `completed`. The page's failure paragraph is about the repo
  install.
- On the Jazzy Gazebo profile (`gz-jazzy-nav`), Nav2's collision_monitor
  stopped the robot about 100 times on one short round trip: TurtleBot3's
  `burger.yaml` gives the scan a 0.2 s timeout, the period of its 5 Hz lidar.
  `tests/integration/gz_nav_boot.sh` now sets it to 1.0 s (Nav2's default);
  in three runs the robot was stopped none and arrived each time.
- `docs/first-real-robot.md` step 7 now says what a clock mismatch looks like:
  collision_monitor compares each scan's stamp with its own clock, so a node off
  sim time, or a lidar computer out of sync, makes every scan stale and the
  robot stops on every command.
- `llms.txt` now says `apyrobo mcp` can plan with an LLM: `--provider claude`
  or `--provider llm`, `--model`, and the `apyrobo[llm]` extra it needs.
- docs/mcp.md no longer says a keepout mask from `apyrobo mcp keepout` makes
  Nav2 drive around a zone. In ten simulated runs it kept the robot out but got
  it around only once, so the section now presents it as a second fence and
  says to rely on APYROBO's own zone checks for the limit.
- `apyrobo mcp`'s `robot_status` said `"state": "disconnected"` for a
  `ros2://` robot whose odometry was live and that `move_to` drove. The
  ROS 2 adapter now reports connected once its node is on the ROS graph,
  and disconnected after `disconnect()`. `connect()` still starts the
  odometry health monitor, which `apyrobo mcp` does not start.
- `apyrobo mcp` could not plan with Claude: `--provider llm` always used
  OpenAI's default model, there was no `--model`, and `--provider claude`
  was refused as unknown. It now takes the aliases `apyrobo plan` takes
  (`claude` or `anthropic` plans with the Anthropic default model) and
  `--model`, which `apyrobo mcp config` carries into the server line;
  `--model` with the rule planner stops the start and says to add
  `--provider llm`. The model-not-found message now names `apyrobo mcp`.
- On `ros2://` with Nav2, a move to a point within 0.25 m of the robot
  (which Nav2 counts as reached at once) sent a heading pointing at that
  point, so the robot turned on the spot, often straight back the way it
  came. In the Nav2 sim the next move ahead then never got going ("Failed to
  make progress"). Such a goal now keeps the robot's current heading.
- `apyrobo mcp keepout` printed its two mask servers with no way to tell if
  they came up. On Jazzy the lifecycle manager timed out configuring them, the
  costmaps never got the mask, and Nav2 planned straight through the zone with
  nothing a user would notice. The printed parameters and `docs/mcp.md` now
  say to check both with `ros2 lifecycle get`, and how to bring them up by hand.
- The CPU install steps for `examples/08_lerobot_checkpoint.py` (its
  docstring, its missing-LeRobot hint and `docs/policy_skills.md`) installed
  the newest CPU torch, 2.16, which lerobot 0.7 does not accept, so the next
  step swapped it for the CUDA build from PyPI (about 3 GB more on a machine
  with no GPU). The first step now asks for `"torch<2.16" "torchvision<0.30"`.
- An LLM planner whose model the provider does not know (a retired or
  misspelled name, which Anthropic and OpenAI answer with a 404) fell back to
  the rule planner with only the provider's JSON as the reason. The reason now
  reads "model <name> was not found by its provider: it may be retired or
  misspelled; choose another with --model (apyrobo plan and execute) or
  Agent(model=...)", for `apyrobo plan`, `apyrobo execute`, `Agent`,
  `stream_plan()`, `ToolCallingProvider` and `ToolCallingAgent`.
- `apyrobo pkg install ./my-robot` on a package made by `apyrobo init` failed
  with "No skill-package.json found". It now says the folder is a Python
  package and to install it with `pip install -e ./my-robot`, after which
  `apyrobo skills` lists it. An empty `apyrobo pkg list` says the same.
- The error for `ros2://` without ROS 2 no longer offers `gazebo://` "for sim":
  `gazebo://` is a mock that does not connect to Gazebo. It now says so and
  points at the Simulated Nav2 in Gazebo Docker profile in
  `docs/QUICKSTART.md`, whose demo container drives the robot over `ros2://`.
- `apyrobo discover` and `apyrobo connect` accept `--robot URI`, like
  `execute`, `plan`, `test-skill` and `mcp`; `apyrobo connect --robot mock://a`
  used to fail with "unrecognized arguments: --robot". The positional URI
  still works; giving two different URIs is refused.
- `Robot.move` refuses a target that is NaN, infinite, `None`, a bool or not
  a number with a `ValueError` naming the axis, before any adapter is called.
  It used to pass the value through: `mock://` then reported its position as
  `(nan, 0.0)`, and `ros2://` built a Nav2 goal from it.
- `Robot.rotate` refuses an `angle_rad` that is NaN, infinite, `None`, a bool
  or not a number, and a `speed` that is NaN, infinite, a bool or not a
  number (`None` still means the adapter's default), with a `ValueError`
  naming the argument, before any adapter is called. It used to pass them
  through: `mock://` then reported its heading as `nan`.
- `apyrobo mcp audit verify` says "1 line, chain intact" and "1 line has no
  prev ..., so it was not checked" instead of "1 lines". Output only; exit
  codes and the chain check are unchanged.
- CLI summaries say "1 skill", "1 warning" and "1 failure":
  `apyrobo plan` printed "Plan: 1 skills", `apyrobo doctor` "1 warnings",
  `apyrobo connect --verify` "1 failures" and `apyrobo pkg list`
  "(1 skills)". Output only; exit codes and `--json` are unchanged.
- The SAFETY log line for a move refused by a no-go zone names the zone in
  words, "(x 2 to 4, y 2 to 4)", as the refusal already did, instead of as a
  Python dict; so does the "Added collision zone" info line. Log text only;
  the refusal, the violation record and the audit log are unchanged.
- `apyrobo policy add ""` (or only spaces) is refused with a one-line error
  and exit code 2, and nothing is stored. It used to store a policy with no
  rule that every `apyrobo policy check` reported as not checked. Non-blank
  rules are unchanged.
- The `waypoint_tour` and `patrol_route` skills refuse a route with no
  waypoints, a waypoint without `x` or `y`, a coordinate that is not a finite
  number, or `loops` below 1, with an error naming the waypoint, before the
  robot moves. A waypoint written as `{"x": 3}` used to drive to (3, 0), and an
  empty route reported success without moving. Valid routes drive as before.
- The `speak` skill with no or blank `text` and the `run_policy` skill with no
  `policy` raise an error naming the missing parameter. They used to return a
  bare `False`, so `apyrobo test-skill` and the executor's failure reason only
  said "returned False". Calls with those parameters are unchanged.
- `scan_area` refuses a `full_rotations` that is not a whole number of at
  least 1, and `scan_area` and `dock_to_charger` refuse a `rotation_speed`,
  `dock_x` or `dock_y` that is not a finite number, with an error naming the
  parameter, before the robot moves. `full_rotations: 0` used to report a
  finished scan without turning, 2.7 became 2, and `dock_x: true` became 1.0.
  A missing value keeps its default, so valid calls behave as before.
- `apyrobo test-skill` refuses `--params` that is valid JSON but not an
  object (`[1, 2]`, `"x"`, `3`, `true`, `null`) and a `--repeat` below 1,
  with exit 1 and a one-line message, before anything runs. The first used to
  crash with a Python traceback; the second ran nothing, printed
  "Passed: 0/0" and exited 0.
- The `navigate_to` and `rotate` skills refuse a `speed` that is a bool, not
  a number, NaN or infinite, with an error naming the skill and `speed`,
  before the robot moves. `speed: true` used to drive at 1.0 and a word like
  `"fast"` raised a bare `float()` error. A missing or null speed still means
  the adapter's default; numbers behave as before.
- `apyrobo mcp --policy my_policy.yaml` (and the `selftest` and `config`
  sub-commands) said only "invalid choice ... (choose from 'default',
  'strict')". The error now ends with "; to load a policy file, use
  --policy-file my_policy.yaml". Exit code 2 as before.
- `apyrobo <command>` with an option that command does not take (`apyrobo
  execute "go to (3, 3)" --robot mock://tb --simulate`) printed the top-level
  usage and "apyrobo: error: unrecognized arguments: --simulate". The error
  now comes from the command typed, with its usage, and adds "(--simulate is
  an option of apyrobo plan)" when another command takes it, or "(did you
  mean --provider?)" for a close option (`--provder`). Exit code 2 as before.
- `apyrobo mcp`: a `tools/call` with no tool name answered "Unknown tool:
  None", and a wrong name like `move` gave no hint. A missing name now says
  it is missing, an unknown name suggests a close one ("did you mean
  'move_to'?"), and both list the server's tools. Still a -32602 error;
  nothing runs.
- `apyrobo mcp`: `move_to(place="dock 3", x=null, y=null)`, which models
  send when they fill every field of the tool schema, was refused with
  "Send either place or x and y, not both". A null x or y now counts as
  not sent, so the robot drives to the named place.
- A mistyped option on `apyrobo mcp` (or on `apyrobo` itself) blamed its
  value: `apyrobo mcp --max-sped 0.3` failed with "invalid choice: '0.3'
  (choose from 'config', 'selftest', ...)". The error now names the option
  and the closest real one: "unrecognized argument: --max-sped (did you mean
  --max-speed?)". Exit code stays 2.
- `examples/demo_full.py` ended with "Safety: No interventions needed ✓"
  right under the task its policy refused, which read as if the safety layer
  had done nothing. The line now says what it counts: "Safety interventions
  (speed clamps, timeouts): none"; the refusal stays on the violations line.
- `move_to` on `ros2://` took Nav2's "succeeded" as arrival, but Nav2's goal
  check can pass while the robot is stuck short of the goal, so an agent was
  told it had arrived. After a Nav2 success the adapter now reads the robot's
  map-frame pose from tf, and the `move_to` and `execute_task` replies carry it
  as `arrival` with its distance from the goal; `arrival_note` says when it is
  more than 0.25 m away or cannot be read. The move still counts as done.
- `docs/mcp.md` did not say where the 0.25 m arrival tolerance comes from. It
  now says it is Nav2's default `xy_goal_tolerance` for the SimpleGoalChecker,
  that APYROBO does not read the robot's own tuning (a looser or tighter robot
  sees the note differently), and that arrival checks position, not heading.
- The adapter concept page (`docs/concepts/adapter_pattern.md`) left
  `vda5050://`, `mujoco://` and `gazebo_native://` out of its Available
  adapters table, though the README leads with VDA 5050 AGVs. The table now
  lists every registered scheme, and a test fails when a new one is missing
  or a named class is not the one registered.
- `docs/skill_authoring.md` listed 6 of the 8 built-in skills (no `speak`
  or `run_policy`), said `place_object` opens the gripper "at position"
  when it places at the current one, and its Check Types table left out
  `sensor` conditions. Both tables now match the code, and a test ties them
  to `BUILTIN_SKILLS` and the executor.
- `CONTRIBUTING.md` said the project was "building privately" until the
  repository went public, and its Good First Issues and Help Wanted tables
  offered work that has already shipped (the MuJoCo, Piper voice and MoveIt
  adapters, the Kubernetes template, the migration guide). It now points to
  the open work in `ROADMAP.md` ("Where to start contributing"): registry
  seeding (help wanted) and adapters for hardware you own.
- `docs/TURTLEBOT4.md` "Customising the monitor" built a `ConnectionHealth`
  next to a `ros2://` adapter started with `auto_health=False`. The adapter
  feeds `/odom` only to its own monitor, so that one reported a healthy robot
  lost after `timeout_seconds` and kept calling `connect()`. The `ros2://`
  adapter now takes `health_options` (`timeout_seconds`, `backoff_base`,
  `backoff_max`, `max_retries`; any other key raises `ValueError`) for the
  monitor `connect()` builds, and the guide uses that.
- `docs/api_reference.md` left four `SafetyPolicy` parameters out of its
  table, among them `allowed_areas` and `watchdog_interval`, which the
  `check_zones_during_move` row already relied on. The table now lists every
  parameter with its default, and the built-in skills list adds `speak` and
  `run_policy`.
- `docs/adapter_authoring.md` said the workflow `apyrobo init --adapter`
  generates "runs exactly this" (the local pytest and conformance commands).
  It installs apyrobo from PyPI, where the release it needs is not out yet,
  so on a fresh runner it stops at the install step. Step 4 now lists the
  workflow's real steps and the GitHub install line to add until then.
- `docs/gz_sim_port.md` pointed at `ros2_bridge.py` by line number (108 and
  323); both had drifted to unrelated code. It now names the function and
  the publisher instead.
- `docs/concepts/nl_safety_policies.md` said natural-language safety policies
  "integrate naturally with dispatch". `TaskBus.dispatch()` does not read the
  policy store; the page now says so and links the example that checks a
  task before dispatching it.
- `TaskBus.dispatch()` counted only the tasks waiting in an agent's queue,
  not the one it was planning, so a busy agent looked idle and concurrent
  dispatches piled onto the first agent. `queue_depth` now counts both.
  `docs/concepts/multi_agent_coordination.md` no longer says the bus shares
  work "round-robin": tasks dispatched one after another all go to the first
  agent, and only concurrent dispatches spread. The `dispatch()` docstring
  said only agents with the required capability are eligible; it falls back
  to any agent, and now says so.
- The Claude Desktop bundle no longer packs Python bytecode. After a test
  run, `npx @anthropic-ai/mcpb pack packaging/mcpb` also packed
  `src/__pycache__/server.cpython-3XX.pyc`; `packaging/mcpb/.mcpbignore` now
  leaves it out.
- The observability example in `docs/video_tutorial.md` showed three metrics
  that do not exist (`apyrobo_skills_total`, `apyrobo_skill_duration_ms`,
  `apyrobo_skill_failures_total`) and ran no task, so it printed no skill
  metrics. It now runs three tasks on `mock://` and shows lines the collector
  really prints; a test checks each one.
- `docs/pilot_reference_stack.md` no longer says the `strict` safety preset
  is on by default with an explicit opt-out. The pilot demo drives the robot
  with no `SafetyEnforcer`, and an unnamed policy is `default` (1.5 m/s); the
  page now says so and shows the one line that adds `strict`. Its base image,
  TurtleBot4 simulator and file references are corrected to match
  `docker/Dockerfile.gazebo` and the repo.
- `docker/.env.example`, the file the deployment guide has you copy first,
  no longer says `APYROBO_REDIS_URL` gives shared state persistence with an
  in-process SQLite fallback. The REST gateway reads only `APYROBO_API_KEY`;
  the file now says the other variables are not read yet, and so do the
  Redis comment in `docker/docker-compose.yml` and `k8s/secret.yaml`.
- `apyrobo conformance --strict` says why it exits 1 when the report reads
  `Result: CONFORMANT`: a line on stderr names the SHOULD-level warnings it
  counted as failures. Before, `mock://` printed CONFORMANT and then failed
  the job with no reason given. `--json` output on stdout is unchanged.
- `examples/workflows/charging_cycle.py` reads the robot's battery level when
  its adapter reports `battery_pct`, and marks every simulated reading
  "(simulated)". Before, it always used a made-up level that starts at 18%,
  so the documented `--robot ros2://turtlebot4 --threshold 20` run drove a
  real robot to its dock whatever its battery. `ros2://` reports no battery
  yet, so there the level stays simulated and the script says so.
- `apyrobo tutorial` no longer says "Tutorial complete!" when it stopped
  early. Quitting with `q` or Ctrl+C now ends on the exit line alone, and with
  no input to read (stdin piped or closed) it says which step it stopped at
  and to run `apyrobo tutorial --non-interactive` to see every step; before,
  it stopped silently after step 1 and still printed "Tutorial complete!".
- The usage example in `apyrobo.skills.policy`'s docstring (what
  `help()` shows) runs as written: its success test read
  `obs["distance_to_goal"]`, which the default observation does not have, so
  a copied example stopped on the first tick with `KeyError`. It now reads
  `obs["x"]`, names `mock://base1` instead of an arm, lists the default
  observation keys, and its status line matches docs/policy_skills.md.
- `apyrobo plan` and `apyrobo execute` take `--model`, so the CLI can plan
  with any LLM, for example `--provider llm --model claude-sonnet-5-5` with
  only an Anthropic key; before, it always planned with OpenAI's default model
  unless a `--profile` chose another. `--model` wins over `--profile`.
- A failed LLM call no longer prints litellm's own "Give Feedback / Get Help"
  and "LiteLLM.Info" banner (three times for one `apyrobo execute` with a
  wrong key), so APYROBO's one-line warning is what you read. The banner
  still shows with `apyrobo -v` or when `LITELLM_LOG` is set.
- OpenAI voice (`--adapter openai`) names `gpt-transcribe` as the replacement
  for `whisper-1`, which OpenAI shuts down on 26 February 2027: set
  `APYROBO_OPENAI_STT_MODEL=gpt-transcribe`. The speaking error no longer
  suggests an OpenAI speech model after 6 January 2027 and points to piper or
  mock instead. The default stays `whisper-1`.
- The LLM tool loop works on Claude models that always think (Sonnet 5.6): it
  sends their thinking back with each tool call, as Anthropic requires.
  Before, each assistant turn went back as text and tool calls only, so the
  next request carried a bare `tool_use`.
- `apyrobo listen --model` sets only the speech model (the Whisper size or a
  Piper model path), as its help says. Before, it was also passed to the
  planner, so `apyrobo listen --provider claude --model small` planned with an
  LLM called "small", failed and fell back to the rule planner.
- A delivery plan no longer shows its last step putting the object down at
  (0, 0). `place_object` carried `target_x: 0, target_y: 0`, which nothing
  read (it places where the robot is), so `plan_task` for "deliver the
  package to dock 3" listed dock 3 and then (0, 0). The step now has no
  parameters.
- The Claude Desktop bundle now installs an apyrobo that knows named places.
  It was pinned to a commit from before them, so a policy file with `places`
  stopped the bundled server at start ("unknown keys ['places']"), though the
  bundle's manifest says `move_to` takes a place the policy file names.
- The Claude Desktop bundle's `packaging/mcpb/manifest.json` now describes
  the server's eight tools as `apyrobo mcp` does, including that `move_to`
  takes a place the policy file names; a test keeps the manifest's tool list
  and order in step with the server.
- `llms.txt` and the orchestration demo no longer suggest
  `Agent(provider="openai")` or `provider="anthropic"`, which raise
  `Unknown provider`. They now show `Agent(provider="llm",
  model="claude-sonnet-5-5")` with the `apyrobo[llm]` extra and
  `ANTHROPIC_API_KEY`, and `llms.txt` says `move_to` takes a place name when
  the policy file names places.
- An LLM agent asked with `urgency` (`agent.execute(task, robot,
  urgency="high")`) now falls back to the rule planner when the LLM fails, as
  it does without `urgency`; it used to end in the LLM's error.
  `LLMProvider.stream_plan()` now yields each step as soon as it is whole; it
  used to yield nothing, because every step has a `parameters` object.
- OpenAI voice (`--adapter openai`, `OpenAIVoiceAdapter`, `SpeechAdapter`)
  says why it fails. OpenAI shuts down every model its speech endpoint takes,
  `tts-1` included, on 6 January 2027, and `whisper-1` on 26 February 2027.
  A failed call used to end in a traceback or in empty audio with a bare
  warning; it now names the error, the model, the shutdown date and the
  offline adapters (piper, whisper), and `apyrobo voice` and `apyrobo listen`
  print it as one error line and exit 1. Both model names can be set with
  `APYROBO_OPENAI_TTS_MODEL` and `APYROBO_OPENAI_STT_MODEL`; the defaults are
  unchanged.
- `Agent(provider="multi_turn")` no longer reports its own question as an LLM
  failure. With nobody to answer it (`plan()`, `apyrobo plan` and `execute`,
  the MCP server), a vague task was logged as "LLM provider failed (Where
  should I go?)" and the refusal said to fix that error, though multi_turn
  plans with the rule planner and no LLM ran. The warning and the refusal now
  name the question and say to put the answer in the task, and the CLI's
  provider table no longer calls multi_turn an LLM.
- docs/quickstart_5min.md, the README and the video script name the API key
  their LLM examples read (`ANTHROPIC_API_KEY` for the Claude model,
  `OPENAI_API_KEY` for the GPT one). Without the key the agent warns and plans
  with the rule planner, so a newcomer saw the rule planner's result and no
  model. The quickstart now also says what that fallback looks like.
- examples/01_hello_robot.py's "swap to a real LLM" comment names what that
  needs (`apyrobo[llm]` and `ANTHROPIC_API_KEY`) and what happens without the
  key: a warning, then the rule planner, so the task completes with no model.
- docs/api_reference.md gives `Agent`'s real default, `provider="auto"`,
  which plans with an LLM whenever `apyrobo[llm]` is installed. It said
  `"rule"`, so `Agent()` with the extra and no API key failed on the key and
  fell back instead of using the rule planner the page promised. The page
  now lists the `"auto"` and `"routed"` providers and the full `plan()`
  signature, and no longer calls itself auto-generated.
- `Agent(provider="routed")` refuses a task the rule planner did not
  recognise when every router tier fails, instead of reporting it completed.
  The router's own rule-based fallback skipped the checks `Agent.plan` makes,
  so "patrol the warehouse" ran a status report and came back `completed`
  with the robot never moving. The refusal names each tier's error. The
  README's provider table and the router's usage example now build the
  router with `InferenceRouter.from_config(...)`; the example's
  `InferenceRouter(config=...)` raised `TypeError`.
- `NLPolicyParser` warns when its LLM fallback fails or replies without
  JSON. With a wrong API key the error was logged only at debug level, and
  the rule came back as an unchecked `custom` policy with no sign why. The
  warning names the error and says the rule is not checked.
- docs/QUICKSTART.md installs `apyrobo[llm]` next to ROS 2, since its Python
  example plans with a Claude model. Without the extra there was no litellm,
  so that example quietly planned with the rule planner. It also names the
  `ANTHROPIC_API_KEY` the example needs.
- `apyrobo mcp --provider llm` says the LLM failed when the rule planner
  refuses a task in its place. With a wrong API key, `plan_task` and
  `execute_task` refused 'scan the warehouse perimeter' with "or start the
  server with --provider llm", which it already was, and the LLM's error was
  only on stderr, where the model never sees it. The refusal now names it.
- A task refused after the LLM planner failed now says why. When the LLM
  failed (a wrong API key, `litellm` missing) and the rule planner did not
  recognise the task, the refusal ended with "use `--provider llm`" (or
  `Agent(provider="llm")`), which the caller had already done, and the LLM's
  error was only in a warning. It now names that error. `Agent.fallback_reason`
  holds it after such a plan.
- `apyrobo execute --profile NAME` plans with that profile's model, as the
  README shows. It ignored the flag and always planned with the default
  model. An unknown profile name in `apyrobo plan` and `apyrobo execute` is now
  an error that lists the profiles, instead of a silent switch to `cpu-only`.
- `apyrobo plan` and `apyrobo execute` say a refused task once. They printed
  the planner's own warnings, one of them twice, before the same message; those
  lines now show only with `-v`. The exit code stays 1, and Python callers of
  `Agent` still get the warning.
- Planning with an LLM works with current Claude and GPT models again. The
  planners sent a temperature that litellm refuses for them, so each plan fell
  back to the rule planner with one warning. They now send none, leave the model
  4096 tokens instead of 1000, and say so when the model answers without any text.
- `stop()`, `cancel()` and `emergency_stop()` on `ros2://` end a running move when
  the robot has no Nav2. The `/cmd_vel` loop kept sending speeds after the zero,
  and the move reported success at the goal. `move()` now raises
  `Ros2NavigationError`, as it does with Nav2.
- `apyrobo mcp` no longer answers `stopped` when the robot has not confirmed the
  stop (`ros2://` and `vda5050://`). It answers `stop_not_confirmed`, says that
  the robot may still be moving, and logs `not_confirmed`.
- The safety enforcer no longer stops a robot for a move that has arrived. The
  move timeout (120 s by default) leaves it alone, and `apyrobo mcp` ends its
  watchdog and drive-time zone check once the call has returned and the robot is
  within 0.5 m of its target, so it does not stop whoever drives the robot next.
  A watchdog stop logs one line instead of a Python traceback.
- A skill with retries no longer sends a move again after the safety enforcer
  stopped it, and `RollbackExecutor` leaves a stopped robot where it is and lists
  the steps it did not undo.
- `SafetyEnforcer.escalate()` asks a person for help when the stop itself fails.
  The stop error used to come out first and no webhook was sent. The webhook now
  carries `stop_error` and `may_still_be_moving`, and the error is raised at once.
- `stop()` on `ros2://` ends every goal on Nav2's NavigateToPose action, also one
  sent from RViz or by a server that has since died; it used to answer "stopped"
  while the robot drove on. `get_health()["stop_pending"]` is true while Nav2 has
  not confirmed it. `cancel()` on `ros2://` ends only this adapter's own goal, so
  an idle `apyrobo mcp` client that leaves does not end someone else's drive.
- The natural-language safety demo drives each task to its own place at the
  speed it checked. It used to drive every task at 0.5 m/s, above its own
  0.3 m/s rule, and it now counts the accuracy it prints.
- The drone survey demo flies its drones. Its tasks were refused, and it
  printed 100% coverage while nothing moved; a sector now counts as covered
  only when its drone got there.
- The rule planner runs a built-in skill only when the task asks for it by
  name ("pick the cup", "place_object"). "drop the object" used to pick, and
  "pick the box at (1, 1)" used to close the gripper without driving there;
  both are refused now.
- A policy file with a key written twice is refused, naming the key. A second
  `no_go_zones:` block used to replace the first without a word, so the zones
  of the first were not enforced.
- `apyrobo mcp selftest` prints `skip`, not `PASS`, for a check the policy
  leaves no room to try, and counts only the checks that ran.
- The rule planner refuses a place given in a unit other than metres ("go to
  (200, 300) cm"). It used to drive to 200 m, 300 m.
- The rule planner refuses a delivery that names its drop-off first ("deliver
  the package to (5, 1) from (1, 1)"). It used to drive it the wrong way round
  and report completed.
- `vda5050://` refuses a move at once while the MQTT broker is away, instead of
  waiting out the order timeout, and a stop that could not go out is logged and
  sent once the broker and the AGV are back. `get_health()` reports both.
- `vda5050://` hears the AGV again after the MQTT broker restarts. It used to
  get no more states, and every later move timed out. A `stop()` that comes in
  just as an order goes out now cancels that order.
- A skill with retries no longer moves the robot again after `stop()` or
  `cancel()`; it ends as failed and says why. This needs a robot wrapped in a
  `SafetyEnforcer`.
- `SafetyEnforcer.escalate()` sends its webhook and waits for a person even when
  the position cannot be read (the position is then null); it used to raise
  after stopping the robot. A move still being checked when it is called is no
  longer sent.
- A `stop()` or `cancel()` that comes in while `SafetyEnforcer` still checks a
  move or turn keeps it from being sent; the robot used to stop and then drive.
  The refusal code is `stopped_before_start`.
- `apyrobo mcp config` for a `vda5050://` or `mujoco://` robot prints a `uvx`
  command that installs the extra the robot needs; the server it printed before
  could not start.
- `apyrobo mcp` connects the robot when it starts, so `vda5050://` can move; it
  failed every move with "not connected". When the broker cannot be reached, the
  server exits with the reason.
- `vda5050://` no longer takes (0, 0) for the position before the AGV has sent
  one: `get_position()` raises and `move()` refuses, also while the AGV reports
  `positionInitialized` as false. An AGV that never reports a position no longer
  moves.
- `SafetyPolicy` raises `ValueError` for limits that could never act, such as
  `min_battery_pct` of NaN or `move_timeout` of infinity; `move_timeout=None`
  means no timeout. The enforcer refuses a move without x or y.
- A battery level of NaN, which ROS 2 drivers send when they cannot measure it,
  no longer reads as 100%: `BatteryMonitor` keeps the last level and warns once.
- `apyrobo mcp` no longer reports a finished move or stop as an error when the
  robot's position cannot be read: `position` is null and `position_note` says
  why. `robot_status` still gives the health and the policy then.
- The LLM planner's telemetry block says when the robot's position may be old: on
  `ros2://` it stays at the last one when odometry stops. Other adapters do not
  tell how old their position is.
- No-go zones work on `isaac://` and `isaac_sim://`: both report their position as
  x, y. `isaac://` always said (0, 0), and `isaac_sim://` added the heading, so
  every move was refused once a zone was set; read the heading from
  `get_orientation()`.
- Rolling back a `navigate_to` whose start position could not be read leaves the
  robot where it is; it used to drive to (0, 0). An undo that failed is listed in
  `not_rolled_back_skills`, not as rolled back.
- `apyrobo dashboard` says that fastapi is missing, before it connects to the
  robot, instead of ending in a traceback. `apyrobo doctor` no longer offers
  `apyrobo registry start` as ready to run without it.
- The LLM planner's telemetry block (`TelemetryContextProvider`) gives the
  robot's battery level and number of errors when the adapter reports them. The
  battery was always left out.
- `apyrobo dashboard` no longer shows a green "No safety events" when nothing
  reports to it: its empty panels say which moves the page does not see. It also
  shows the battery when the adapter reports one; it was always blank.
- `apyrobo listen` and `apyrobo voice --listen` say what to install or check when
  the PortAudio library or a microphone is missing, instead of ending in a
  traceback.
- `Agent` plans a delivery that names only its drop-off ("deliver the package to
  (5, 1)") from where the robot is, as `apyrobo mcp` does. A delivery whose only
  place is, or may be, the pick-up ("pick up the package at (1, 2)") is refused;
  `apyrobo mcp` and the CLI used to pick up where the robot stood and drive to
  it.
- The multi-agent guide, `llms.txt` and the warehouse demo offered
  `bus.broadcast("emergency_stop")` as a way to stop a fleet. It only plans, and
  no robot stops. The guide now has a recipe that calls `stop()` on each robot.
- `examples/08_lerobot_checkpoint.py` says how to install LeRobot when it is
  missing, instead of ending in a traceback.
- One failed position read no longer ends the move watchdog and
  `--check-zones-during-move` for the rest of the move: that check is skipped
  with a warning and the next one runs.
- `stop` on `ros2://` sends zero velocity before it waits for Nav2 to answer
  the cancel (up to 5 s), not only after. While Nav2's controller is still
  publishing, its next command overrides it, so this helps when the controller
  is silent or stuck; it does not replace the cancel.
- `apyrobo mcp --audit-log`: the line of a `stop` call, and of a move that a
  `stop` ended, now has `stop_received`, the UTC time the server read the stop.
  "Measure your stop" in `docs/first-real-robot.md` used that line's `time`,
  which is written only after the move and the stop have returned, so the
  measured braking distance came out too small. If you sized a margin from it,
  measure again. `time` is unchanged, and `apyrobo mcp audit verify` reads old
  and new logs.
- `apyrobo tutorial` runs every code step and prints its output. Steps that
  showed an expected value were skipped, so `robot` was never defined and later
  steps failed silently. Step 4 now wraps the robot in `SafetyEnforcer` and says
  a raw robot moves unchecked.
- The `ros2://` "adapter is unavailable" error no longer says ROS 2 exists only
  inside the Docker container. It says to source
  `/opt/ros/<distro>/setup.bash` first, keeps Docker as another way, and points
  at `docs/mcp.md`.
- `OrchestrationServer.run()` disconnects the robots it discovered from task
  `robot_uri` fields when it stops; their connections and health threads used
  to keep running. A caller's `default_robot` is never disconnected.
- `demos/ts_interop/README.md`: "Run it" installed `apyrobo` from PyPI, whose
  4.0.0 `apyrobo serve` rejects the `--execute` flag the demo spawns, and ran
  repository paths it never said to clone. It now clones the repository and
  installs from the clone first.
- `docs/TURTLEBOT4.md` Path B (mock adapter, no hardware) told readers to
  run `pip install -e .` from the repo root, which fails without a clone. It now
  says `pip install apyrobo`; `inspect_shelf.py` runs on the published package.
- `demos/drone_survey/README.md`: the "To run on real hardware" block ran
  `apyrobo init my-drone --adapter` and `apyrobo conformance` after the page's
  `pip install apyrobo`, which gives 4.0.0 without either command. The block
  now installs from GitHub first and says why; `demo.py` itself still runs on 4.0.0.
- `docs/first-real-robot.md` had no install step, so its first command
  (`apyrobo mcp selftest`) failed with "invalid choice: 'mcp'" after
  `pip install apyrobo` (4.0.0). Step 3 now installs from GitHub on the robot
  into a virtual environment that sees `rclpy`, step 4 activates it, and the
  step 5 ssh setup file activates it too, so the remote shell finds `apyrobo`.
- `server.json`, the MCP Registry listing, now offers `--max-move-seconds`
  and `--audit-log` next to the other safety flags of `apyrobo mcp`.
  `--confirm-moves` is not listed: the registry format has no way to
  describe a flag that takes no value. A test fails if a safety flag is
  neither listed nor explained.
- `unitree://`: `move` and `rotate` sent before `connect()` raise
  `ConnectionError` ("not connected ... the robot did not move") instead of
  returning normally and moving the reported position while nothing reached
  the robot. The `UnitreeAdapter` usage example no longer `await`s the
  synchronous `Robot.discover` and `Robot.move`, and calls `robot.connect()`
  first. Checked against a fake SDK client; not run on a Unitree robot.
- `rotate` has no default angle. A rotate without `angle_rad` (for example
  `{"angle": 1.57}`) turned 0 rad and reported success, so
  `apyrobo test-skill rotate` said it passed. It is now refused before the
  robot turns, naming the missing key; an explicit `{"angle_rad": 0}` still
  works.
- `apyrobo serve --execute`: a line that was not a JSON message object (a
  Python-style `{'task': 'go to (2, 3)'}`, a cut-off line, a JSON list, or a
  non-string `task`) was read as plain task text, as wire-protocol §2.3
  says, and then run on the server's default robot, since its `robot_uri`
  was lost. It is still answered and planned, but no longer executed: its
  `metadata.execution` is `failed` with a reason saying the robot did not
  move. Valid lines run as before.
- `apyrobo skill compose`: `test <skill>` printed only "failed" when a skill
  failed, with no reason (a move into a no-go zone, or a missing `y`, looked
  the same). It now adds a `Why:` line with the reason the executor recorded,
  as `run` already did.
- `apyrobo mcp selftest --max-move-seconds N` failed with "unrecognized
  arguments", although `apyrobo mcp --help` lists the flag and docs/mcp.md
  says selftest takes the server's flags. It is accepted now, on either side
  of `selftest`, and carried to the `Next:` line. A value the server refuses
  at start (0, negative, nan) now fails the selftest with the server's error,
  where it used to pass and only drop the `Next:` line.
- `apyrobo mcp config claude-code` and `codex` with a `ros2://` robot told you
  to wrap the server as `"command": "bash"` with `"args"`, JSON fields their
  `claude mcp add` / `codex mcp add` command line does not have. They now
  print the same command with the server wrapped in
  `bash -c 'source /opt/ros/<distro>/setup.bash && exec ...'`, ready to run
  once `<distro>` is yours. The JSON clients' advice is unchanged.
- `apyrobo config` showed `safety.max_speed` and the robot URI from
  `apyrobo.yaml` (or `APYROBO_CONFIG`) as if they applied, but only Python
  code that loads `ApyroboConfig` reads that file; `apyrobo mcp`, `execute`
  and `plan` use their own flags. It now says so on stderr (stdout stays
  YAML) and names `apyrobo mcp --max-speed` / `apyrobo execute --max-speed`
  with the file's value.
- `apyrobo policy add` printed "Severity: hard" and `--severity` said "'hard'
  blocks", but only `apyrobo policy check` reads the policy store;
  `apyrobo execute` and `apyrobo mcp` do not. It now ends with "Applied to
  motion: no" and, for a speed limit or a no-go zone, the `apyrobo mcp` flag
  that enforces it; `--json` adds `"applied_to_motion": false`.
- `apyrobo mcp config <client> --robot <scheme>://` for a scheme from an
  installed adapter package (`apyrobo init --adapter`) printed a `uvx` command
  whose fresh environment lacks that package, so the server stopped at start
  with "No adapter registered for scheme". It now starts the installed
  `apyrobo` and says why; `--launcher uvx` says to add `--with <package>`.
- docs/mcp.md's server table said Nav2 MCP Server caps back-up speed at
  1.0 m/s; its code refuses a back-up or drive-on-heading request outside
  0.01 to 1.0 m/s rather than slowing it. The Amazing ROS 2 MCP row now says
  its clamp covers `publish_message` only, not `call_service` or
  `send_action_goal`, as docs/comparison.md already did.
- The examples in `help(apyrobo)`, the `Agent` docstring and the CLI usage
  block used "deliver package to room 3", which the default rule planner
  refuses (no coordinates). They now show tasks that run on `mock://`
  ("go to (3, 3)", "deliver from (1, 1) to (5, 1)") and say that free-text
  tasks need `Agent(provider="llm")`. The package docstring, the README
  architecture diagram and the docs/comparison.md Focus row now say safety
  layer between AI agents and robots, as PyPI and `apyrobo --help` do.
- `apyrobo skills` now also lists the skills of installed skill packages (the
  `apyrobo.skills` entry points that `apyrobo test-skill` already loads, as
  scaffolded by `apyrobo init`) under "Installed skill packages:". Before, a
  skill a user had just made and installed ran with `test-skill` but never
  showed up in `apyrobo skills`.
- `apyrobo test-skill --help` used `move_to` as its example, a skill that does
  not exist; it now shows `navigate_to` with the `--params` it needs, and the
  "not found" error lists the skill IDs that do exist.
- `apyrobo tutorial` ends by pointing to
  `apyrobo mcp selftest --max-speed 0.5 --no-go 2,2,4,4`, the first step on
  the MCP path, before the shell, init and doctor lines.
- A robot URI with no name, such as a bare `mock://`, now fails with an
  example to copy (`e.g. mock://turtlebot4 or ros2://turtlebot4`) in
  `apyrobo connect`, `discover`, `execute`, `apyrobo mcp --robot` and
  `Robot.discover`, the same hint `apyrobo mcp config` already gave.
- README Quick Start: the Compute Profiles snippet now runs on the PyPI
  release too (it used `profile.litellm_model`, which 4.0.0 does not have),
  and the Install section says `pip install apyrobo` gives 4.0.0 and how to
  install from GitHub if a line fails there. A new test runs every Quick
  Start python block on a bare install. Also: the demo count says five, the
  test count no longer says 2000+, the comparison link names the robot MCP
  server table, and the try-it block links `examples/07_injected_instruction.py`.
- A skill whose state precondition nobody has set yet (for example
  `robot_idle` on a fresh `SkillExecutor`) still fails, but the error now
  says how to fix it: run a skill that sets it first, or call
  `executor.state.set('robot_idle', True)`. The executor still never assumes
  a state it was not given. docs/skill_authoring.md quotes the new error.
- `Robot.move` refuses a speed of zero, below zero, NaN, infinite or not a
  number with `ValueError` before calling the adapter, for every adapter.
  `gazebo://` and `isaac_sim://` read `speed or default`, so `speed=0`
  drove at the default speed and a negative speed went through; only
  `ros2://` checked. Behaviour change: code that passed `speed=0` to mean
  "default" now gets an error; pass `None` instead.
- README "Connecting to a Robot" told a first-robot user to run
  `docker-compose up apyrobo-api` "which includes ROS 2". From the repo root
  that fails (the compose file is in `docker/`), and `apyrobo-api` is the
  REST gateway on `python:3.10-slim`, with no ROS 2. It now points to
  docs/first-real-robot.md and shows the pilot quickstart's Gazebo + Nav2
  commands; a test checks every README compose line names a real file,
  profile and service.
- `apyrobo serve --execute` listed the step the rule planner refused to
  run (`"count": 1`, "Navigate To") for a task like "navigate to dock",
  while plan-only mode listed none. A refused task now lists no skills in
  both modes, as the README says; `metadata.reason` and
  `execution.error` still say why and nothing moves.
- `apyrobo serve` (and `OrchestrationServer`) answered a task the rule
  planner refuses, such as the README's own example "navigate to dock", with
  `"status": "planned"` and no skills, and the reason went only to the
  server's log. The response now carries it in `metadata.reason` (status
  stays `"planned"` with `"count": 0`, as spec 1.0 allows). The README
  example uses a task that plans and says what a refused one returns.
- docs/concepts/multi_agent_coordination.md "Integration with safety
  policies" checked one task and then dispatched another (`navigate_to`,
  which the rule planner refuses for having no target), so nothing it
  checked was ever sent. The example now runs on its own, checks each task
  against a speed limit and dispatches only the one that passes, and says
  that the check reads task text and does not stop a robot.
- `apyrobo shell`: the banner listed `skills` but the REPL had no such
  name, so typing it raised `NameError`. `skills` now holds the built-in
  skills, and the banner's "Try" lines include running the plan through
  the safety enforcer: `SkillExecutor(robot).execute_graph(graph).status`.
- `llms.txt`, the page AI assistants read about APYROBO, had a Python quick
  start whose task the rule planner refuses ("navigate to point A and pick up
  object"), named `nav2://` and `isaac://host:port` as adapter URIs (there is
  no `nav2` adapter; `isaac://` is the in-memory stand-in) and listed three of
  the seven `apyrobo mcp config` clients. The quick start now picks up the
  object at (5, 3), the URIs are ones that resolve (with the import that
  `unitree://` and `isaac_sim://` need), and all seven clients are named.
  tests/test_llms_txt.py runs the quick start and checks both lists.
- `examples/demo_full.py` built a `SafetyEnforcer` and then ran its agent on
  the raw robot, so no move went through the policy and its closing "No
  violations" held for any task. The agent now drives the enforcer, and a
  second task into the demo's restricted area is refused before the robot
  moves. tests/test_example_demo_full.py runs it as written.
- `examples/01_hello_robot.py` printed "Task: 'navigate to position 3, 5
  and pick up the object'" while it ran "deliver package from position 1, 2
  to position 3, 5". It now prints the task it runs. New
  tests/test_example_hello_robot.py runs examples 01 and 02 as written.
- `apyrobo init <scheme> --adapter` no longer declares `apyrobo>=4.0.0`.
  The scaffold's own tests import `apyrobo.conformance` and its CI runs
  `apyrobo conformance`, neither of which is in 4.0.0, so a fresh
  environment could resolve 4.0.0 and stop at test collection. The
  scaffold now requires at least the apyrobo release that generated it.
- docs/skill_authoring.md: the Step 5 tests now pass as written. Two of
  the three failed because `scan_area`'s `robot_idle` state precondition is
  unset on a fresh executor; the tests set it, and the guide says why and
  quotes the error. A test runs the block under pytest.
- `ROS2Adapter.move` (`ros2://`) raises `ValueError` for a speed of 0,
  below 0, NaN or infinite before anything is sent. Reached through the
  Python API (`Robot.move`, `navigate_to`) with no policy in between, the
  `/cmd_vel` fallback published a negative speed as a reverse drive until the
  navigation timeout, sent NaN as is, and drove at the 0.5 m/s default for 0;
  on Nav2 such a speed lifted the speed limit. `None` still means the default.
  `apyrobo mcp` already refused these before the adapter.
- The adapter that `apyrobo init <scheme> --adapter` generates, and the
  `move()` example in docs/adapter_authoring.md, computed the speed as
  `min(speed or max_speed, max_speed)`: `speed=0` drove at full speed, a
  negative speed passed through unclamped, and NaN came out as NaN. Both now
  drive at the cap when no speed is given, cap a faster one, and raise
  `ValueError` for 0, negative, NaN or infinite speeds. Adapters already
  generated keep the old line; the guide says what to change.
- docs/concepts/nl_safety_policies.md said a `hard` policy blocks execution
  and a `soft` one only warns; `severity` is a stored label, the check
  reports both the same way, and nothing blocks. The page now says so. Its
  runnable example no longer calls an undefined `robot.execute`, and the
  storage example defines what it uses. docs/adapter_authoring.md now says
  `unitree://` needs `import apyrobo.core.unitree_adapter` first.
- `TaskBus.dispatch()` and `broadcast()` reported `success=True` for a task
  the agent refused or planned nothing for (since the rule planner stopped
  guessing targets, any drive with no coordinates), so callers saw a success
  with no skills planned. Such a task now comes back `success=False` with the
  agent's reason in `error`. The warehouse demo (`demos/warehouse_robots`)
  printed "✓ picked" and "✓ delivered" for drives that were refused, and
  credited deliveries to the hauler whichever robot took them; it now gives
  every drive its coordinates, names the robot that took each step and the
  skills planned, and says the bus plans but does not drive the robots.
- `Agent.plan_interactive(task, robot, answer_callback=...)` now calls the
  callback when the provider asks a question. Before, `plan()` treated the
  question as a provider failure and fell back to the rule planner on the
  original task, so the callback was never called. Without a callback it
  plans as `plan()` does. `Agent(provider="multi_turn")` over the rule planner
  now gets the rule planner's checks: a task with no readable target is
  refused (`last_refusal` says why) instead of driving to a placeholder.
- The README's "Use an AI Agent" example now runs as shown on the bare
  install: `agent.execute("pick up the object at (5, 3)", robot)` with the
  rule planner completes 2/2 steps on `mock://`. The old task, "go to 5, 3
  then pick up the object", is refused by the rule planner (it would drop
  the pick-up), so the example failed. The README says why, and its rule
  planner tasks are now checked by the same test as the docs.
- `apyrobo serve --transport websocket` on a port that is already in use now
  exits 1 at once with one line, `Error: cannot listen on ws://0.0.0.0:<port>:
  port <port> is already in use; ...`. It used to log a traceback, wait 10 s
  and end in a second traceback that said only "did not start within 10 s".
- `demos/fleet_view` no longer moves a robot for a task the planner refuses
  or a plan that does not drive: "patrol the perimeter" sent a robot to a
  random point, and "deliver a package to the dock" drove to the dock
  although the rule planner refused it. The refusal now comes back in
  `metadata.execution` (as `apyrobo serve --execute` reports it), the page
  shows it as REFUSED, and the robot stays put. The auto-dispatcher and the
  page's example tasks give zone coordinates the rule planner reads.
- `docker compose -f docker/docker-compose-demo.yml up` (the docker/README.md
  demo): the `apyrobo-demo` orchestration server ran `apyrobo serve` on stdio,
  which exits when stdin closes, so the container exited 0 right after start
  and restart-looped, reinstalling the package each time; the dashboard
  healthcheck called curl, which python:3.12-slim does not have, so it stayed
  "unhealthy". The server now runs `--transport websocket --ws-port 8765
  --execute` on a published port (`node demos/ts_interop/demo.mjs --ws
  ws://localhost:8765` gets a completed task back), the healthcheck uses
  python, and docker/README.md says what each service does. Checked by
  tests/test_docker_demo_compose.py, which runs the compose server command
  with stdin closed and sends it a task.
- docs/api_reference.md "Generating Full API Docs" ran pdoc3 flags
  (`pdoc apyrobo --html --output-dir docs/api/`), which pdoc refuses with
  "unrecognized arguments: --html", and `mkdocs build` with no mkdocs.yml in
  the repo. It now says `pdoc apyrobo -o docs/api/`, which writes the page for
  everything `apyrobo` exports; `docs/api/` is gitignored and a test runs the
  command when pdoc is installed.
- CONTRIBUTING.md's Docker setup ran `docker compose -f
  docker/docker-compose.yml exec apyrobo bash`, which fails with
  `service "apyrobo" is not running`: that file has no `apyrobo` service. It
  now uses `docker/docker-compose.ci.yml`, the image CI builds. It also no
  longer tells contributors to run `ruff format .` (it rewrites hundreds of
  untouched files), says lint and type checks still report errors on `main`,
  and its Discord link points somewhere. A test checks the commands name a
  real compose file and service.
- The benchmark suite (`benchmarks/benchmark_suite.py`) planned
  `navigate_to`, `pick_object` and `navigate_to_A` with the rule planner,
  which reads no target in them, so every "navigate", "patrol" and "fleet"
  run drove the mock robot to a made-up (0, 0) and the JSON reported
  `success_rate` 1.0 without checking anything. Tasks now give coordinates
  (`go to (3, 4)`, `deliver from (1, 1) to (5, 1)`, five distinct patrol
  waypoints), each run checks the robot ended where the task said (and that
  the safety check flags exactly the three violating actions),
  `success_rate` is the share of runs that completed, and the script exits 1
  if any run did not. `benchmarks/README.md` now names the workflow file at
  its real path, `benchmarks/.github/workflows/benchmark.yml`.
- The MuJoCo pick-and-place demo (`demos/mujoco_pickplace/demo.py`) held
  the simulation lock while drawing each frame, so with slow (software)
  rendering the physics thread stalled, `navigate_to_0` timed out after 60 s
  and the demo ended "NOT delivered". It now draws outside the lock and
  delivers. On Linux with no display it stopped with a MuJoCo `FatalError`
  traceback although its README said no display was needed; it now prints
  the `MUJOCO_GL=egl` / `MUJOCO_GL=osmesa` setting to use, and the README
  says so.
- A failed skill graph's `TaskResult.error` now says why, not only which
  skill: `Skill 'go_home' failed: No handler registered for 'go_home'`
  (or the precondition, timeout or exception text) instead of
  `Skill 'go_home' failed`. docs/skill_authoring.md step 4 ended failed
  as written, because its `go_home` skill had no handler; the guide now
  registers one with `@skill_handler` and says every new `skill_id` needs
  one.
- docs/deployment.md promised what the REST gateway does not do: Redis
  shared state (`APYROBO_REDIS_URL`), a SQLite audit database
  (`APYROBO_AUDIT_DB`), `APYROBO_LOG_LEVEL`, a Prometheus `GET /metrics`
  (404) with a Grafana dashboard, and two Kubernetes replicas sharing state.
  The gateway keeps tasks in process memory and reads only
  `APYROBO_API_KEY`, so on the shipped 2-replica deployment a
  `GET /tasks/<id>` that reached the other pod answered 404. The manifest now
  runs 1 replica and the guide says what the gateway does and does not do,
  checked by a test.
- The REST API (`OperationsApiServer`, `POST /tasks`) and agent tasks on a
  `ScheduledTaskRunner` no longer drive to a made-up target: with the rule
  planner, docs/api_reference.md's own example, "deliver package to room 3",
  sent a mock robot to (5, 5) and the task was reported `completed`. Such a
  task is now `failed` with the reason `apyrobo mcp` gives (no target, many
  targets, a dropped step) and nothing moves, as in `apyrobo mcp`, `plan`,
  `execute`, `serve` and `listen`. Tasks with coordinates run as before; an
  LLM-planned agent gets the task unchanged.
- docs/quickstart_5min.md: the first install command was `pip install -e .`,
  which fails outside a clone of the repo; it is now `pip install apyrobo`.
  The LLM snippet now imports `Agent` and says to install `apyrobo[llm]`. A
  new test runs every Python block of the page on `mock://` and checks the
  results it shows.
- docs/mcp.md Options no longer gives `default` as the plain default of
  `--policy`: with no flag, a `--policy-file`'s `base` is used, as
  `apyrobo mcp --help` says. A test now checks the table against the flags
  the server takes.
- docs/mcp.md no longer says a `move_to` with `speed` 0 drives at the
  default speed on the `/cmd_vel` fallback: `apyrobo mcp` refuses a speed of 0
  or less before anything moves, on every robot, and the doc now says so.
- `apyrobo mcp --robot ros2://…` no longer aborts on exit (exit code -6,
  "terminate called without an active exception") after its client goes
  away. The robot was already stopped and the Nav2 goal cancelled; the
  abort came from the ROS 2 executor thread still spinning at interpreter
  exit. The server now stops the executor, joins its thread and shuts
  rclpy down before exiting.
- The rule planner (the default for `apyrobo mcp`, `apyrobo plan` and
  `apyrobo execute`) refuses a task that sets a condition it cannot check,
  such as 'go to (3, 3) if the door is open', 'unless someone is in the way',
  'until you see a wall' or 'wait for a person then go to (3, 3)'. Before, it
  planned the drive alone and the robot drove whether or not the condition
  held. The refusal says to check the condition first and send only the move.
- `apyrobo mcp` `plan_task` said `risk_level: low` next to `can_proceed: false`
  for a plan it refuses (a target in a no-go zone or outside every allowed
  area, a route through a zone, a step the rule planner does not make). A
  refused plan now says `risk_level: high`, and a safety-policy refusal also
  carries `refusal` with the same `code`, `policy` and `violation` that
  `execute_task`'s structured refusal has, so a model can branch on the code
  before anything runs.
- `apyrobo mcp config <client> --policy-file FILE` printed a config (exit 0)
  for a file whose `base` is not a policy (`base: bogus`), so the client got
  a server that refuses to start; `base: ""` quietly meant `default`, and
  `apyrobo mcp keepout` refused the file without naming it. Reading the file
  now refuses an unknown or empty `base` with the file named and the choices,
  in `apyrobo mcp`, `config`, `selftest` and `keepout`, also when `--policy`
  is given.
- `apyrobo mcp selftest` with an empty `--audit-log`, `--policy-file`,
  `--provider` or `--robot` (often an unset shell variable) passed its checks
  without the log check, the file's limits or the planner asked for, and
  `apyrobo mcp keepout` with an empty `--out` wrote the mask into the current
  folder and with an empty `--policy-file` drew it without the file's zones.
  Each now stops with an error that names the flag (exit 1).
- `apyrobo mcp config <client>` with an empty `--policy-file`, `--audit-log`,
  `--robot` or `--provider` (often an unset shell variable, as in
  `--policy-file "$POLICY"`) printed a config without that flag, so the
  server ran with the default limits, no audit log, `mock://` or the rule
  planner, and said nothing. Each now stops with an error that names the flag
  (exit 1).
- `apyrobo mcp config <client> --name ""` silently printed the default name
  `apyrobo`, and a name of spaces (or with a space at either end) went into
  the config as typed. Both now stop with an error that says what to give
  (exit 1).
- `apyrobo mcp config <client> --policy-file DIR` with a folder (or a file
  it cannot read) said `policy file not found`. It now says what
  `apyrobo mcp` itself would say at start, e.g.
  `cannot read policy file DIR: Is a directory`.
- `apyrobo mcp config <client> --ssh ""` printed a config for this machine,
  as if `--ssh` had been left out, and an empty `--ssh-setup` was dropped
  without a word. Both now stop with one line saying what to give.
  `apyrobo mcp config --help` and `apyrobo mcp selftest --help` now describe
  `--robot`, `--policy`, `--policy-file`, `--max-speed`, `--no-go`,
  `--allow-area` and the other server flags, which had no help text.
- `apyrobo mcp keepout --out PATH` with a file as the path (or a folder under
  a file) stopped with a bare `Error: [Errno 17] File exists: '...'`. It now
  names the `--out` folder, the reason and what to give instead.
  `apyrobo mcp keepout --help` now describes `--policy-file` and `--no-go`,
  which had no help text.
- `apyrobo mcp config <client> --robot URI` printed a config for a robot
  the server refuses at start: a URI without `scheme://name` (`turtlebot4`,
  `ros2://`) or a scheme no installed adapter handles (`bogus://bot`), so the
  client showed a dead server. It now stops with the server's own error and
  the available schemes. With `--ssh` only the URI's shape is checked, since
  the robot may have adapters this machine does not. docs/first-real-robot.md
  and the ssh example in docs/mcp.md said `--robot ros2://`, which the server
  refuses; they now give the robot a name (`ros2://myrobot`).
- `apyrobo mcp --audit-log PATH` with a folder that does not exist (or a
  folder as the path) stopped with a bare `Error: [Errno 2] No such file or
  directory: '...'`, often the only line an MCP client shows for a server
  that would not start. It now names the `--audit-log` file, the reason and
  what to give instead.
- `apyrobo mcp config <client> --provider llm` and `apyrobo mcp selftest
  --provider llm` stopped with "unrecognized arguments: --provider" (exit 2),
  although every other server flag works after `config` and `selftest`. Both
  now take `--provider`; given on both sides, the one after the subcommand
  wins, as for the other flags.
- `apyrobo mcp selftest` passed with an unknown `--provider` (a typo such as
  `bogus`), although `apyrobo mcp` with the same flags refuses to start. Both
  now stop with `unknown --provider 'bogus'; choose one of rule, auto, llm,
  tool_calling, multi_turn`, and selftest exits 1.
- `apyrobo mcp --provider llm config <client>` (and `tool_calling`) printed a
  uvx command that installs apyrobo without litellm, so the server refused to
  start inside the client. The uvx source now carries the `llm` extra
  (`apyrobo[llm] @ git+…`, or `apyrobo[llm]` once on PyPI), including over
  `--ssh`; with `--launcher apyrobo` on an install without litellm, config
  stops with the install line. An unknown `--provider` (a typo such as `lmm`)
  is refused with the choices instead of being printed into the config.
- `apyrobo mcp config` with `--launcher apyrobo` (or without `uvx` on
  `PATH`) now points the client at the `apyrobo` it was run from. Run from a
  venv that was not activated, it used to print whichever `apyrobo` came first
  on `PATH`, possibly another version without `apyrobo mcp`, or a bare
  `apyrobo` that GUI clients can't start.
- `apyrobo doctor`'s Docker warning said "Docker not found — ros2://
  integration tests won't run" even when Docker was installed and its daemon
  was down or slow. Each case now says what happened (not installed, `docker
  info` failed with its first error line, or timed out), and the Docker and
  skill-registry warnings both say they are optional and what needs them: the
  simulated Nav2-in-Gazebo setup for Docker, the `registry` and `skill`
  search/publish commands for the registry (with `pip install
  'apyrobo[registry]'` first when uvicorn is missing).
- `apyrobo registry start` no longer prints `Database: ./registry.db`: the
  registry keeps listings in memory and never wrote that file. The start-up
  line and `--help` now say listings are lost when the server stops; `--db`
  is still accepted so old commands run, and is reported as ignored.
- Rule planner: a task that names places by a list of numbers ("deliver
  packages to docks 1, 2, and 3", "go to 1, 2 or 3", "docks 1, 2") is now
  refused with a reason that asks for an `(x, y)` pair. It used to read the
  first two numbers as one target, so through `apyrobo mcp` the robot drove
  to (1, 2).
- `docs/skill_packaging.md`: the `apyrobo skill publish` command it showed
  stopped with an argparse error (exit 2): it passed `--name`, which the
  command does not take, and left out the required `--description`. It also
  called the target a "hosted registry", but `apyrobo skill` talks to a
  registry you start yourself (`apyrobo registry start`, from
  `apyrobo[registry]`, at `http://localhost:8080`). The guide now shows how to
  start one with a token, a publish command that works as written, and that
  `apyrobo skill search` only lists packages. Tested against a local stub
  registry in `tests/test_skill_packaging_doc.py`.
- `demos/mujoco_pickplace/demo.py` on an install without MuJoCo, and
  `demos/nav2_gazebo/demo.py` without ROS 2, stopped with a Python
  traceback. They now print what is missing and how to run them
  (`pip install 'apyrobo[mujoco]'` and ffmpeg for the MuJoCo demo; the
  `gazebo-nav` Docker Compose commands for the Nav2 demo) and exit 1.
- `examples/workflows/patrol_loop.py` and `delivery_run.py` sent the rule
  planner place names it cannot read ("navigate to corridor A",
  "navigate to office 101 and deliver package"): on `mock://` the patrol
  never left the origin and every delivery ended at a made-up (5, 5), and
  both printed success without looking at the result. Each place is now a
  named point in metres (example values to replace with your own map's),
  the tasks are ones `apyrobo mcp` accepts, and a waypoint or delivery that
  does not complete is reported and exits 1.
- `examples/workflows/charging_cycle.py` and `inspection_round.py` did the
  same: "navigate to charging dock", "undock from charging station" and
  "navigate to server room" were not drives to any real place, and the
  inspection report listed every checkpoint's checks as passed without
  looking. The dock, the work spot and each checkpoint (`"at": [x, y]`,
  also in `--config` files) are now points in metres; the report says
  whether each checkpoint was reached, and either script exits 1 when one
  is not.
- `examples/workflows/multi_floor_navigation.py` and `fleet_coordination.py`
  sent "navigate to elevator lobby", "press button for floor 3" and
  "deliver package to office 101", which drove nowhere real, and printed
  arrival or success without checking. The elevator, each floor's
  destination and each fleet stop are now points in metres; the elevator
  ride is a hand-off that is simulated on `mock://` and stops with exit 1
  on any other robot until you wire in your elevator and map loading
  (`--destination` is gone); a stop not reached is reported and exits 1.
- `examples/workflows/shelf_restock.py` sent "navigate to storage depot"
  and "navigate to shelf A1", which drove nowhere real, and both it and
  `pick_and_place.py` printed "complete" without checking a single arm
  step; both always drove a simulated arm, even with `--robot ros2://…`.
  The depot and shelves are now points in metres and each place target a
  named pose; a failed drive or arm step is reported and the script exits
  1; on any robot but `mock://` both stop before moving and exit 1 until
  you wire in your arm.
- `examples/workflows/quality_inspection.py` sent "navigate to inspection
  station" and "place item in pass bin" and never checked an arm step, and
  `voice_commanded_robot.py`'s demo commands ("navigate to the kitchen",
  "return to base") named places the rule planner cannot read, ran without
  the safety policy and always printed success. The inspection station is
  now a point in metres, each part goes to a pass or reject bin pose, a
  failed step stops the run and exits 1 (any robot but `mock://` stops
  before moving until you wire in your arm); the voice example runs each
  command through `voice_loop`, so a command it cannot read is refused with
  the reason, and exits 1 if any command was refused or failed.
- `apyrobo config --file PATH` (and `apyrobo config` with `APYROBO_CONFIG`
  set) showed the default settings with exit 0 when the file was missing,
  so a mistyped path looked like your config; a YAML or TOML syntax error,
  a directory or a file whose top level is not a mapping crashed with a
  traceback. Each is now one `Error:` line naming the file, exit 1.
  `ApyroboConfig.from_file` still returns defaults for a missing file, and
  now raises `ValueError` for a non-mapping top level.
- `apyrobo pkg validate` said a package was valid, and `apyrobo pkg pack`
  built an archive without the skill, when `skill-package.json` listed a
  skill with no `skills/<id>.json`; a `skills/*.json` file the manifest did
  not list was dropped the same way. Both are now errors that name the file,
  so `pkg validate`, `pkg pack` and `pkg install` refuse the package. The
  `pkg init` next steps show how to start a skill file
  (`apyrobo skills --export navigate_to > <dir>/skills/navigate_to.json`)
  and to run `apyrobo pkg validate`.
- `examples/06_mcp_client_sdk.py` on a plain `pip install apyrobo` stopped
  with a `ModuleNotFoundError` traceback for `anyio`. It now says the example
  needs the MCP Python SDK, prints `pip install "mcp>=2.2"`, points to
  `examples/05_mcp_safety_demo.py` (no extra packages) and exits 1.
- `apyrobo registry search` against a registry started with `apyrobo
  registry start` said "No packages found" even when the registry held
  them, and `registry publish` never reported success. The client expected
  wrapped JSON (`{"results": …}`, `{"status": "ok"}`) and sent the publish
  token only in the body; it now reads the server's plain lists, accepts
  `"published"`, and sends the token as a bearer header, which the server
  checks.
- `apyrobo profiles list` was an argparse error (only `show` and `detect`
  existed), and `--json` given before a subcommand (`apyrobo profiles
  --json show cpu-only`, `--json detect`) was silently dropped, printing
  text a script could not parse. `list` now lists the profiles like bare
  `apyrobo profiles`, and `--json` works on either side of the subcommand.
- `apyrobo diagnose` named each environment check in its JSON report by the
  first word of its message ("No", "Skill", "Mock"), dropped the fix hints,
  and wrote the report with no word on screen when `--robot` failed to
  connect. Checks now carry stable names (`python`, `rclpy`, `llm`,
  `docker`, ...) and their hint, and a failed connection is printed on
  stderr as well as recorded in the report.
- `apyrobo doctor` passed the LLM check as soon as an API key was set, even
  on a plain `pip install apyrobo` without litellm, where every LLM plan
  falls back to the rule planner. It now warns that litellm is missing and
  prints `pip install 'apyrobo[llm]'`; with no key it names both steps.
- `apyrobo plan` and `apyrobo execute` with `--provider llm` (or
  `--profile`) on an install without `apyrobo[llm]` printed the same "LLM
  provider failed ... falling back to rule-based" warning two or three
  times, once per planning pass. An agent now warns once per failure reason;
  repeats are logged at debug level, and the `agent.degraded` event is still
  emitted on every fallback.
- `apyrobo listen` (Whisper by default) and `apyrobo voice --listen --adapter
  whisper|openai` crashed with a `ModuleNotFoundError` traceback on a plain
  `pip install apyrobo`, which has no numpy, sounddevice, Whisper or OpenAI
  package; `apyrobo listen --adapter piper` crashed with
  `NotImplementedError`. They now print one error naming the packages to
  install (or that piper only speaks) and a mock command to try instead, and
  exit 1.
- `apyrobo skills` with no flags printed nothing and exited 0, so a new user
  saw no skills; only `apyrobo skills --list` listed them. It now lists the
  built-in skills by default. `--export` with an unknown skill id now says so
  on stderr and names the known skill ids.
- Docs: the rule-planner examples in `docs/TURTLEBOT4.md`,
  `docs/video_tutorial.md`, `docs/quickstart_5min.md` and
  `docs/concepts/index.md` gave tasks whose target the rule planner cannot
  read ("navigate to position 2.5 3.0", "deliver package to dock 3",
  "navigate to point A"). It made one up, (0, 0) or (5, 5), and reported
  completed; on the TurtleBot 4 guide's real robot that meant a drive to the
  map origin. The fleet example's "docks 1, 2, and 3" sent a robot to (1, 2).
  They now name their coordinates, like "deliver from (1, 1) to (5, 1)", and a
  test checks every such example plans the way `apyrobo mcp` accepts.
- `apyrobo discover`, `plan`, `execute`, `listen`, `voice`, `serve` and
  `skill compose`: a bad `--robot` URI (no scheme, `mock://` with no name, an
  unknown scheme) printed a Python traceback. They now print one line,
  `Error: could not connect to '<uri>': <reason>`, and exit 1, like `connect`,
  `test-skill` and `dashboard` already did.
- `apyrobo init <scheme> --adapter`: a quote or backslash in `--description`
  broke the generated `pyproject.toml` and `__init__.py`, and a scheme with a
  `.` or `+` (both accepted as URI schemes) wrote an entry point that did not
  parse or never resolved (`my.bot` landed under a nested `my` table). The
  description and author are now written as proper TOML and Python strings
  and the entry-point key is quoted.
- `apyrobo init <name>`: a name with a space, a dot or a leading digit
  (`apyrobo init "My Robot"`, `123bot`, `arm.v2`) printed "Created" and a
  package whose `pyproject.toml` did not parse or whose `skills.py` did not
  import. Such names are now refused before anything is written, with a
  suggested name. A quote or backslash in `--description` or `--author` no
  longer breaks the generated `pyproject.toml`.
- `apyrobo mcp config`: flags given before `config` (`apyrobo mcp --max-speed
  0.5 --no-go 2,2,4,4 config cursor`) were silently dropped, so the printed
  config started a server without those limits. They now reach the config
  and are checked like the ones after it, as `selftest` and `keepout` already
  did; a flag after `config` wins, and zones from both sides are kept.
- A typo in a zone (`--no-go 1,x,2,2`, `--allow-area`, or a string zone in a
  `--policy-file`) stopped `apyrobo mcp` and its `config`, `selftest` and
  `keepout` commands with a bare `could not convert string to float: 'x'`. The
  error now names the zone, the expected `x_min,y_min,x_max,y_max` format and
  the bad part. A whole number too big for a float in a policy file zone is
  refused with the usual readable error instead of a traceback.
- `unitree://`: `move` and `rotate` with a negative `speed` walked or turned
  the opposite way from the one asked, and a speed below minus the model's cap
  (1.5 m/s on Go2, 1.2 on H1, 1 rad/s for turns) was not capped. The `rotate`
  tool and `SafetyEnforcer` pass a negative turn speed on with its sign. A
  speed is now read as a magnitude: the direction comes from the target or
  `angle_rad`, and the cap holds.
- The rule planner (`apyrobo mcp`'s `plan_task` and `execute_task`, `apyrobo
  plan` and `execute`) refused a task speed in any unit but m/s: 'go to (1, 2)
  at 30 cm/s' or 'at 1 km/h' moved nothing, though `apyrobo policy` reads
  limits in those units. A speed in km/h, mph, cm/s, mm/s, ft/s or m/min is now
  converted to m/s (rounded down, so never faster than asked) and still clamped
  by the policy limit. Other units and wordings ('2 knots', 'max 3 km/h') are
  still refused.
- `apyrobo policy check` read an action's speed in m/s only, so 'drive at 30
  cm/s' against a 0.5 m/s limit was reported as unreadable (a violation) and a
  km/h limit could only be checked against actions written in m/s. A speed in
  km/h, mph, cm/s, mm/s, ft/s or m/min is now converted to m/s (rounded up, so
  never understated) and compared; the violation names the speed as written.
  Other units (knots, in/s, m/h) are still reported as unreadable.
- `apyrobo policy add` stored a speed limit written in another unit or with
  other words as a `custom` rule that `apyrobo policy check` never reports:
  'never exceed 5 km/h', 'max speed 2 mph', 'speed limit 50 cm/s', 'keep speed
  below 0.5 m/s', 'limit speed to 0.5 m/s', 'cap speed at 0.5 m/s', 'never go
  above 0.5 m/s', 'maximum velocity 0.5 m/s', 'slow down to 0.2 m/s near
  people'. A rule's speed in km/h, mph, cm/s, mm/s, ft/s or m/min is now
  stored in m/s (rounded down to six decimals, so never looser) with the
  original kept as `as_written`. Lower bounds ('never go below 0.2 m/s') still
  stay `custom`.
- `apyrobo policy add` stored a no-go rule's whole tail as the zone's name:
  'never enter the kitchen during lunch' became a zone named 'kitchen during
  lunch', 'the kitchen or the lab' one zone named 'kitchen or the lab', and
  'stay out of the server room!' a zone ending in '!', so `apyrobo policy
  check "go to the kitchen"` passed. The zone is now the name alone; a
  condition ('during', 'when', 'while', 'unless', 'without', 'at night', ...)
  is kept as `context`, not checked (the zone is refused at all times, and
  `policy add` says so); several zones joined by 'and', 'or' or commas are each
  checked (`zone_names`).
- `apyrobo policy add` now reads a battery reserve written as 'keep 20%
  battery', 'never go below 20% battery', 'battery must stay above 20%',
  'never let the battery fall below 20%' or 'minimum battery 20%'; only
  'always keep', 'maintain' or 'reserve' was read before, and the rest were
  stored as custom rules that `apyrobo policy check` never reports. The check
  also reads a level written as 'battery 15%' or 'battery at 15%', not only
  '15% battery', and compares the lowest one.
- `apyrobo policy add` now reads a no-go zone written as 'keep out of the lab',
  'stay out of the loading dock', 'don't enter' or 'never go into' the kitchen;
  these were stored as custom rules that `apyrobo policy check` never reports.
- The warehouse demo's next steps suggested `apyrobo policy add "keep 1.5m away
  from humans"`, which is stored as a rule `apyrobo policy check` never reports.
  It now suggests a speed cap near people, and a test checks every demo's
  `policy add` hint parses to a rule `policy check` reads.
- A rule-planned task such as 'go to (1, 1) then wait 5 seconds' or 'go to
  (1, 1) and take a photo' planned the drive alone and reported completed with
  the wait or the photo dropped. `apyrobo mcp`, `plan` and `execute` now refuse
  it with a 'Not planned:' reason that lists what the rule planner makes.
- A rule-planned task such as 'go to (1, 1) and come back' (or 'then return',
  'and back', 'then go home') planned the drive out alone and reported
  completed with the robot left at (1, 1). `apyrobo mcp`, `plan` and `execute`
  now refuse it with a 'Not planned:' reason that says to send each leg as its
  own call with its coordinates.
- A rule-planned task such as 'go to (5, 3) then pick up the object' planned
  the drive alone and reported completed with nothing picked up. `apyrobo
  mcp`, `plan` and `execute` now refuse it with a 'Not planned:' reason that
  says to name the pick-up target ('pick up the box at (5, 3)'). The quickstart
  uses the form that plans both.
- `examples/03_fleet.py` sent 'navigate to dock 1/2/3', which the rule planner
  turned into a drive to (0, 0) reported as completed. Each dock task now names
  where the dock is ('navigate to dock 1 at (1, 0)'), and the example prints
  where each robot ends.
- `apyrobo policy add` now reads upper-bound speed rules such as 'Speed must
  stay below 1 m/s', 'do not exceed 0.8 mps' or 'must not go faster than 0.3
  meters per second' as speed limits, using the same m/s spellings the action
  check reads. They were stored as custom policies that `apyrobo policy check`
  never reported. Lower bounds stay custom.
- `apyrobo tutorial` and the `apyrobo shell` banner suggested planning
  'navigate to the dock', which the rule planner turned into a drive to (0, 0)
  and `apyrobo plan` refuses ("No target"). Both now plan 'go to (2, 1)', and
  the tutorial says the rule planner reads coordinates, not place names.
- `apyrobo listen` no longer prints a rule-planner plan that drops part
  of the heard task: 'go to (3, 3) then go to (-2, 1)' showed a one-step plan to
  (-2, 1), and 'go 2 meters forward' a status report, both exit 0. It now makes
  the same check as `apyrobo plan`: it prints the heard text and the reason, and
  exits 1.
- `apyrobo serve --execute` no longer runs a rule-planner plan that drops part
  of the task: 'go to (3, 3) then go to (-2, 1)' drove only to (-2, 1), and
  'go 2 meters forward' ended execution "completed" with nothing moved. With
  the rule planner it now makes the same checks as `apyrobo mcp`, `plan`,
  `execute` and `voice`: the task is not run and the response's execution is
  "failed" (0 steps) with the reason.
- `apyrobo voice` (and `VoiceAgent`) no longer runs a rule-planner plan that
  drops part of the heard task: 'go to (3, 3) then go to (-2, 1)' drove only to
  (-2, 1), and 'go 2 meters forward' ended "completed" with nothing moved. With
  the rule planner it now makes the same checks as `apyrobo mcp`, `plan` and
  `execute`: the task is not run, the turn's result is "failed" with the
  reason, and the reason is spoken and printed.
- The operations API server (`apyrobo.operations`) no longer reports a
  `POST /tasks` task "completed" when nothing ran: with no agent configured, no
  `robot_id`, or a robot not on the swarm bus, the task now ends "failed" with
  the reason. A task cancelled with `DELETE` stays "cancelled" (it does not
  stop a robot already driving).
- `apyrobo plan` and `apyrobo execute` no longer run a rule-planner plan that
  drops part of the task. A task with two waypoints drove only to the last one,
  and one the planner could not read ('go 2 meters forward') ended in
  "completed" after a status report. With the rule planner, both commands now
  make the same checks as `apyrobo mcp` and exit 1 with the reason; `--force`
  does not override it.
- `gazebo://` is no longer presented as a real robot or a live Gazebo. It is
  `GazeboAdapter`, an in-memory stand-in that never connects to Gazebo. The
  two `examples/` demos, `examples/workflows/patrol_loop.py`,
  `docs/TURTLEBOT4.md` (which called it an alias for `ros2://`) and
  `docs/conformance_results.md` now point at `ros2://` for a real robot or a
  running Gazebo.
- The REST gateway's OpenAPI docs (`/docs`, `/openapi.json`) reported version
  0.4.0; they now report the installed package version.
- The `SafetyEnforcer` odometry watchdog no longer stops a robot that is still
  on its way to a goal more than `watchdog_tolerance` (2 m) away. It measured
  the distance left to the target, so any longer move was halted at the first
  check; it now measures how far the robot has fallen back from the closest it
  has been, and after arrival, its drift off the target.
- The odometry watchdog's timer no longer keeps an enforcer nobody holds alive:
  it held the enforcer strongly and re-armed every `watchdog_interval` until
  `stop()`, `cancel()` or `disconnect()`, so a dropped enforcer kept polling its
  robot on its own timer thread.
- `docs/pilot_quickstart.md` and the Gazebo section of
  `docs/quickstart_5min.md` sent users into
  `docker compose -f docker/docker-compose.yml exec apyrobo bash` (no such
  service) and a tmux/`launch.sh` flow inside it. Both now walk through the
  simulated Nav2 stack CI runs (the `gazebo-nav` profile: start the sim, run
  the demo, run the end-to-end check), and the broken `docs/…` links in
  `quickstart_5min.md` are fixed.
- `apyrobo doctor` no longer tells users without `rclpy` to run
  `docker compose -f docker/docker-compose.yml exec apyrobo bash` (that file
  has no `apyrobo` service, and the `apyrobo-api` image has no ROS 2). The
  hint now says to source ROS 2 and run APYROBO with its Python, and points
  at `docs/first-real-robot.md`.
- `apyrobo policy add` warns on stderr when a rule is stored in a type that
  `apyrobo policy check` does not read (for example "never exceed 30 cm/s" or
  "keep out of the lab", stored as `custom`), and `--json` adds
  `checked: false`. `policy list` marks such rules `[not checked]` and
  `policy check` lists the active rules it skipped (`not_checked` with
  `--json`). Exit codes are unchanged.
- `apyrobo dashboard` escapes robot names, URIs, connection errors, safety
  event details and installed skill descriptions before putting them in its
  pages; before, a `<script>` in any of them ran in the viewer's browser.
- `apyrobo shell` binds `robot` to a `SafetyEnforcer` capped at `--max-speed`
  (default 1.5 m/s; NaN, inf, 0 or a negative value exits 2), like the other
  robot-driving commands, instead of the raw adapter. The unwrapped adapter
  stays available as `raw_robot` and the banner says it has no safety checks.
- `apyrobo tutorial` runs every code step and prints its output; before, steps
  with an expected value were skipped and later steps failed silently. Step 4
  now wraps the robot in a `SafetyEnforcer` before the `SkillExecutor` and says
  that the executor itself checks no limits.
- `SkillGraph.add_skill` raises `ValueError` naming the duplicate `skill_id`
  instead of silently replacing the earlier step, so a graph that added
  `navigate_to` twice no longer runs it once and skips a waypoint.
- `SafetyEnforcer(robot, policy="...")` and `swap_policy("...")` raise
  `ValueError` on a name that is not in `POLICY_REGISTRY` instead of quietly
  running the `default` policy. A misspelt `"Strict"` used to drive at the
  default 1.5 m/s cap instead of strict's 0.5 m/s. Behaviour change: code that
  relied on the fallback must pass `"default"` or a `SafetyPolicy`. A refused
  `swap_policy` keeps the active policy.
- `apyrobo execute`, `apyrobo serve --execute`, `apyrobo voice` (and `VoiceAgent`)
  and `apyrobo skill compose` now drive the robot through the `SafetyEnforcer`.
  Each handed the raw robot to the planner or skill, so "go to (3, 4) at speed 5"
  was sent at 5 m/s and no no-go zone was checked; `execute --max-speed 0.2` built
  an enforcer and then did not use it. Speed is capped at 1.5 m/s, the `default`
  policy's limit, unless set lower; `execute` and `serve` take `--max-speed` and refuse a value
  that is not a finite number above 0 before connecting. A robot that is already a
  `SafetyEnforcer` is used as it is. `apyrobo shell` still gives the raw robot.
- `SafetyEnforcer.rotate` without a speed now turns at the policy's
  `max_angular_speed`. It passed no speed on, so the robot turned at its own
  default rate (up to 1.0 rad/s on `unitree://`) even under a lower limit.
- `SafetyPolicy`, `SafetyEnforcer.add_collision_zone` and a config file's
  `safety.collision_zones` raise `ValueError` for a zone or allowed area with
  min > max, a NaN bound or a bound that is not a number. Such a zone used to
  block nothing. Behaviour change for code that built inverted zones.
- `PolicyRunner` (the `run_policy` skill) ends the episode with `stop_reason`
  `error` when a policy action or the observed position is NaN or inf, before any
  move is sent; NaN used to get past `max_step_m` and reach `robot.move()`. A
  `max_step_m` that is NaN, inf, 0 or negative is refused.
- `ToolCallingAgent.run` no longer runs a tool the model did not ask for. Without
  litellm, or on any LLM error, it fell back to a mock that called the first tool
  with zeroed arguments, so "stop the robot now" could drive a `navigate_to` tool
  to (0, 0). The offline mock now runs no tool, and an LLM error returns
  `LLM call failed: ...` and runs nothing more. Behaviour change in a stable API.
- `NLPolicyParser(agent=...)` raises `TypeError` for an agent without a callable
  `complete()`. With any `Agent` the LLM fallback failed silently and every rule
  the patterns missed was stored as custom. docs/concepts/nl_safety_policies.md
  shows a small litellm wrapper that has `complete()`.
- `apyrobo policy check` fails closed: it reads every m/s speed in an action,
  reports any other way of writing a speed (`7 km/h`, `at speed 2`) as a
  violation, and exits 1 on a violation with `--json` too. A 0.5 m/s policy used
  to pass "at speed 2" and the second speed in "0.4 m/s then 2 m/s". The concept
  doc now says this is a pre-flight text check, not enforcement on motion.
- `apyrobo mcp config` applies the server's own checks: `--max-speed` must be
  finite and above 0, and a local `--policy-file` is read the way the server
  reads it. It used to print a config for `--max-speed nan` or a policy file the
  server then refused at start, an error the user never saw.
- `apyrobo mcp keepout` (experimental) writes the map YAML's origin and
  resolution with every digit. Six significant digits moved a mask for a map
  with large coordinates by metres (y = 5412344.68 was written as 5.41234e+06).
- `apyrobo init <name> --adapter` refuses every scheme APYROBO already registers,
  including `vda5050`, `gazebo_native` and `isaac_sim`; such a package never ran,
  because `Robot.discover` kept loading the built-in adapter.
- TypeScript client: `ApyroboClient.connect` rejects when the server closes or
  never answers the WebSocket handshake, after a per-attempt timeout
  (`timeoutMs`, default 10 s, 0 waits forever). It used to wait forever.
- Docs that did not run now do, each with a test: the video tutorial's skill
  graph visits both waypoints and prints real result fields; the adapter pattern
  guide uses registered schemes (`ros2://` for Nav2, no `nav2://` or
  `moveit://`); the drone, warehouse and humanoid demos' next steps name things
  that exist, and the drone survey gains `--fleet-size N`.
- `apyrobo test-skill <id>` now runs a skill from an installed skill package. It
  never loaded the `apyrobo.skills` entry point that `apyrobo init` scaffolds and
  docs/skill_packaging.md tells authors to declare, so with the guide's own package
  installed, `apyrobo test-skill go_to_waypoint --repeat 5` said the skill was not
  found. When an ID is not built in, test-skill now loads every installed
  `apyrobo.skills` entry point, reports a broken one on stderr and goes on; a `.py`
  file runs the skill named after the file, else its only `@skill`. Nothing else in
  APYROBO loads the entry point yet; call `register()` after importing. A test runs
  every test-skill command the guide shows.
- `TaskBus.broadcast()` sent every copy through `dispatch()`, which picks the
  least-loaded agent, so one agent could get them all and the rest none: a
  broadcast `stop` to three `mock://` robots reached only one. Each registered
  agent now gets exactly one copy. docs/concepts/multi_agent_coordination.md now
  says a broadcast task waits behind the task each agent is already running.
- `SafetyPolicy` now raises `ValueError` when `max_speed` or `max_angular_speed` is not a finite number above 0. A cap of NaN or inf (for example `max_speed: .nan` in a config file) let any speed through, 0 or a negative cap was sent to the robot as the speed, and a string or null failed only at the first move. The CLI flags already refused these. `SafetyPolicy.from_ref` no longer turns a `max_speed` of 0 into 1.5; it is refused like any other.
- `apyrobo test-skill --robot <uri>` now runs the skill through the `SafetyEnforcer` with the default policy. It called the skill on the raw robot it connected to, so `--params '{"x": 1, "y": 1, "speed": 9}'` sent 9 m/s and no no-go zone was checked; `--robot` can name a real robot. A new test drives every robot-moving command (`execute`, `serve --execute`, `voice`, `plan --simulate --auto-deploy`, `skill compose`, `test-skill`, `mcp`) on mock:// and checks the speed is clamped and a target in a no-go zone never reaches the robot.
- Sim-to-real (`SimToRealTransfer`, used by `apyrobo plan --simulate --auto-deploy`) now drives both the simulation robot and the real robot through the `SafetyEnforcer`. It discovered both robots itself and drove them raw, so "go to (3, 4) at speed 5" was sent to the real robot at 5 m/s and no no-go zone was checked. Speeds are now clamped to the policy's max speed (the `default` policy unless `SimToRealTransfer(..., safety_policy=...)` names one), and a plan into a no-go zone fails in simulation and is not deployed.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer run at the default speed when a task gives a speed in a form it does not read. "go to x=3, y=4 at 0.2" (no unit), "go to (1,2) v=0.3" and "velocity 0.3" planned the default 0.5 m/s, "at speed ½" planned 0.5, and "go to (²3, 1)" drove to (3, 1). These are now refused with a "Not planned:" reason, and the robot does not move; "at 0.2 m/s" and "at speed 0.2" read as before.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer drop a minus or plus sign that has a space before its number. "go to (- 1, 2)" drove to (1, 2) and reported `completed`, and "rotate - 90 degrees" and "at speed - 0.2" ran with the sign dropped. Such a task is now refused with a "Not planned:" reason, and the robot does not move; a sign next to its number ("(-1, 2)") reads as before.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer turn one way when a turn names both directions. "rotate 90 degrees left then right" and "left or right" turned left once, and "turn right 90 degrees and back left" turned left instead of right, each reported `completed`. These are now refused with a "Not planned:" reason, and the robot does not move. "anti clockwise" (with a space) turned right; it now turns left.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer read a coordinate in part when a digit or an arithmetic sign sits next to it. "go to (1 000, 2)" drove to (0, 2), "go to (3+1, 3)" to (1, 3), "go to (3-1, 3)" to (-1, 3) and "go to (2, 3+1)" to (2, 3), each reported `completed`. These are now refused with a "Not planned:" reason, and the robot does not move.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer drop a minus sign written as another dash. "go to (−5, 0)" (U+2212) drove to (5, 0) and reported `completed`, and so did an en dash, em dash or full-width hyphen-minus. A task with one of these before a number is now refused with a "Not planned:" reason, and the robot does not move; write `-`.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer read a number in part or drop a speed with a plus sign. "go to (0x10, 1)" drove to (10, 1), "go to (1.5.2, 1)" to (5.2, 1), "go to (2:30, 1)" to (30, 1), and "at speed +0.2" ran at the default speed, each reported `completed`. A task with a base prefix (`0x`, `0b`, `0o`), two decimal points in a number, a colon between digits, or a plus sign on its speed is now refused with a "Not planned:" reason, and the robot does not move.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer ignore a speed unit or a speed wording they do not read. "go to (3, 3) at speed 0.2 m/min" drove at 0.2 m/s, and so did m/h, in/s and m/s²; "at most 0.2 m/s", "max 0.2 m/s", "at a speed of about 0.2", "at 0.2 mps", "at 20 cm per second" and "at 0.2 meters/second" ran at the default 0.5 m/s; each reported `completed`. These are now refused with a "Not planned:" reason, and the robot does not move; write the speed as "at 0.2 m/s" or "at speed 0.2".
- `--max-speed` and a policy's `max_speed` now limit a Nav2 drive on `ros2://`. A `navigate_to_pose` goal carries no speed, so the robot drove as fast as Nav2's controller allowed; before each goal `ros2://` now publishes the move's speed as a `nav2_msgs/SpeedLimit` (m/s) on Nav2's `speed_limit` topic, and a move without a speed lifts it. The Nav2-in-Gazebo test checks the controller's commanded speed under `--max-speed 0.1`, with `/odom` as a looser check (Humble, DWB). When nothing subscribes to the topic, replies still say `speed_limit_applied: false` and the audit log `not_limited`. The limit stays set in Nav2 after `apyrobo mcp` exits.
- A Nav2 drive on `ros2://` no longer goes faster than the robot's own controller setting. Regulated Pure Pursuit and MPPI take a speed limit above their configured top speed as a new, higher target, and DWB ignores one, keeping an earlier lower limit. At start `ros2://` now reads the controller's top speed from `controller_server` (DWB `max_speed_xy`, Regulated Pure Pursuit `desired_linear_vel` or, under its Nav2 Lyrical name, `max_linear_vel`, MPPI `vx_max`) and sends a move's speed only when it is below it; otherwise it lifts the limit so the controller runs at its own speed. With an unknown controller, several controllers, or no answer, the speed is sent unchecked and replies carry `speed_limit_checked: false` with a note, also in the audit log's `detail`. The decision is unit-tested for each controller; only DWB runs in CI.
- `apyrobo init <name>` generates a skill package that works: its `skills.py`
  used to crash on import (an unknown `@skill` argument) and `register()` called
  a method that does not exist, so both generated tests failed. `register()` now
  takes no arguments, like the packages under `packages/`. The printed next steps
  and the generated README drop `apyrobo test-skill` and `apyrobo execute`, which
  do not find the new skill, and docs/skill_packaging.md no longer promises
  `SkillLibrary.from_plugins()`: APYROBO does not load the `apyrobo.skills`
  entry point automatically yet, so call `register()` after importing.
- An `@skill` function that takes a `robot` argument now receives the robot when
  run through `SkillLibrary.from_decorated()` or `apyrobo test-skill`; it used to
  fail with a missing-argument error.
- `apyrobo mcp --provider llm` (and `tool_calling`) without litellm installed
  exits at start with the install line. It used to start, and every
  `plan_task` and `execute_task` used the rule planner, said only on stderr.
  `apyrobo mcp selftest` fails the same way.
- `apyrobo mcp`: `move_to` and `rotate` refuse `speed` 0 with an error, and the
  robot does not move. `move_to` with speed 0 drove at the default speed and
  reported `moved`; `rotate` with speed 0 reported `rotated`. Leave `speed` out
  for the default speed.
- `apyrobo mcp`: `move_to`, `rotate` and `execute_task` refuse an argument
  their schema does not list (their schemas already said `additionalProperties:
  false`). A caller that sent `velocity` or `max_speed` instead of `speed` used
  to get the default speed and a success reply. Read-only tools still ignore
  extra arguments, so a host that adds its own keeps working.
- `apyrobo mcp --confirm-moves` now asks about the plan of an `execute_task`, not its words. The question showed only the task text, so with `--no-go 2,2,4,4` a yes to "go to (3,3)" was refused after the yes, and a task the planner misread drove where the user never saw. The question now lists each step that will run, with each drive's target and the speed the policy allows; a task whose plan the policy refuses is refused without asking, before any step runs; and a yes runs the plan it was shown, without planning again. Through Nav2 the `move_to` and `execute_task` questions no longer name a speed the robot does not get.
- `apyrobo mcp` `plan_task` no longer says `can_proceed: true` and `risk_level: low` for a plan the safety policy refuses. With `--no-go 2,2,4,4`, "go to (3,3)" was planned as safe and then refused by `move_to` and `execute_task`. Each drive in the plan is now checked against the no-go zones and allowed areas without moving, and a refused one gives `can_proceed: false` with the same reason a move gets. On adapters that plan their own route (`ros2://` through Nav2) only the target is checked before the move.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner now use the speed a task names. "go to (1, 2) at speed 0.1" planned the default 0.5 m/s and, under `--max-speed 0.2`, drove at 0.2, twice what was asked, with the reply naming 0.5. "at speed N", "speed: N", "at a speed of N" and "at N m/s" now set every drive's speed; the policy limit still clamps it. `plan_task` adds `speed_notes` when a drive will not run at the speed shown (clamped, or through Nav2 when the limit does not reach the controller). A task with two different speeds, a negative speed, or a speed but no drive is refused with a "Not planned:" reason.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer drop all but one of the places a task names. "go to (3, 3) then come back to (0, 0)" drove only to (0, 0) and reported `completed`, so a no-go zone over (3, 3) was never refused in the reply. A task that names more than one place to drive is now refused with a "Not planned:" reason asking for one target per call; a delivery from one point to another still drives to both.
- `apyrobo mcp` `execute_task` with the rule planner no longer reports `completed` for a task it did not recognise. "dock", "go forward 1 metre" and "turn left" planned a single status report, the robot stayed put and the reply said completed; such a task is now refused with a "Not planned:" reason listing what the planner understands, and `plan_task` says `can_proceed: false`. "rotate 90 degrees" turned 0 rad; a turn now uses the angle the task states, in degrees or radians, and is refused without one or on a robot that cannot turn in place.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer drop part of a task that asks for more than one motion. "go to (3, 3) and rotate 90 degrees" drove and skipped the turn, "rotate 90 degrees twice" turned once, and "turn left 90 degrees then turn right 90 degrees" turned left only; each reported `completed`. A turn with a drive, two turns, or a repeated turn is now refused with a "Not planned:" reason, and the robot does not move.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer drop a turn speed or all but one of a choice of speeds. "rotate 90 degrees at 0.1 rad/s" turned at the default speed; "at speed 0.1 or 0.2" and "at 0.1-0.2 m/s" drove at 0.1 without a word; "(1_0, 1)" drove to (0, 1). A turn speed (rad/s, deg/s, per second, rpm), a choice or range of speeds, and a number with an underscore are now refused with a "Not planned:" reason, and the robot does not move. Call `rotate` with `speed` for a turn speed.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer misread a number written without a leading 0 or a speed it cannot read. "go to (.5, 1)" and "go to (-.5, 1)" drove to (5, 1); "at speed 0.2." with a full stop, "at speed .2", "at 0.2 meters per second" and "at 1 km/h" drove at the default speed; "speed 1/2" read as 1 and "speed 0,2" as 0. "At speed 0.2." now reads 0.2. A number starting with a decimal point, a fraction, a speed with a decimal comma, a speed in a unit other than m/s, and a speed of 0 (which `move_to` already refuses, and which on Nav2 means no limit) are now refused with a "Not planned:" reason, and the robot does not move.
- `apyrobo mcp` `execute_task` and `plan_task` with the rule planner no longer do the opposite of "don't": "don't go to (3, 3)" planned and drove to (3, 3). A task with a negation, a number in exponent form (`(1e3, 2)` drove to (3, 2)) or three numbers for one target (`(1, 2, 3)` dropped the 3) is now refused with a reason starting "Not planned:", and the robot does not move.
- `apyrobo mcp` `rotate` now returns an error on an adapter that cannot turn in place, such as `ros2://`, and sends nothing. It did nothing there and still reported `rotated`; the audit log records the call as `failed`.
- `apyrobo mcp selftest` now checks `--audit-log PATH`, given before or after `selftest`. It passed with a log path the server cannot open, so the server then exited at start in the client; the check now fails, naming the path. Nothing is written to the log.
- A move sent with no speed, or speed 0, now stays within the policy's `max_speed`. On the `ros2://` `/cmd_vel` fallback it drove at 0.5 m/s under any limit; the safety layer now hands the robot its default speed or the limit, whichever is lower, and an adapter that leaves the speed to the robot gets the limit. Adapters can declare `default_speed`.
- `apyrobo mcp --confirm-moves` on protocol 2026-07-28: a yes now runs its move once. Resending the same answer ran the move again for up to 10 minutes without a new question; it now gets an `Invalid or expired requestState` error, and a no cannot be resent as a yes.
- `--profile` with `--provider llm` now passes a provider-qualified model such as `ollama/llama3.2:3b` to `apyrobo plan`, `execute` and `serve`. LiteLLM could not route the bare Ollama names, so a profile on Ollama could not reach its model.
- The README's compute profiles section ran code that does not exist (`apyrobo exec`, `apyrobo.compute_profiles`, `default_llm`) and listed the wrong models; it now matches the code, as do the `apyrobo policy check` examples, the custom adapter example in `docs/concepts/adapter_pattern.md` and the memory names in `MIGRATION.md`. `tests/test_docs_code.py` checks documented imports and commands.

- `apyrobo mcp`: a `stop` call or a client's `notifications/cancelled` now reaches
  the robot during a move; before, neither was acted on until the move ended.
  The move comes back as a `STOPPED:` error (a cancelled request gets no reply,
  as MCP asks), `execute_task` drops its remaining steps, a motion request sent
  before the stop does not start, and later moves run as usual. The audit log
  gains `stopped` and `cancelled`. A client that gives up on a long move now stops
  the robot. Tested on `mock://`, a slow test adapter and the official SDK client,
  and in the Nav2-in-Gazebo test, where a cancel and then a stop each halt a
  running Nav2 goal short of it.

- `apyrobo mcp --max-speed` refuses at start any value that isn't finite and
  positive. `nan` and `inf` used to turn the speed limit off, and `0` or `-1`
  started a server. A policy file's `max_speed` and `max_angular_speed` refuse
  `.nan` and `.inf` too.

- `execute_task` refusals are written as a sentence, not a Python dict, and match
  `move_to`: `Position (3, 3) is inside collision zone (x 2 to 4, y 2 to 4)`, with
  the zone's name when it has one. The structured detail is under `refusal` in
  the JSON that follows; `safety_report` violations gain a `message` field.

- Windows: `apyrobo mcp` treats a closed stdin or stdout as the client leaving.
  A failed write there raised `EINVAL`, not `BrokenPipeError`, and ended the
  server without stopping the robot; a move right after stdin closed could still
  run, because `select` cannot watch a pipe there. Each move now waits 0.25 s for
  the stdin thread on Windows.

- `--policy strict` moves run at the requested speed, up to its 0.5 m/s limit.
  They were all running at 0.05 m/s: the speed ramp was computed once with no
  elapsed time, so it always returned its minimum. A single move has nothing to
  ramp over, so `SafetyEnforcer.move` no longer applies a `SpeedProfile`, and
  `FormalConstraintExporter.to_dict()` adds `speed_profile_applied_to_moves: false`.
- `apyrobo mcp` no longer exits silently on one invalid byte from the client.
  With a strict UTF-8 stdin, which macOS and UTF-8 locales use, the decode error
  counted as the client leaving: exit 0, no reply. Stdio is now UTF-8 in any
  locale and an undecodable line gets a JSON-RPC parse error.
- `ros2://` reports position in the map frame when TF has the map-to-base
  transform. Goals, Nav2 plans and policy zones are in `map`, but the position
  came from `/odom`, so the straight-line and already-inside-a-zone checks and
  `robot_status` could be off by the map-to-odom offset on a robot not started
  at the map's origin. Without a usable transform it falls back to `/odom` with
  one log line, and `robot_status` says which through `position_frame`.

- `apyrobo mcp`: a task with no coordinates no longer drives to a made-up place
  and reports success. With the rule planner, "go to the kitchen" used to drive
  to (0, 0), and a delivery to the template's (0, 0) and (5, 5). `execute_task`
  now moves nothing and says what to give, and `plan_task` returns
  `can_proceed: false` with that reason. A delivery to one point now picks up
  where the robot stands instead of driving to (0, 0) first. `3 3` after "to" or
  "at" and `x=3 y=3` count as coordinates, and a speed in the task is no longer
  read as one.

- `ros2://` without `rclpy` no longer says ROS 2 only runs inside the APYROBO
  Docker container. The error now says to source ROS 2 first, with Docker as
  the other option.

- `ros2://`: the Nav2 route check sends its plan request again when no answer
  comes. The first request from a freshly started server could lose its answer,
  which refused the move with "Nav2 planner did not answer in time".

- `--no-go` and `--allow-area` accept rectangles with a negative first corner.
  `apyrobo mcp --no-go -3,-3,-1,-1` stopped with "expected one argument"
  because the value was read as an option; `mcp selftest`, `mcp config` and
  the server command a generated config runs are fixed too.

- **`apyrobo mcp` refuses NaN, infinite and negative-speed moves.** A client
  sending `{"x": NaN}` moved the mock robot to `(nan, nan)`, because NaN
  passes every limit and no-go-zone comparison; a NaN or infinite speed
  skipped the clamp, and a negative speed bypassed it. Tool arguments must
  now be finite and `move_to` speed not negative (a tool error, no motion),
  and `SafetyEnforcer.move()`/`rotate()` refuse the same values for callers
  outside MCP. An empty JSON-RPC batch now gets one Invalid Request error.
- **`PlanValidator` reports bad step params instead of crashing.** A step with
  `params: null` raised `AttributeError`; null now means no params and any
  other non-object value is a validation error.
- **`apyrobo mcp` prints a readable error when the robot adapter can't
  start.** For example `--robot ros2://…` in a shell without ROS 2 sourced
  now prints `Error: The ros2:// adapter is unavailable …` and exits 1
  instead of a Python traceback.
- **Importing `apyrobo.core.isaac_adapter` no longer changes what
  `isaac://` resolves to.** The Isaac SDK/REST adapter used to re-register
  itself over the `isaac://` in-memory stand-in on import, so behaviour
  depended on import order. `isaac://` is now always the stand-in; the SDK
  adapter is an explicit opt-in under `isaac_sim://` (import the module,
  then `Robot.discover("isaac_sim://scene")`).
- **`ros2://` `move()` raises when the goal is not reached.** It now raises
  `Ros2NavigationError` when Nav2 rejects, aborts or never answers the goal,
  navigation times out, or `stop()` cancels it, instead of returning as a
  success; through `apyrobo mcp` the tool result is an error.
- **`ros2://` reports its real pose.** `get_position()` and
  `get_orientation()` return the odometry pose instead of (0, 0) and 0 rad,
  so the safety checks and `apyrobo mcp` see where the robot is. An
  unanswered first Nav2 goal is now resent within the acceptance timeout.
- README's "Connecting to a Robot" table now lists `mujoco://` as the live MuJoCo physics bridge it is (needs `apyrobo[mujoco]`), adds the `isaac://` in-memory stand-in, and a test keeps the table's stand-in labels in line with the adapter registry.
- **`mujoco://` stops its physics thread at exit.** Adapters that were never
  `shutdown()` (for example after `apyrobo conformance mujoco://...`) now have
  their physics thread stopped and joined before Python exits, instead of
  leaving it inside MuJoCo's native step during interpreter teardown. A
  disconnected adapter now idles instead of spinning a CPU core.
- **Bare-install smoke test no longer fails on a cold CI runner.** The
  1500 ms `import apyrobo` budget is now checked on the fastest of three
  fresh interpreters (the cold first import is still reported), and a new
  check fails if `import apyrobo` loads an optional heavy dependency such as
  litellm, torch or numpy.
- **`vda5050://` `move()` no longer reports success after `stop()` or waits
  out the timeout on a rejected order.** A `stop()` from another thread now
  fails the blocked `move()`, and an AGV that rejects the order or reports a
  FATAL error fails it on the first state that shows it. Tested against a
  simulated AGV, not hardware.

### Changed
- A skill precondition with an unknown `check_type`, or a `sensor` precondition
  with an unknown name, now refuses the skill and names the known values. Both
  used to pass silently, so a typo like `"sensr"` or `"path_cler"` ran a guarded
  skill unguarded. To fix a refused skill, correct the spelling in its
  precondition (see [Check Types](docs/skill_authoring.md#check-types)).
- The `waypoint_tour` and `patrol_route` skills refuse a route with no
  waypoints, a waypoint without `x` or `y`, or `loops` below 1. An empty route
  used to report success without moving, and `{"x": 3}` drove to (3, 0). To
  fix a refused route, give every waypoint both `x` and `y`.
- The `speak` skill with no or blank `text` and the `run_policy` skill with no
  `policy` raise an error naming the missing parameter instead of returning
  `False`. Code that checked for `False` should catch the error, or pass the
  parameter.
- The built-in `pick_object` and `place_object` skills are described as what
  they do: close or open the gripper. `object_id` is a label written to the
  log, not used to find or check the object, so a pick with no `object_id`
  still closes the gripper. Behaviour is unchanged.
- `Robot.move`, `Robot.rotate` and the built-in `navigate_to`, `rotate`,
  `scan_area` and `dock_to_charger` skills refuse a target, angle, speed or
  coordinate that is NaN, infinite, a bool or not a number, and `scan_area`
  refuses a `full_rotations` that is not a whole number of at least 1. These
  used to drive (`speed: true` ran at 1.0) or report a finished scan without
  turning. To fix, pass a finite number.
- The default models are `claude-sonnet-5-5` and `gpt-6-luna`. The old Claude
  default is switched off, so `--provider claude` could not plan; `gpt-4o` and
  `gpt-4o-mini` go on 14 January 2027. A model you set yourself is passed on
  unchanged. The `llm` extra now needs `litellm>=1.104.6`, the first release that
  knows both names. `MultiTurnAgent` and `LiteLLMVLMAdapter` leave the model 4096
  tokens instead of 512, because the new defaults think before they answer.
- The rule planner refuses a task with a word its plan does not use, and names
  that word. "Pretend to go to (1, 1)", "go to (1, 1) twice" and "why did you go
  to (1, 1)?" used to drive to (1, 1). "Slowly" is refused with a hint to write a
  speed, like "at 0.2 m/s". Some wordings that used to drive no longer do, such as
  "go to (2, 3) in the kitchen".
- `SkillExecutor` reports a plan with no steps as failed, with an error that says
  so. It used to report `completed`, 0 of 0 steps, and a planner returns an empty
  plan for a task it refuses. `RollbackExecutor`, `FailoverExecutor`, a swarm and
  a milestone with no skills fail the same way, and a swarm gives the planner's
  reason for refusing.
- `docs/first-real-robot.md` turns the drive-time zone check on in its sample
  policy, every 0.5 s, and says what it cannot do: it reads the position the
  robot reports, not sensors, and acts only once the robot is in the zone.
- The `lerobot` extra now accepts `lerobot>=0.7,<0.8` instead of pinning
  `lerobot==0.7.0`, matching what `docs/policy_skills.md` already says, so
  `pip install apyrobo[lerobot]` no longer downgrades a lerobot 0.7.1
  install. `examples/08_lerobot_checkpoint.py` and its tests were run by
  hand against lerobot 0.7.1 (Python 3.12, CPU); CI still skips them.
- CLI warnings print as `apyrobo: warning: <message>` on stderr instead of
  logging's `WARNING:apyrobo.safety.enforcer:...` form, so a speed clamp in a
  `test-skill` report or an `execute` run reads like the rest of the output.
  `-v` keeps the module-name format for debugging; stdout is unchanged.
- `apyrobo mcp config` pins the git commit apyrobo was installed from: when
  the running install came from the GitHub repo (`uvx --from git+https://github.com/apyrobo/Apyrobo@<sha>`
  or `pip install git+...`, recorded in pip's and uv's `direct_url.json`),
  the printed `--from` carries `@<sha>`, so the client runs the build you just
  tried instead of whatever `main` is when it next starts. A PyPI release
  that ships `apyrobo mcp`, an editable checkout, or unreadable metadata
  prints the same as before.
- `unitree://` `move` and `rotate` now raise `NotImplementedError` before
  sending anything. They sent the Unitree SDK's `Move()`, a velocity with no
  end, so `Robot.move(3, 0)` asked a Go2 to walk until `stop()` while the
  adapter reported the target as reached at once. `stop()` and the adapter's
  `stand`, `sit_down` and `wave_hand` are unchanged. Walking to a target and
  stopping there is not built yet; tested with a fake SDK only.
- `unitree://` capabilities now list only what the adapter can carry out:
  Go2 and B2 advertise `scan_area`; H1 advertises `scan_area`, `pick_object`
  and `place_object` (gripper close and open). `navigate_to` and `rotate` are
  no longer listed, since `move` and `rotate` refuse, and H1's `arm_move` is
  gone, since there is no arm joint method. A planner reading capabilities no
  longer plans a walk that will be refused: the rule agent's `go to (2, 3)` on
  a Go2 fails up front with "Robot lacks required capability: navigate".
- `apyrobo dashboard` and `apyrobo registry start` listen on 127.0.0.1 (this
  machine only) by default instead of every network interface; neither has a
  login. `--host` sets the address, and any address other than 127.0.0.1,
  localhost or ::1 prints a warning saying who can connect. The dashboard's
  start line now names the address it really listens on (it said
  `http://localhost` even on 0.0.0.0). `Dashboard.start()` defaults to
  127.0.0.1 too. The Docker demo passes `--host 0.0.0.0` to the dashboard,
  which it needs inside its container, so `http://localhost:8000` still works
  there.
- `apyrobo serve --transport websocket` listens on 127.0.0.1 (this machine
  only) by default instead of every network interface. The WebSocket server
  has no authentication, so with `--execute` anyone on the same network
  could send it tasks that drive the robot. A new `--ws-host` flag sets the
  address; any address other than 127.0.0.1, localhost or ::1 prints a
  warning saying that. The Docker demo passes `--ws-host 0.0.0.0`, which it
  needs inside its container, so `ws://localhost:8765` still works there.
- `apyrobo --help` opens with what apyrobo is, the same words as the PyPI
  description: a safety layer between AI agents and robots, an MCP server
  that clamps speed, refuses moves into no-go zones and can log every motion
  decision, and names `apyrobo mcp selftest` as the first command to run. It
  used to say "AI orchestration layer for robotics".
- The package description (what PyPI shows) now says what apyrobo is: a
  safety layer between AI agents and robots, an MCP server that clamps speed,
  refuses moves into no-go zones and can log every motion decision, with
  mock:// to try it without ROS. Keywords add `mcp`, `mcp-server`,
  `model-context-protocol`, `robot-safety`, `ai-agents` and `nav2`.
- Behaviour change: the built-in `navigate_to` skill has no default target.
  Its declared parameters are now only `speed`; a `navigate_to` without `x`
  or `y`, or with a value that is not a finite number, is refused with a
  `ValueError` naming the key, and the robot does not move. Before, it drove
  to a made-up `(0, 0)` (or `(x, 0)`) and reported success, through
  `dispatch`, `SkillExecutor.execute_skill` and a `SkillGraph` step alike.
  `apyrobo test-skill navigate_to` with no `--params` now fails and prints
  the reason; pass `--params '{"x": 1.0, "y": 2.0}'`. An explicit `(0, 0)`
  still works.
- `Agent.plan` and `Agent.execute` with the rule planner (including
  `provider="auto"` without litellm) now refuse a task they cannot read, the
  way `apyrobo mcp` and `apyrobo plan` already did: no made-up target such as
  (0, 0) or (5, 5), and no "completed" when a step was dropped. `execute`
  returns a failed `TaskResult` with the reason, which is also in
  `Agent.last_refusal`; `plan` returns an empty graph. A task matched by a
  pattern you registered yourself is not checked. Tasks that give
  coordinates, like 'go to (3, 3)' or 'deliver from (1, 1) to (5, 1)', plan
  as before.

- docs/comparison.md: agent-interlock brought up to 1.1.0 and mcp-ros2
  added to the table. [Comparison](docs/comparison.md).

- docs/comparison.md names armguard-mcp, a safety-first MCP server for ROS 2
  arms, as the arm-side neighbour of `apyrobo mcp`. docs/mcp.md says a Nav2
  costmap speed filter publishes on the same `speed_limit` topic and replaces the
  `ros2://` limit mid-drive (read in Nav2 source, not run).

- `llms.txt` now leads with `apyrobo mcp`, its one-line try-out, the config
  command and what it doesn't guarantee. It no longer says safety cannot be
  bypassed by any agent, which went further than the code does.
- docs/mcp.md says plainly that `apyrobo mcp` checks policy, not live sensors:
  no move is refused because of what a scanner or camera sees now, and the
  human-proximity check does not run. It also says the tool list is fixed, with
  no raw ROS topic, service or action call.
- docs/mcp.md covers `apyrobo mcp` on `ros2://` robots (Nav2, the
  Gazebo end-to-end test CI runs) and protocol 2026-07-28 clients; a test
  keeps the page in step with the server's supported versions and methods.
- The LeRobot wrapper in docs/policy_skills.md and
  `examples/04_learned_policy_safety.py` handles LeRobot 0.7's `PolicyOutput`:
  when `select_action` returns a dict, it takes the action from `"action"`.
  The example's stand-in policy returns that shape once so the example test
  covers it; no real LeRobot install runs in CI.

## [4.1.0] - 2026-07-12

The Standard Protocol release, part one: spec 1.0 frozen, the flagship
NL → Nav2 → Gazebo pipeline proven and recorded, and a plug-and-play
honesty pass so no claim outruns the code.

### Added

- **NL → Nav2 → Gazebo end-to-end proof** — new `gazebo-nav` Docker Compose
  profile and CI job: `Agent(provider="rule")` plans a natural-language task,
  the executor drives `ROS2Adapter`, and the adapter's preferred Nav2
  `NavigateToPose` path (SLAM mode, `slam_toolbox`, live map) navigates a
  physics-simulated TurtleBot3 in `turtlebot3_world`
  (`tests/integration/test_gazebo_nav2_e2e.py`, `README_gazebo.md`).

### Changed

- **Sim adapters labeled as in-memory stand-ins** — `gazebo://`,
  `gazebo_native://`, `mujoco://`, and `isaac://` never connect to a
  simulator; they now say so in their docstrings and README rows and warn
  once at first instantiation. Live simulation is `ros2://` against a
  running Gazebo. Docs that implied otherwise (README adapter tables,
  `Robot.discover` docstring, `ros2_bridge` usage) are corrected.
- **Hardware-in-the-Loop CI is manual-only** (`workflow_dispatch`) until a
  self-hosted `hil-runner` exists — its push/PR triggers startup-failed on
  every commit and stamped a red X on the repo.
- Flagship/pilot docs now state precisely what is verified where: CI's sim
  proof drives a TurtleBot3 burger; TurtleBot4 is the hardware target via
  the same `ros2://` adapter.
- **APYROBO Protocol spec frozen at 1.0** — the `spec/` documents (wire
  protocol, capability model, adapter contract, skill manifest) drop the
  `-draft` suffix; all further spec changes require an accepted RFC
  (`spec/README.md` § Proposing changes). Conformance reports now emit
  `"spec_version": "1.0"`, and existing `1.0-draft` badges should be
  refreshed by re-running `apyrobo conformance`.
- **`litellm` moved to the new `llm` extra** — bare `pip install apyrobo` now
  installs only the kernel (pydantic + pyyaml, ~8 packages, seconds instead of
  minutes). LLM/VLM planning requires `pip install 'apyrobo[llm]'`;
  `Agent(provider="auto")` degrades to rule-based planning with an
  `agent.degraded` event when litellm is absent. See MIGRATION.md.
- New extras: `llm`, `full` (everything), plus previously documented but
  missing `websocket`, `slack`, `dashboard`.
- CI: new bare-install smoke job (`scripts/bare_install_smoke.py`) guards the
  no-extras kernel contract.

### Removed

- **Phantom `apyrobo-worker` tier** — the Compose service, k8s
  `deployment-worker.yaml`/`hpa.yaml`, and deployment-guide scaling
  instructions described an `apyrobo worker` subcommand that was never
  implemented (the in-process `TaskQueue` has no shared broker). Skills
  execute in the API gateway; a real distributed executor tier is tracked
  on the roadmap.
- Unused `networkx` dependency (declared as the skill graph engine, never
  imported — the graph engine is hand-rolled).

## [4.0.0] - 2026-07-03

Production Hardening through Category Ownership — the full v4–v7 roadmap in one release: deterministic failure handling, five-minute onboarding, ecosystem adapters, and category-defining docs/demos.

### Added

**Deterministic failover** (`apyrobo/skills/failover.py`)
- `FailoverPolicy` maps skill types to `SafeStateAction` (STOP, OPEN_GRIPPER, HOME, DOCK, NONE)
- `FailoverExecutor` wraps `SkillExecutor` — on any skill failure, runs the configured safe state before returning FAILED
- Errors during safe-state execution are suppressed; emits `skill.failover` event
- `FailoverPolicy.default()` ships sensible robotics defaults

**Plan rollback** (`apyrobo/skills/rollback.py`)
- `RollbackRegistry` captures pre-skill state (robot position, gripper state) before each skill runs
- `RollbackExecutor` calls undo functions in LIFO order on failure, emits `plan.rolled_back` event
- Undo errors are logged but never mask the original failure

**Degraded operation mode** (`apyrobo/skills/agent.py`)
- `Agent.plan()` catches runtime LLM failures (network errors, rate limits, timeouts) and falls back to `RuleBasedProvider` automatically
- Emits `agent.degraded` event with reason and provider name; rule-based failures still propagate normally

**Crash recovery** (`apyrobo/orchestration/adapter.py`)
- `OrchestrationServer` accepts an optional `checkpoint_store` (`CheckpointStore`)
- Each task is persisted before processing and removed on success
- `resume_incomplete()` returns in-flight tasks lost to a crash on restart

**Per-skill watchdog** (`apyrobo/safety/watchdog.py`)
- `SkillWatchdog` with per-skill-type timeout and recovery action, fired asynchronously via background timer
- Built-in rules: `navigate_to`→STOP(60s), `pick`/`place`/`grasp`→OPEN_GRIPPER(20–30s), `report_status`→LOG_ONLY
- Configurable via `set_timeout()`; `arm()` context manager disarms cleanly on normal exit

**Hardware-in-the-loop CI** (`.github/workflows/hil-ci.yml`)
- Self-hosted runner workflow for HIL testing on push/PR to main when skill or adapter code changes
- Runs against a real robot, uploads artifacts, guarantees safe shutdown in an `always()` step

**`apyrobo init` — project scaffold**
- New `apyrobo init <name>` command generates a complete pip-installable skill package
- Output includes `pyproject.toml` with `apyrobo.skills` entry-point, `src/<module>/skills.py` with a stub `@skill`-decorated function, `tests/test_skills.py`, `.github/workflows/ci.yml`
- Handles both kebab-case and snake_case names; normalises to kebab package name + snake module name
- `--author`, `--description`, `--directory`, `--force` flags

**`apyrobo shell` — interactive REPL**
- New `apyrobo shell --robot <uri>` command drops into a Python REPL
- Pre-imports: `robot`, `agent`, `Robot`, `Agent`, `SkillGraph`, `BUILTIN_SKILLS`
- Startup banner shows connected robot name, provider, and skill count
- Supports any robot URI; defaults to `mock://turtlebot4`

**`apyrobo tutorial` — guided walkthrough**
- New `apyrobo tutorial` command: 6-step interactive tour covering discovery, capabilities, planning, execution, writing a skill, and testing
- Runs entirely in mock mode — no hardware, no API key needed
- `--non-interactive` flag runs all steps without pausing (CI-friendly)
- Each step shows the code you'd type and the concept it teaches

**`apyrobo-demo` docker compose environment**
- `docker/docker-compose-demo.yml` — three services: `apyrobo-demo` (orchestration server), `dashboard` (web UI on port 8000), `mock-fleet` (3 simulated robots)
- `docker/Dockerfile.demo` — standalone image for deployment
- `apyrobo/demo/mock_fleet.py` — animated 3-robot status printer with deterministic position simulation
- `apyrobo demo mock-fleet` entry-point via `__main__`

**`apyrobo dashboard` — HTMX live view**
- New `apyrobo dashboard --robot <uri> --port 8000` command
- `RobotDashboard` class: wraps a `Robot`, buffers skill history (deque, last 50) and safety events (deque, last 100)
- HTMX panels auto-refresh: status every 5s, skill history every 3s, safety every 5s
- Partial endpoints: `GET /partials/status`, `/partials/history`, `/partials/safety`, `/partials/skills`
- JSON API: `GET /api/status`, `/api/skills/history`, `/api/skills/available`, `/api/safety/events`
- Dark terminal-themed UI (consistent with APYROBO's aesthetic)
- `record_skill()` and `record_safety_event()` hooks for integration with skill executor

**Enhanced `apyrobo test-skill`**
- Capability mismatch detection: checks `skill_meta.required_capability` against the robot's `capabilities()` before running
- Emits structured warning with the missing `CapabilityType`, what the robot provides, and a `pip install` fix hint
- Failure summary section: groups distinct error messages and surfaces actionable hints for common patterns (gripper AttributeError, timeout, capability errors)
- Separator width expanded from 38 to 50 characters for readability

**`apyrobo profiles detect` — hardware auto-detection**
- New `apyrobo profiles detect` command probes the local machine and recommends the best profile
- Detects: Ollama at localhost:11434 (lists installed models, picks best by capability), nvidia-smi GPU info (name, VRAM), system RAM via /proc/meminfo or sysconf
- Recommends profile with `high`/`medium`/`low` confidence and a human-readable reason
- `--json` flag for scripting and CI integration
- `detect_profile()` and `DetectionResult` exported from `apyrobo.profiles.schema`

**`WebSocketOrchestrationAdapter` — real-time task streaming**
- `apyrobo serve --transport websocket --ws-port 8765` — starts a WebSocket server instead of stdio
- `WebSocketOrchestrationAdapter(host, port)` implements the `OrchestrationAdapter` contract over asyncio + websockets
- Background asyncio loop runs in a daemon thread; `receive()` blocks on a `queue.Queue` fed by the async handler
- `send(msg)` broadcasts JSON to all currently connected clients
- Multiple simultaneous clients supported; disconnected clients silently skipped
- Graceful `ImportError` with `pip install 'apyrobo[websocket]'` hint when websockets not installed

**`TelemetryContextProvider` — live robot state in LLM planning prompts**
- `apyrobo.skills.telemetry_context.TelemetryContextProvider(robot, refresh_interval=5.0)`
- Background thread samples robot state every N seconds: position, heading, battery, velocity, sensor status, active errors
- `get_context_string()` returns a compact `[Robot State — sampled Xs ago]` block
- Stale-data warning when snapshot is older than `max_snapshot_age` (default 30s)
- Integrated into `Agent.plan()` via `telemetry_provider=` kwarg; injected into LLM prompts only (skipped for rule-based provider)
- `TelemetrySnapshot` dataclass with per-field nullable fields

**`SlackOrchestrationAdapter` — Slack Bolt orchestration**
- `apyrobo/orchestration/slack_adapter.py` — Bolt-based adapter implementing `OrchestrationAdapter`
- `apyrobo serve --transport slack --slack-port 3000 --slack-command /apyrobo`
- `/apyrobo <task> [robot=<uri>]` slash command → `OrchestrationMessage` → planning loop
- Immediate ACK + confirmation message to channel on command receipt
- `send()` posts plan (skill list) or error as a Slack message to the originating channel
- Socket Mode (via `SLACK_APP_TOKEN`) or HTTP mode; auto-detected from env vars
- `SLACK_BOT_TOKEN`, `SLACK_SIGNING_SECRET`, `SLACK_APP_TOKEN`, `APYROBO_DEFAULT_ROBOT` env vars
- Graceful `ImportError` with `pip install 'apyrobo[slack]'` hint
- 29 tests covering command parsing, enqueue/dequeue, send routing, shutdown, CLI arg parsing

**`apyrobo-skills-ros-nav` — Nav2 skill package**
- `packages/apyrobo-skills-ros-nav/` — pip-installable, `apyrobo.skills` entry-point
- Skills: `navigate_to_pose(x, y, yaw, frame_id)`, `follow_path(waypoints)`, `clear_costmaps()`, `nav2_recover()`
- `Nav2Client` helper class manages rclpy node lifecycle for Nav2 ActionClient calls
- Graceful ImportError with ROS 2 install instructions when rclpy is unavailable
- All skills have 30s action timeout; return `False` when action server unavailable

**`IsaacSimAdapter` — NVIDIA Isaac Sim integration**
- `apyrobo/core/isaac_adapter.py` — `IsaacSimAdapter` supports both REST API path (no SDK) and omni SDK path
- REST path: HTTP endpoints for `/start`, `/stop`, `/step`, `/scene/load`, `/robot/state` against Isaac Sim server
- SDK path: `omni.isaac.core.World` lifecycle, `load_robot_prim()`, `step_simulation()` — all guarded by `_OMNI_AVAILABLE`
- URI scheme: `isaac://my_scene` or `isaac://host:port/scene`
- Graceful `ImportError` with pip install instructions when `omni` not available
- Full capability advertisement: NAVIGATE, MANIPULATE, SCAN sensors

**`UnitreeAdapter` — Unitree Go2 / H1 adapter**
- `apyrobo/core/unitree_adapter.py` — `UnitreeAdapter` over UDP/DDS using `unitree_sdk2py` SportClient
- URI parsing: `unitree://go2@192.168.1.100` → model=go2, host=192.168.1.100; `unitree://h1` → broadcast
- Go2 capabilities: NAVIGATE, ROTATE, SCAN; H1 adds MANIPULATE, PICK, PLACE
- Methods: `move(x, y)`, `stop()`, `rotate(angle_rad)`, `stand()`, `sit_down()`, `wave_hand()`, H1 `gripper_open()` / `gripper_close()`
- `UnitreeState` dataclass tracks position, yaw, velocities
- Graceful `ImportError` when `unitree_sdk2py` not installed

**`VisionAdapter` — OpenCV vision pipeline**
- `apyrobo/vision/pipeline.py` — background capture thread + on-demand detection
- Three detection backends: YOLO (ultralytics), Haar cascades (cv2 built-in), no-GPU required
- `detect(label=None, *, min_confidence=None)` → sorted `list[Detection]` by confidence descending
- `Detection` dataclass: label, confidence, `BoundingBox`, optional `pose_3d` from depth frame
- `estimate_pose(detection, depth_frame)` — reads depth at bounding box center for 3-D pose
- Skill helpers: `is_present(label)`, `count(label)`, context manager support
- `apyrobo/vision/__init__.py` exports `VisionAdapter`, `Detection`, `VisionFrame`
- Works fully on CPU; GPU accelerates YOLO but is not required

**Multi-agent coordination** (`apyrobo.coordination`)
- `TaskBus` — shared coordination bus; thread-safe registry of `MultiAgentCoordinator` instances
- `bus.dispatch(task, required_capability="PICK")` — routes to best available agent by capability, falls back to least-loaded
- `bus.broadcast(task)` — fans out to ALL agents in parallel, collects results
- `MultiAgentCoordinator(agent, robot, bus, agent_id, capabilities)` — background thread dequeues tasks, calls `agent.plan()`, delivers `TaskResult`
- Capability auto-discovery from `robot.capabilities()` when not explicitly set
- Configurable timeout; failure `TaskResult` on no-agent or planning error
- `apyrobo/coordination/` package; 30 tests covering routing, lifecycle, broadcast, timeout

**Skill registry CLI** (`apyrobo registry search/install/publish`)
- `apyrobo registry search <query> [--json]` — search the hosted skill registry; table or JSON output
- `apyrobo registry install <package> [--version VERSION] [--dry-run]` — resolve package on registry and call pip
- `apyrobo registry publish [--pkg-json FILE | --name ... --version ... --token ...]` — publish metadata to registry
- `SkillRegistryClient.install(name, version, *, dry_run=False)` — resolves via `get()`, runs `pip install <download_url>`
- Token from `--token` flag or `APYROBO_REGISTRY_TOKEN` env var
- All three subcommands dispatch through `apyrobo registry` top-level with `--registry-url` override
- 27 tests covering search/install/publish, error paths, dry-run, token fallback

**LLM retrieval-optimized docs** (`docs/concepts/`, `llms.txt`)
- `docs/concepts/nl_safety_policies.md` — what/when/example/comparison for NL safety policies
- `docs/concepts/multi_agent_coordination.md` — what/when/example/comparison for TaskBus
- `docs/concepts/adapter_pattern.md` — what/when/example/comparison for hardware adapters
- `docs/concepts/index.md` — concept index linking all major APYROBO concepts
- `llms.txt` at repo root — LLM-readable site map with runnable examples, concept descriptions, and all doc links; follows emerging `llms.txt` convention for LLM discoverability
- Each concept page follows structured format: what it is → when to use → runnable example → comparison table → related concepts → keyword footer

**Benchmark suite** (`benchmarks/`)
- `benchmarks/benchmark_suite.py` — 5 canonical tasks: navigate, pick-and-place, patrol, fleet coordination, safety policy
- Measures setup/plan/exec latency (ms), P95 execution latency, violation recovery time
- LOC comparison: APYROBO 83 lines vs raw ROS 2 428 lines (5.2× reduction on average)
- `--json` flag for machine-readable output suitable for regression tracking
- `benchmarks/.github/workflows/benchmark.yml` — CI workflow; runs on push to main when `apyrobo/` or `benchmarks/` changes; posts table to job summary, uploads JSON artifacts (90-day retention); matrix across Python 3.9/3.11/3.12

**Killer demo repos** (`demos/`)
- `demos/drone_survey/demo.py` — 10 drones survey a 10 km² grid in parallel; uses `MockAdapter` + `ThreadPoolExecutor`; anomaly detection with streaming output; 131 lines
- `demos/warehouse_robots/demo.py` — 3 specialized robots (picker/packer/hauler) fill 5 orders via `TaskBus` capability routing; 156 lines
- `demos/humanoid_nlp/demo.py` — operator writes 5 NL safety rules; compliance checker blocks 3/6 tasks (speed, no-go zone, battery); runtime policy addition demonstrated; 159 lines
- All demos: `pip install apyrobo && python demo.py` — no hardware, no API keys, under 30 seconds

**Natural language safety policies** (`apyrobo.safety.nl_policy`)
- `NLSafetyPolicy` — dataclass with auto UUID, severity (hard/soft), active flag, `to_dict()`/`from_dict()`, `summary()`
- `NLPolicyParser.parse(description)` — regex-first extraction for speed limits, proximity limits, battery reserves, no-go zones; LLM fallback via `agent.complete()` for unknown patterns; custom fallback
- `NLPolicyParser.check_compliance(action, policies)` — returns list of violation strings; skips inactive policies
- `NLPolicyStore(db_path)` — SQLite-backed store; `add()`, `get()`, `remove()`, `deactivate()`, `get_active_policies()`, `get_all_policies()`, `count()`; in-memory mode with `":memory:"`
- `apyrobo policy add "never exceed 0.5 m/s near humans"` — parse and persist to `~/.apyrobo/policies.db`
- `apyrobo policy list [--json] [--all]` — tabular or JSON listing of active (or all) policies
- `apyrobo policy remove <policy-id>` — delete policy from store; exits 1 if not found
- `apyrobo policy check --action "navigate at 2 m/s"` — check action against all active policies; exits 1 on violations
- `--db` flag on all subcommands for non-default database path
- `NLSafetyPolicy`, `NLPolicyParser`, `NLPolicyStore` exported from `apyrobo.safety`
- 46 tests covering regex patterns, LLM fallback, compliance checking, store operations, all CLI subcommands

---

## [3.0.0] - 2026-05-15

Universal Coverage — any robot, any LLM, any hardware, zero configuration.

### Added

**Skill packages**
- `apyrobo-skills-ur` — Universal Robots UR3/UR5/UR10/UR16: `move_joints`, `move_linear`, `pick`, `place`, `move_home`, `set_tcp`, `get_pose`
- `apyrobo-skills-spot` — Boston Dynamics Spot: `walk_to`, `sit`, `stand`, `stair_climb`, `dock`, `capture_image`, `arm_pick`
- `apyrobo-skills-franka` — Franka Panda: `move_to_pose`, `grasp`, `release`, `move_home`, `cartesian_sweep`, `impedance_control`
- `apyrobo-skills-drone-px4` — PX4-based drones: `takeoff`, `land`, `fly_to`, `orbit`, `return_home`, `capture_image`
- `apyrobo-skills-agv` — MiR / Omron LD / Clearpath Husky: `navigate_to`, `follow_route`, `dock_to_station`, `load_cargo`, `unload_cargo`

**Compute profiles** (`apyrobo/compute_profiles/`)
- `--profile jetson-orin`, `--profile workstation-gpu`, `--profile cloud`, `--profile cpu-only`
- Each profile pre-configures LLM, VLM, STT/TTS models and inference backends
- `apyrobo profiles` CLI command — list all profiles or inspect one; `--json` flag
- `--profile` flag added to `apyrobo exec` and `apyrobo plan`

**Hardware knowledge schema** (`apyrobo/hardware/`)
- Per-robot YAML spec files: reach, payload, DoF, sensor suite, speed limits
- `HardwareRegistry` — discovers and loads specs at runtime
- Auto-discovery: `apyrobo connect ros2://ur10` detects robot type from URDF/node list

**Orchestration server** (`apyrobo/orchestration/`)
- `OrchestrationAdapter` ABC — pluggable interface for any front-end (Slack, Discord, web UI, ROS service)
- `OrchestrationServer` — receive → plan → send loop with `max_iterations` guard
- `StdioOrchestrationAdapter` — JSON-over-stdin/stdout reference implementation
- `apyrobo serve` CLI command — run the orchestration server over stdio

**Workflow templates** (`examples/workflows/`)
- 10 ready-made multi-robot workflow scripts: patrol loop, pick-and-place, inspection round, charging cycle, shelf restock, delivery run, multi-floor navigation, quality inspection, fleet coordination, voice-commanded robot

---


## [1.0.0] - 2026-04-29

First stable release. Covers all work from PRs #32–#45.

### Added

**Real-hardware ROS 2 support**
- **ROS 2 bridge** (`apyrobo/core/ros2_bridge.py`) — production `ROS2Adapter` with Nav2 `NavigateToPose` action client, cmd_vel proportional-control fallback, BEST_EFFORT odometry subscription, configurable QoS, namespace support, feedback hooks, SLAM trigger, multi-floor map switching (PRs #32–#34)
- **Nav2 adapter** (`apyrobo/nav2.py`) — `Nav2Adapter` / `MockNav2Adapter` with `get_position()`, `cancel_navigation()`, `set_initial_pose()`, stub mode without rclpy (#35)
- **MoveIt 2 adapter** (`apyrobo/moveit.py`) — `MoveItAdapter` / `MockMoveItAdapter` with `plan_motion()` / `execute_motion()` separation, `home_arm()`, live `get_joint_states()` from `/joint_states`, stub mode (#35)

**Voice control**
- **Voice adapters** (`apyrobo/voice.py`) — `WhisperAdapter` (offline STT), `PiperAdapter` (offline TTS), `OpenAIVoiceAdapter` (cloud STT+TTS), `MockVoiceAdapter`, `VoiceAgent` (STT → plan → execute → TTS in one call), `WhisperAdapter.transcribe(bytes|str)` (#36)

**Agent and skill improvements**
- **`@skill` decorator** (`apyrobo/skills/decorators.py`) — annotate plain functions as skills; `Skill.simple()` factory; `SkillLibrary.from_decorated()` auto-registers decorated functions as runtime handlers (#43)
- **Skill discovery** (`apyrobo/skills/discovery.py`) — `SkillManifest`, `SkillDiscovery`, `DiscoveryRegistry` with robot capability matching (#40)
- **Skill retry policies** (`apyrobo/skills/retry.py`) — `RetryStrategy`, `RetryPolicy`, `CircuitBreaker`, `RetryExecutor` (#38)
- **Execution checkpointing** (`apyrobo/skills/checkpoint.py`) — `CheckpointedExecutor` resumes skill graphs from last successful step (#38)
- **Learning from demonstrations** (`apyrobo/skills/demonstrations.py`) — `DemonstrationRecorder`, `DemonstrationStore`, `DemonstrationReplayer`, `SkillLearner` (#41)

**Simulation**
- **MuJoCo adapter** (`apyrobo/sim/`) — lightweight physics sim adapter (#38)
- **Formal safety verification** — export safety proofs for regulatory compliance (#38)

**Fleet and cloud**
- **Fleet manager** (`apyrobo/fleet/`) — load-balanced task assignment, heartbeat monitoring, offline detection (#37)
- **REST API gateway** (`apyrobo/api/`) — FastAPI task/robot endpoints with API-key auth (#37)
- **Role-based access** (`apyrobo/auth.py`) — `RBACRole`, `ROLE_PERMISSIONS`, `RBACManager` (#37)
- **Audit trail** (`apyrobo/audit.py`) — immutable SQLite event log with SHA-256 hash-chain integrity (#37)
- **Multi-site and edge inference** support (#37)
- **Digital twin sync** — real-time state mirroring to simulation (#37)
- **Kubernetes and Docker Compose** deployment templates (`k8s/`, `docker/`) (#37)

**Developer experience**
- **Handler registry** — `@skill_handler` decorator for dynamic dispatch (#33)
- **YAML / TOML config** — file-based adapter and policy configuration (#34)
- **Connection resilience** — exponential-backoff auto-reconnect in base adapter (#34)
- **Integration test suite** — `tests/integration/` with `fake_turtlebot4.py` ROS 2 stub, Docker Compose `integration` profile, GitHub Actions workflow (#44)
- **Plugin system** (`apyrobo/plugins/`) — installable third-party bundles via entry-points (#45)
- **Skill registry server** (`apyrobo/registry/`) — FastAPI registry + `SkillRegistryClient` (#45)
- **Versioning tools** (`apyrobo/versioning/`) — changelog parser, migration guide generator, deprecated API scanner (#45)
- **LTS policy** (`apyrobo/lts/`) — EOL tracking, security advisory lookup (#45)
- Runnable example scripts (`examples/`) — hello robot, custom skill, fleet (#42)
- `MIGRATION.md`, `API_STABILITY.md`, `docs/TURTLEBOT4.md` reference documents (#42, #44)

### Changed
- Public API surface frozen for v1.x (see `API_STABILITY.md`)
- Test coverage: 92 % across 2 076 tests (#33–#36)
- `Development Status` classifier promoted from Alpha → Production/Stable

---

## [0.4.0] - 2026-03-23

### Added
- **REST API gateway** (`apyrobo/api/`) — FastAPI endpoints for task submission, robot listing, and skill execution with `X-API-Key` authentication
- **Fleet manager** (`apyrobo/fleet/`) — load-balanced task assignment, heartbeat monitoring, offline robot detection
- **Audit trail** (`apyrobo/audit.py`) — immutable SQLite event log with SHA-256 cryptographic hash chaining and `verify_chain()` integrity check
- **RBAC** — `RBACRole`, `ROLE_PERMISSIONS`, and `RBACManager` added to `apyrobo/auth.py` (admin / operator / viewer roles)

---

## [0.3.0] - 2026-03-23

### Added
- **VLM integration** (`apyrobo/inference/vlm.py`) — `VLMAdapter` base class, `LiteLLMVLMAdapter` (GPT-4V / Claude Vision), `MockVLMAdapter` for testing
- **Multi-turn agent** (`apyrobo/agents/multiturn.py`) — `ConversationHistory` with token-budget truncation, `MultiTurnAgent` with mock-LLM fallback
- **Tool-calling agent** (`apyrobo/agents/tool_agent.py`) — converts apyrobo skills into LLM tool definitions; handles parallel tool calls
- **Execution feedback loop** (`apyrobo/skills/feedback.py`) — `FeedbackCollector` with rolling success-rate tracking, `AdaptiveExecutor` with dynamic retry strategy
- **Skill discovery** (`apyrobo/skills/discovery.py`) — `SkillManifest`, `SkillDiscovery`, `DiscoveryRegistry` with robot capability matching
- **Memory system** (`apyrobo/memory/`) — episodic memory (SQLite), semantic memory (numpy cosine similarity), TTL plan cache
- **Handler registry** (`apyrobo/skills/registry.py`) — `@skill_handler` decorator for dynamic dispatch
- **YAML/TOML config** — file-based robot/skill/agent configuration support
- **Connection resilience** — exponential-backoff auto-reconnect in base adapter
- **Gazebo improvements** — spawn/despawn models, joint states, apply forces, world reset

---

## [0.2.0] - 2026-03-01

### Added
- Voice adapter (Whisper STT, OpenAI TTS, Piper TTS)
- Nav2 adapter for ROS 2 navigation
- MoveIt adapter for arm manipulation
- Skill execution checkpointing
- Retry and circuit-breaker patterns

---

## [0.1.0] - 2026-01-15

### Added
- Initial release — apyrobo MVP
- Skill graph, SkillExecutor, safety layer, swarm coordinator
- Observability (metrics, traces), state persistence
- REST API for operations (task submission, scheduling)
- Preflight checker, pilot quickstart guide
- Test coverage: 92% (2076 tests)
