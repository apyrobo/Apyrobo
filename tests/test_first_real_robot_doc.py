"""docs/first-real-robot.md: its links, policy and commands match the code."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from apyrobo.cli import main
from apyrobo.mcp_clients import remote_command
from apyrobo.mcp_server import WATCHDOG_INTERVAL_MIN, build_server
from apyrobo.safety.enforcer import POSITION_STALE_MIN_S, SafetyPolicy

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "first-real-robot.md"
TEXT = DOC.read_text(encoding="utf-8")


def blocks(language):
    return re.findall(rf"```{language}\n(.*?)```", TEXT, flags=re.S)


@pytest.fixture
def policy(tmp_path, monkeypatch):
    path = tmp_path / "first-robot.yaml"
    path.write_text(blocks("yaml")[0], encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return path


def call(server, name, arguments):
    return server.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })["result"]


def test_relative_links_point_at_existing_files():
    for target in re.findall(r"\]\((?!https?:)([^)#]+)", TEXT):
        assert (DOC.parent / target).exists(), target


def test_sample_policy_clamps_and_refuses(policy):
    server = build_server(policy_file=policy)
    moved = call(server, "move_to", {"x": 1, "y": 0, "speed": 2.0})
    assert not moved.get("isError")
    report = json.loads(moved["content"][0]["text"])
    assert report["safety_interventions"][0]["enforced"] == 0.2
    assert call(server, "move_to", {"x": 3, "y": 3})["isError"]
    assert call(server, "move_to", {"x": 6, "y": 0})["isError"]


def commands():
    joined = "\n".join(blocks("bash")).replace("\\\n", " ")
    return [line for line in joined.splitlines() if line.startswith("apyrobo ")]


def run_cli(command, monkeypatch):
    monkeypatch.setattr(sys, "argv", shlex.split(command))
    try:
        main()
    except SystemExit as stopped:
        return stopped.code
    return 0


def test_selftest_command_passes_on_the_sample_policy(policy, monkeypatch, capsys):
    selftest = next(c for c in commands() if " selftest " in c)
    assert run_cli(selftest, monkeypatch) in (0, None)
    assert "checks passed" in capsys.readouterr().out


def test_ssh_config_command_keeps_the_policy_on_the_robot(policy, monkeypatch, capsys):
    config = next(c for c in commands() if " config " in c)
    assert run_cli(config, monkeypatch) in (0, None)
    out = capsys.readouterr().out
    remote = json.loads(out[: out.rindex("}") + 1])["mcpServers"]["apyrobo"]["args"][-1]
    assert "--policy-file /home/ubuntu/first-robot.yaml" in remote
    assert "--confirm-moves" in remote


def test_no_rosbridge_note_matches_the_code():
    assert "no rosbridge to install" in TEXT
    assert "`rclpy`" in TEXT
    bridge = ROOT / "apyrobo" / "core" / "ros2_bridge.py"
    assert "import rclpy" in bridge.read_text(encoding="utf-8")
    for source in (ROOT / "apyrobo").rglob("*.py"):
        assert "rosbridge" not in source.read_text(encoding="utf-8"), source


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the remote command is run by a POSIX shell on the robot",
)
def test_a_domain_set_in_the_setup_file_reaches_the_server(tmp_path):
    fake = tmp_path / "apyrobo"
    fake.write_text('#!/bin/sh\necho "domain=$ROS_DOMAIN_ID"\n', encoding="utf-8")
    fake.chmod(0o755)
    setup = tmp_path / "apyrobo-ros.bash"
    setup.write_text("export ROS_DOMAIN_ID=30\n", encoding="utf-8")
    done = subprocess.run(
        remote_command(["--robot", "ros2://myrobot"], "apyrobo", str(setup)),
        shell=True,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "domain=30"


def test_doc_says_it_is_not_a_certified_system_and_keeps_the_e_stop():
    assert "not a certified safety system" in TEXT
    assert "does not replace a hardware e-stop" in TEXT


def test_the_mcp_safety_section_points_to_the_guide():
    mcp = (ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    section = mcp[mcp.index("## What this does and doesn't guarantee") :]
    assert "(first-real-robot.md)" in section


def _bash_lines():
    return [
        [ln.strip() for ln in block.splitlines() if ln.strip()]
        for block in blocks("bash")
    ]


def test_apyrobo_is_installed_from_git_before_the_first_apyrobo_command():
    """PyPI 4.0.0 has no 'apyrobo mcp', so the guide installs from GitHub first."""
    installs, first_command = [], None
    for lines in _bash_lines():
        for line in lines:
            if line.startswith("pip install"):
                installs.append(line)
            if line.startswith("apyrobo ") and first_command is None:
                first_command = line
        if first_command is not None:
            break
    assert first_command is not None and " selftest " in first_command
    assert installs == ['pip install "git+https://github.com/apyrobo/Apyrobo"']
    assert "pip install apyrobo\n" not in TEXT
    assert "4.0.0" in TEXT[: TEXT.index(installs[0])]


def test_every_robot_shell_activates_the_environment_it_installed_into():
    install = next(lines for lines in _bash_lines() if any(
        ln.startswith("pip install") for ln in lines))
    venv = next(ln.split()[-1] for ln in install if ln.startswith("python3 -m venv"))
    assert "--system-site-packages" in " ".join(install), "the venv must see rclpy"
    server = next(lines for lines in _bash_lines() if any(
        ln.startswith("apyrobo mcp --robot ros2://") for ln in lines))
    assert f". {venv}/bin/activate" in server
    setup = next(lines for lines in _bash_lines() if lines[0].startswith(
        "# /home/ubuntu/apyrobo-ros.bash"))
    assert f". {venv.replace('~', '/home/ubuntu')}/bin/activate" in setup
    config = next(c for c in commands() if " config " in c)
    assert "--ssh-setup /home/ubuntu/apyrobo-ros.bash" in config


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the remote command is run by a POSIX shell on the robot",
)
def test_the_setup_file_puts_the_installed_apyrobo_on_the_ssh_path(tmp_path):
    venv_bin = tmp_path / "apyrobo-venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "activate").write_text(f'PATH="{venv_bin}:$PATH"\n', encoding="utf-8")
    fake = venv_bin / "apyrobo"
    fake.write_text('#!/bin/sh\necho "apyrobo $*"\n', encoding="utf-8")
    fake.chmod(0o755)
    setup = tmp_path / "apyrobo-ros.bash"
    setup.write_text(f". {venv_bin}/activate\n", encoding="utf-8")
    done = subprocess.run(
        remote_command(["--robot", "ros2://myrobot"], "apyrobo", str(setup)),
        shell=True,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "apyrobo mcp --robot ros2://myrobot"


def test_collision_monitor_step_follows_the_keepout_step():
    keepout = TEXT.index("## 6. Add a keepout filter")
    monitor = TEXT.index("## 7. Put collision_monitor between Nav2 and the base")
    assert keepout < monitor < TEXT.index("## What APYROBO does not protect against")
    step = TEXT[monitor:]
    assert "docs.nav2.org/jazzy/" in step
    assert "cmd_vel_in_topic" in step and "cmd_vel_out_topic" in step


def test_policy_file_polygons_cover_allowed_areas_too():
    assert "in a `--policy-file`, either may also be a polygon" in TEXT


def test_tested_versions_line_names_the_distro_ci_uses():
    # The Nav2-in-Gazebo CI jobs build docker/Dockerfile.gazebo; the doc must
    # name that image's ROS 2 distro and the actions the bridge sends.
    dockerfile = (ROOT / "docker" / "Dockerfile.gazebo").read_text(encoding="utf-8")
    distro = re.search(r"^FROM ros:(\w+)-", dockerfile, flags=re.M).group(1)
    workflow = (ROOT / ".github" / "workflows" / "integration.yml").read_text(encoding="utf-8")
    assert "--profile gazebo-nav " in workflow
    assert "gz-jazzy" not in workflow
    line = " ".join(TEXT.split("Tested versions:", 1)[1].split("\n\n", 1)[0].split())
    assert f"ROS 2 {distro.capitalize()} only" in line
    assert "docker/Dockerfile.gazebo" in line
    bridge = (ROOT / "apyrobo" / "core" / "ros2_bridge.py").read_text(encoding="utf-8")
    for action in ("NavigateToPose", "ComputePathToPose"):
        assert action in line
        assert f"{action}.Goal()" in bridge


def test_sample_policy_turns_the_drive_time_check_on(policy):
    server = build_server(policy_file=policy)
    status = json.loads(call(server, "robot_status", {})["content"][0]["text"])
    assert status["safety_policy"]["check_zones_during_move"] is True
    interval = status["safety_policy"]["watchdog_interval_s"]
    step = " ".join(TEXT[TEXT.index("## 2. ") : TEXT.index("## 3. ")].split())
    assert f"reports every {interval:g} s" in step
    stale = max(POSITION_STALE_MIN_S, 2 * interval)
    assert f"no odometry has arrived for more than {stale:g} s" in step
    assert SafetyPolicy().check_zones_during_move is False, "the doc says off by default"


def test_keepout_step_says_what_the_drive_time_check_cannot_do():
    step = " ".join(TEXT[TEXT.index("## 6. ") : TEXT.index("## 7. ")].split())
    assert "does not watch the drive" not in TEXT
    assert "only after the robot is already in the zone" in step
    assert "That is the stronger layer" in step


def _measure_your_stop():
    start = TEXT.index("### Measure your stop")
    return " ".join(TEXT[start : TEXT.index("\n## ", start)].split())


def test_measure_your_stop_comes_after_the_first_moves_and_before_ssh():
    section = TEXT.index("### Measure your stop")
    assert TEXT.index("## 4. Start on the robot") < section
    assert TEXT.index("For the first session") < section
    assert section < TEXT.index("## 5. Connect your laptop over ssh")


def test_measure_your_stop_numbers_follow_the_sample_policy_and_the_default(policy):
    server = build_server(policy_file=policy)
    status = json.loads(call(server, "robot_status", {})["content"][0]["text"])
    interval = status["safety_policy"]["watchdog_interval_s"]
    speed = status["safety_policy"]["max_speed_m_s"]
    default = SafetyPolicy().watchdog_interval
    step = _measure_your_stop()
    assert (
        f"with the {interval:g} s in the step 2 file, up to {speed * interval:g} m at "
        f"{speed:g} m/s and {0.5 * interval:g} m at 0.5 m/s"
    ) in step
    assert (
        f"Without that line the interval is {default:g} s, which is "
        f"{0.5 * default:g} m at 0.5 m/s"
    ) in step
    assert f"({WATCHDOG_INTERVAL_MIN:g} s is the shortest)" in step
    assert "`mock://` cannot show this: a mock stops at once" in step


def test_measure_your_stop_reads_the_stop_time_from_the_audit_log(tmp_path):
    log = tmp_path / "stop-test.jsonl"
    server = build_server(audit_log=log)
    assert not call(server, "stop", {}).get("isError")
    line = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert line["tool"] == "stop"
    assert line["stop_received"].endswith("+00:00"), "the doc says the time is UTC"
    assert line["stop_received"] <= line["time"]
    step = _measure_your_stop()
    assert "`stop_received` on the audit log's `stop` line (UTC)" in step
    assert "Do not use that line's `time`" in step


def test_measure_your_stop_command_uses_real_flags(monkeypatch, capsys):
    command = next(c for c in commands() if "--audit-log stop-test.jsonl" in c)
    assert command.startswith("apyrobo mcp --robot ros2://myrobot ")
    assert run_cli("apyrobo mcp --help", monkeypatch) in (0, None)
    help_text = capsys.readouterr().out
    flags = re.findall(r"(--[a-z-]+)", command)
    assert flags
    for flag in flags + ["--check-zones-during-move", "--watchdog-interval"]:
        assert flag in help_text, flag


def test_collision_monitor_step_names_the_clock_mismatch_stop():
    text = " ".join(TEXT.split())
    assert "Robot to stop due to invalid source" in text
    assert "use the same clock" in text
    assert "`use_sim_time` on all of them in simulation" in text
