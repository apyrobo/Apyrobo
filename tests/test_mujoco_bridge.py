"""Tests for the real mujoco:// physics bridge (apyrobo/sim/mujoco_bridge.py).

Everything here steps actual MuJoCo physics — skipped when the mujoco
package isn't installed (`pip install 'apyrobo[mujoco]'`).
"""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("mujoco")

from apyrobo.core.robot import Robot
from apyrobo.core.schemas import CapabilityType, TaskStatus
from apyrobo.sim.mujoco_bridge import MuJoCoBridgeAdapter


@pytest.fixture
def adapter():
    a = MuJoCoBridgeAdapter("test_bot")
    yield a
    a.shutdown()


class TestBridgeBasics:
    def test_discover_via_scheme(self):
        robot = Robot.discover("mujoco://scheme_bot")
        try:
            assert isinstance(robot._adapter, MuJoCoBridgeAdapter)
            assert robot._adapter.get_capabilities().metadata["real_physics"] is True
        finally:
            robot._adapter.shutdown()

    def test_capabilities(self, adapter):
        caps = adapter.get_capabilities()
        types = {c.capability_type for c in caps.capabilities}
        assert {CapabilityType.NAVIGATE, CapabilityType.ROTATE,
                CapabilityType.PICK, CapabilityType.PLACE} <= types
        assert caps.metadata["backend"] == "mujoco"

    def test_move_blocks_until_arrival(self, adapter):
        adapter.move(1.0, 0.5)
        x, y = adapter.get_position()
        assert abs(x - 1.0) < 0.1 and abs(y - 0.5) < 0.1
        assert adapter.is_moving is False

    def test_sim_time_advances_with_travel(self, adapter):
        t0 = adapter.get_health()["sim_time_s"]
        adapter.move(-1.0, 0.0, speed=1.0)
        elapsed = adapter.get_health()["sim_time_s"] - t0
        # 1 m at 1 m/s can't take less than 1 s of *sim* time — physics,
        # not teleportation.
        assert elapsed >= 0.9

    def test_speed_is_capped(self, adapter):
        t0 = adapter.get_health()["sim_time_s"]
        adapter.move(1.0, 0.0, speed=999.0)
        elapsed = adapter.get_health()["sim_time_s"] - t0
        assert elapsed >= 1.0 / adapter.max_speed * 0.8

    def test_rotate(self, adapter):
        yaw0 = adapter.get_orientation()
        adapter.rotate(1.0)
        assert abs(adapter.get_orientation() - yaw0 - 1.0) < 0.1


class TestStopAndLifecycle:
    def test_cross_thread_stop_interrupts_blocking_move(self):
        a = MuJoCoBridgeAdapter("rt_bot", realtime=True)
        try:
            done = {}

            def long_move():
                try:
                    a.move(4.0, 0.0, speed=0.3)
                except RuntimeError as exc:  # a stopped move says so
                    done["error"] = str(exc)
                done["pos"] = a.get_position()

            t = threading.Thread(target=long_move)
            t.start()
            time.sleep(0.4)
            a.stop()
            t.join(timeout=3.0)
            assert not t.is_alive()
            assert done["pos"][0] < 1.0
            assert "stopped by stop()" in done["error"]
        finally:
            a.shutdown()

    def test_commands_fail_fast_when_disconnected(self, adapter):
        adapter.disconnect()
        with pytest.raises(ConnectionError):
            adapter.move(1.0, 1.0)
        with pytest.raises(ConnectionError):
            adapter.gripper_close()

    def test_stop_safe_while_disconnected(self, adapter):
        adapter.disconnect()
        adapter.stop()  # must not raise — the safety-critical path

    def test_reconnect_resumes(self, adapter):
        adapter.disconnect()
        adapter.connect()
        adapter.move(0.3, 0.0)
        assert abs(adapter.get_position()[0] - 0.3) < 0.1


# The package box in assets/pickplace_arena.xml has half-size 0.05 m, so it
# rests on the floor with its centre at ~0.05 m. It spawns at 0.06 m and is
# still settling (dropping, bouncing) when the adapter starts, so a reading taken right after
# construction is not its resting height and must not be the reference.
PACKAGE_REST_Z = 0.05


class TestGrasp:
    def test_grasp_refused_out_of_reach(self, adapter):
        assert adapter.gripper_close() is False  # package is ~1.1 m away

    def test_pick_carry_place(self, adapter):
        adapter.move(0.85, 0.42)
        assert adapter.gripper_close() is True
        # Suction lift: the constraint holds the object off the floor.
        adapter.move(0.5, 0.4)
        assert adapter.object_position()[2] > PACKAGE_REST_Z + 0.03
        adapter.move(-1.0, -0.8)
        assert adapter.gripper_open() is True
        # Let it fall and settle.
        deadline = time.time() + 2.0
        while time.time() < deadline:
            adapter.move(-1.0, -0.8)  # a few extra sim steps
            if abs(adapter.object_position()[2] - PACKAGE_REST_Z) < 0.01:
                break
        px, py, pz = adapter.object_position()
        assert abs(px - (-1.0)) < 0.5 and abs(py - (-0.8)) < 0.5
        assert abs(pz - PACKAGE_REST_Z) < 0.01  # back on the floor


class TestFullPipeline:
    def test_nl_task_delivers_package(self):
        from apyrobo.skills.agent import Agent

        robot = Robot.discover("mujoco://pipeline_bot")
        try:
            agent = Agent(provider="rule")
            result = agent.execute(
                task="deliver package from (0.85, 0.42) to (-1.0, -0.8)",
                robot=robot,
            )
            assert result.status == TaskStatus.COMPLETED
            px, py, _ = robot._adapter.object_position()
            assert abs(px - (-1.0)) < 0.5 and abs(py - (-0.8)) < 0.5
        finally:
            robot._adapter.shutdown()


class TestConformance:
    def test_full_conformance_suite(self):
        from apyrobo.conformance.adapter_checks import run_adapter_checks
        from apyrobo.conformance.report import ConformanceReport

        a = MuJoCoBridgeAdapter("conf_bot")
        try:
            report = ConformanceReport(target="mujoco://conf_bot", kind="adapter")
            run_adapter_checks(a, report)
            must_fails = [
                c for c in report.checks
                if c.level == "MUST" and c.status == "fail"
            ]
            assert report.conformant, f"MUST failures: {must_fails}"
            warnings = [c for c in report.checks if c.status == "warn"]
            assert warnings == [], f"expected 0 warnings: {warnings}"
        finally:
            a.shutdown()


class TestShutdown:
    def test_shutdown_stops_thread_and_is_idempotent(self):
        a = MuJoCoBridgeAdapter("shutdown_bot")
        assert a._thread.is_alive()
        a.shutdown()
        assert not a._thread.is_alive()
        a.shutdown()  # second call is a no-op, not an error

    def test_exit_hook_stops_adapters_never_shut_down(self):
        from apyrobo.sim import mujoco_bridge

        a = MuJoCoBridgeAdapter("forgotten_bot")
        assert a in mujoco_bridge._LIVE_ADAPTERS
        mujoco_bridge._shutdown_all()
        assert not a._thread.is_alive()
        assert a not in mujoco_bridge._LIVE_ADAPTERS

    def test_disconnected_adapter_still_shuts_down(self):
        a = MuJoCoBridgeAdapter("idle_bot")
        a.disconnect()
        time.sleep(0.05)  # physics thread is idling, not stepping
        t = a.get_health()["sim_time_s"]
        time.sleep(0.05)
        assert a.get_health()["sim_time_s"] == t
        a.shutdown()
        assert not a._thread.is_alive()

    def test_process_exits_cleanly_without_explicit_shutdown(self):
        import subprocess
        import sys

        code = (
            "from apyrobo.sim.mujoco_bridge import MuJoCoBridgeAdapter\n"
            "adapters = [MuJoCoBridgeAdapter(f'exit_bot{i}') for i in range(3)]\n"
            "adapters[0].move(0.3, 0.2)\n"
            "adapters[1].disconnect()\n"
            "print('done')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "done"
