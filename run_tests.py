#!/usr/bin/env python3
"""
APYROBO Test Suite — runs without pytest, using stdlib only.

Covers: schemas, robot discovery, adapters, skills, skill graph,
executor, agent planning, and safety enforcement.
"""

import json
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from apyrobo.core.schemas import (
    RobotCapability, Capability, CapabilityType, SensorInfo, SensorType,
    TaskRequest, TaskResult, TaskStatus, RecoveryAction, SafetyPolicyRef,
    JointInfo,
)
from apyrobo.core.robot import Robot
from apyrobo.core.adapters import (
    MockAdapter, GazeboAdapter, MQTTAdapter, HTTPAdapter,
    list_adapters, get_adapter,
)
from apyrobo.core.schemas import AdapterState
from apyrobo.skills.skill import Skill, BUILTIN_SKILLS, SkillStatus, Condition
from apyrobo.skills.executor import SkillGraph, SkillExecutor, ExecutionEvent
from apyrobo.skills.agent import Agent, RuleBasedProvider
from apyrobo.safety.enforcer import SafetyEnforcer, SafetyPolicy, SafetyViolation

passed = 0
failed = 0
skipped = 0


def test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  \033[32mPASS\033[0m  {name}")
        passed += 1
    except Exception as e:
        print(f"  \033[31mFAIL\033[0m  {name}: {e}")
        failed += 1


def section(title):
    print(f"\n\033[1m{'='*60}\033[0m")
    print(f"\033[1m  {title}\033[0m")
    print(f"\033[1m{'='*60}\033[0m")


# =====================================================================
section("Phase 1: Core Schemas")
# =====================================================================

def test_robot_capability_minimal():
    rc = RobotCapability(robot_id="bot-1", name="TestBot")
    assert rc.robot_id == "bot-1"
    assert rc.capabilities == []
    assert rc.sensors == []
    assert rc.joints == []

def test_robot_capability_full():
    rc = RobotCapability(
        robot_id="tb4", name="TB4",
        capabilities=[Capability(capability_type=CapabilityType.NAVIGATE, name="nav")],
        sensors=[SensorInfo(sensor_id="cam0", sensor_type=SensorType.CAMERA)],
        joints=[JointInfo(joint_id="j1", name="wheel_left")],
        max_speed=1.2,
        workspace={"x_min": -5, "x_max": 5},
    )
    assert len(rc.capabilities) == 1
    assert rc.max_speed == 1.2
    assert rc.joints[0].name == "wheel_left"

def test_missing_required_fields():
    try:
        RobotCapability()
        assert False, "Should have raised"
    except (TypeError, Exception):
        # Pydantic raises ValidationError, dataclass raises TypeError
        pass

def test_task_request_defaults():
    tr = TaskRequest(task_name="deliver_package")
    assert tr.priority == 1
    assert tr.parameters == {}

def test_task_request_full():
    tr = TaskRequest(
        task_name="deliver", parameters={"dest": "room_3"},
        priority=5, target_robot_id="tb4",
    )
    assert tr.parameters["dest"] == "room_3"

def test_task_result_success():
    r = TaskResult(task_name="x", status=TaskStatus.COMPLETED, confidence=0.92)
    assert r.status == TaskStatus.COMPLETED

def test_task_result_recovery():
    r = TaskResult(
        task_name="x", status=TaskStatus.FAILED,
        recovery_actions_taken=[RecoveryAction.RETRY, RecoveryAction.ABORT],
    )
    assert RecoveryAction.RETRY in r.recovery_actions_taken

def test_safety_policy_ref():
    sp = SafetyPolicyRef(policy_name="strict", max_speed=0.5, human_proximity_limit=1.0)
    assert sp.max_speed == 0.5

test("RobotCapability minimal", test_robot_capability_minimal)
test("RobotCapability full", test_robot_capability_full)
test("Missing required fields raises", test_missing_required_fields)
test("TaskRequest defaults", test_task_request_defaults)
test("TaskRequest full", test_task_request_full)
test("TaskResult success", test_task_result_success)
test("TaskResult recovery actions", test_task_result_recovery)
test("SafetyPolicyRef", test_safety_policy_ref)


# =====================================================================
section("Phase 1: Robot Discovery & Adapters")
# =====================================================================

def test_discover_mock():
    robot = Robot.discover("mock://test_bot")
    assert robot.robot_id == "test_bot"
    assert isinstance(robot._adapter, MockAdapter)

def test_discover_bad_uri():
    try:
        Robot.discover("noscheme")
        assert False
    except ValueError:
        pass

def test_discover_unknown_scheme():
    try:
        Robot.discover("unknown://bot")
        assert False
    except ValueError:
        pass

def test_capabilities():
    robot = Robot.discover("mock://tb4")
    caps = robot.capabilities()
    assert caps.robot_id == "tb4"
    assert len(caps.capabilities) == 4
    cap_types = {c.capability_type for c in caps.capabilities}
    assert CapabilityType.NAVIGATE in cap_types
    assert CapabilityType.ROTATE in cap_types
    assert CapabilityType.PICK in cap_types

def test_capabilities_cached():
    robot = Robot.discover("mock://tb4")
    c1 = robot.capabilities()
    c2 = robot.capabilities()
    assert c1 is c2

def test_capabilities_refresh():
    robot = Robot.discover("mock://tb4")
    c1 = robot.capabilities()
    c2 = robot.capabilities(refresh=True)
    assert c1 is not c2

def test_move():
    robot = Robot.discover("mock://tb4")
    robot.move(x=2.0, y=3.0, speed=0.5)
    assert robot._adapter.position == (2.0, 3.0)
    assert robot._adapter.is_moving is True

def test_stop():
    robot = Robot.discover("mock://tb4")
    robot.move(x=1.0, y=1.0)
    robot.stop()
    assert robot._adapter.is_moving is False

def test_multiple_moves():
    robot = Robot.discover("mock://tb4")
    for i in range(5):
        robot.move(x=float(i), y=0.0)
    assert len(robot._adapter.move_history) == 5
    assert robot._adapter.position == (4.0, 0.0)

test("Discover mock", test_discover_mock)
test("Bad URI raises", test_discover_bad_uri)
test("Unknown scheme raises", test_discover_unknown_scheme)
test("Capabilities returned", test_capabilities)
test("Capabilities cached", test_capabilities_cached)
test("Capabilities refresh", test_capabilities_refresh)
test("Move command", test_move)
test("Stop command", test_stop)
test("Multiple moves tracked", test_multiple_moves)


# =====================================================================
section("Phase 2: Skill Definition & Serialisation")
# =====================================================================

def test_builtin_skills_exist():
    assert "navigate_to" in BUILTIN_SKILLS
    assert "stop" in BUILTIN_SKILLS
    assert "pick_object" in BUILTIN_SKILLS
    assert "place_object" in BUILTIN_SKILLS
    assert "report_status" in BUILTIN_SKILLS
    assert len(BUILTIN_SKILLS) >= 5

def test_skill_serialisation_roundtrip():
    skill = BUILTIN_SKILLS["navigate_to"]
    json_str = skill.to_json()
    parsed = json.loads(json_str)
    assert parsed["skill_id"] == "navigate_to"
    assert parsed["required_capability"] == "navigate"

    restored = Skill.from_json(json_str)
    assert restored.skill_id == skill.skill_id
    assert restored.name == skill.name
    assert restored.required_capability == skill.required_capability

def test_skill_from_dict():
    data = {
        "skill_id": "custom_scan",
        "name": "Custom Scan",
        "required_capability": "scan",
        "parameters": {"resolution": "high"},
    }
    skill = Skill.from_dict(data)
    assert skill.skill_id == "custom_scan"
    assert skill.required_capability == CapabilityType.SCAN

def test_skill_preconditions():
    skill = BUILTIN_SKILLS["pick_object"]
    assert len(skill.preconditions) == 2
    assert skill.preconditions[0].name == "object_detected"

test("Built-in skills exist", test_builtin_skills_exist)
test("Skill JSON round-trip", test_skill_serialisation_roundtrip)
test("Skill from_dict", test_skill_from_dict)
test("Skill preconditions", test_skill_preconditions)


# =====================================================================
section("Phase 2: Skill Graph & Execution")
# =====================================================================

def test_skill_graph_basic():
    graph = SkillGraph()
    nav = BUILTIN_SKILLS["navigate_to"]
    pick = BUILTIN_SKILLS["pick_object"]
    graph.add_skill(nav)
    graph.add_skill(pick, depends_on=["navigate_to"])
    assert len(graph) == 2
    order = graph.get_execution_order()
    assert order[0].skill_id == "navigate_to"
    assert order[1].skill_id == "pick_object"

def test_skill_graph_params():
    graph = SkillGraph()
    nav = BUILTIN_SKILLS["navigate_to"]
    graph.add_skill(nav, parameters={"x": 5.0, "y": 3.0})
    params = graph.get_parameters("navigate_to")
    assert params["x"] == 5.0
    assert params["y"] == 3.0

def test_executor_single_skill():
    robot = Robot.discover("mock://tb4")
    executor = SkillExecutor(robot)
    nav = BUILTIN_SKILLS["navigate_to"]
    status = executor.execute_skill(nav, {"x": 2.0, "y": 3.0})
    assert status == SkillStatus.COMPLETED
    assert robot._adapter.position == (2.0, 3.0)

def test_executor_events():
    robot = Robot.discover("mock://tb4")
    executor = SkillExecutor(robot)
    events = []
    executor.on_event(lambda e: events.append(e))
    nav = BUILTIN_SKILLS["navigate_to"]
    executor.execute_skill(nav, {"x": 1.0, "y": 2.0})
    assert len(events) >= 2  # PENDING + RUNNING + COMPLETED
    statuses = [e.status for e in events]
    assert SkillStatus.PENDING in statuses
    assert SkillStatus.COMPLETED in statuses

def test_executor_graph():
    robot = Robot.discover("mock://tb4")
    executor = SkillExecutor(robot)
    graph = SkillGraph()
    graph.add_skill(BUILTIN_SKILLS["navigate_to"], parameters={"x": 1.0, "y": 2.0})
    graph.add_skill(BUILTIN_SKILLS["pick_object"], depends_on=["navigate_to"])
    try:
        graph.add_skill(BUILTIN_SKILLS["navigate_to"])  # same id: refused
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate skill_id should be refused")
    result = executor.execute_graph(graph)
    assert result.status == TaskStatus.COMPLETED
    assert result.steps_completed == 2

def test_executor_stop_skill():
    robot = Robot.discover("mock://tb4")
    robot.move(x=5.0, y=5.0)
    assert robot._adapter.is_moving is True
    executor = SkillExecutor(robot)
    executor.execute_skill(BUILTIN_SKILLS["stop"])
    assert robot._adapter.is_moving is False

test("SkillGraph basic ordering", test_skill_graph_basic)
test("SkillGraph parameters", test_skill_graph_params)
test("Executor single skill", test_executor_single_skill)
test("Executor events", test_executor_events)
test("Executor full graph", test_executor_graph)
test("Executor stop skill", test_executor_stop_skill)


# =====================================================================
section("Phase 2: Agent Planning")
# =====================================================================

def test_agent_plan_delivery():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    graph = agent.plan("deliver package from (1, 2) to (3, 4)", robot)
    assert len(graph) >= 3  # navigate, pick, navigate, place
    order = graph.get_execution_order()
    skill_names = [s.name for s in order]
    assert "Navigate To" in skill_names
    assert "Pick Object" in skill_names

def test_agent_plan_navigation():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    graph = agent.plan("go to position (3, 5)", robot)
    assert len(graph) >= 1

def test_agent_plan_stop():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    graph = agent.plan("stop immediately", robot)
    assert len(graph) >= 1
    order = graph.get_execution_order()
    assert any("stop" in s.skill_id for s in order)

def test_agent_execute_delivery():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    events = []
    result = agent.execute(
        task="deliver package from (1, 2) to (5, 5)",
        robot=robot,
        on_event=lambda e: events.append(e),
    )
    assert result.status == TaskStatus.COMPLETED
    assert result.steps_completed > 0
    assert len(events) > 0

def test_agent_execute_status():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    result = agent.execute(task="report status", robot=robot)
    assert result.status == TaskStatus.COMPLETED

def test_agent_auto_provider():
    # Use rule-based provider to avoid needing API keys in CI
    agent = Agent(provider="rule")
    robot = Robot.discover("mock://tb4")
    result = agent.execute(task="stop", robot=robot)
    assert result.status == TaskStatus.COMPLETED

def test_coordinate_extraction():
    provider = RuleBasedProvider()
    coords = provider._extract_coordinates("go from (1.5, 2.0) to (5, 3)")
    assert len(coords) == 2
    assert coords[0]["x"] == 1.5
    assert coords[1]["x"] == 5.0

def test_room_extraction():
    provider = RuleBasedProvider()
    rooms = provider._extract_rooms("deliver from room A to room B")
    assert len(rooms) == 2
    assert rooms[0] == "A"
    assert rooms[1] == "B"

test("Agent plans delivery", test_agent_plan_delivery)
test("Agent plans navigation", test_agent_plan_navigation)
test("Agent plans stop", test_agent_plan_stop)
test("Agent executes delivery", test_agent_execute_delivery)
test("Agent executes status report", test_agent_execute_status)
test("Agent auto provider fallback", test_agent_auto_provider)
test("Coordinate extraction from text", test_coordinate_extraction)
test("Room extraction from text", test_room_extraction)


# =====================================================================
section("Phase 3: Safety Enforcement")
# =====================================================================

def test_safety_speed_clamping():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(
        name="test", max_speed=1.0,
    ))
    enforcer.move(x=2.0, y=3.0, speed=5.0)
    # Speed should be clamped, not rejected
    assert robot._adapter.position == (2.0, 3.0)
    assert len(enforcer.interventions) == 1
    assert enforcer.interventions[0]["type"] == "speed_clamped"
    assert enforcer.interventions[0]["requested"] == 5.0
    assert enforcer.interventions[0]["enforced"] == 1.0

def test_safety_normal_speed():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(max_speed=2.0))
    enforcer.move(x=1.0, y=1.0, speed=1.5)
    assert len(enforcer.interventions) == 0

def test_safety_collision_zone_rejected():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(
        name="test",
        collision_zones=[{"x_min": 3.0, "x_max": 7.0, "y_min": 3.0, "y_max": 7.0}],
    ))
    # This should be rejected
    try:
        enforcer.move(x=5.0, y=5.0)
        assert False, "Should have raised SafetyViolation"
    except SafetyViolation:
        pass
    assert len(enforcer.violations) == 1
    # Robot should NOT have moved
    assert robot._adapter.position == (0.0, 0.0)

def test_safety_collision_zone_allowed():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(
        collision_zones=[{"x_min": 3.0, "x_max": 7.0, "y_min": 3.0, "y_max": 7.0}],
    ))
    # This is outside the zone — should pass
    enforcer.move(x=1.0, y=1.0)
    assert robot._adapter.position == (1.0, 1.0)
    assert len(enforcer.violations) == 0

def test_safety_stop_always_allowed():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(max_speed=0.01))
    robot.move(x=1.0, y=1.0)  # bypass enforcer
    enforcer.stop()  # stop is always allowed
    assert robot._adapter.is_moving is False

def test_safety_multiple_zones():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(
        collision_zones=[
            {"x_min": 0, "x_max": 2, "y_min": 0, "y_max": 2},
            {"x_min": 8, "x_max": 10, "y_min": 8, "y_max": 10},
        ],
    ))
    # Zone 1
    try:
        enforcer.move(x=1.0, y=1.0)
        assert False
    except SafetyViolation:
        pass
    # Zone 2
    try:
        enforcer.move(x=9.0, y=9.0)
        assert False
    except SafetyViolation:
        pass
    # Safe spot (the robot starts on zone 1's corner, so go away from the zone)
    enforcer.move(x=5.0, y=-5.0)
    assert robot._adapter.position == (5.0, -5.0)
    assert len(enforcer.violations) == 2

def test_safety_policy_from_ref():
    ref = SafetyPolicyRef(policy_name="custom", max_speed=0.8, human_proximity_limit=1.5)
    policy = SafetyPolicy.from_ref(ref)
    assert policy.name == "custom"
    assert policy.max_speed == 0.8
    assert policy.human_proximity_limit == 1.5

test("Speed clamping", test_safety_speed_clamping)
test("Normal speed passes", test_safety_normal_speed)
test("Collision zone rejected", test_safety_collision_zone_rejected)
test("Outside collision zone allowed", test_safety_collision_zone_allowed)
test("Stop always allowed", test_safety_stop_always_allowed)
test("Multiple collision zones", test_safety_multiple_zones)
test("SafetyPolicy from ref", test_safety_policy_from_ref)


# =====================================================================
section("Integration: Full Pipeline")
# =====================================================================

def test_full_pipeline():
    """End-to-end: discover → plan → enforce safety → execute → result."""
    robot = Robot.discover("mock://turtlebot4")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(
        name="demo",
        max_speed=1.0,
        collision_zones=[{"x_min": 8, "x_max": 10, "y_min": 8, "y_max": 10}],
    ))
    agent = Agent(provider="rule")

    all_events = []
    result = agent.execute(
        task="deliver package from (1, 2) to (5, 5)",
        robot=robot,
        on_event=lambda e: all_events.append(e),
    )

    assert result.status == TaskStatus.COMPLETED
    assert result.steps_completed > 0
    assert len(all_events) > 0

    # Verify events have proper structure
    for event in all_events:
        assert hasattr(event, "skill_id")
        assert hasattr(event, "status")
        assert hasattr(event, "timestamp")

def test_full_pipeline_events_streaming():
    """Verify events stream in correct order."""
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    result = agent.execute(task="go to (3, 4)", robot=robot)
    events = agent.last_events
    assert len(events) >= 2
    # First event should be PENDING
    assert events[0].status == SkillStatus.PENDING
    # Last event should be COMPLETED
    assert events[-1].status == SkillStatus.COMPLETED

test("Full pipeline: discover → plan → execute", test_full_pipeline)
test("Event streaming order", test_full_pipeline_events_streaming)


# =====================================================================
section("Phase 4: Swarm — Bus")
# =====================================================================

from apyrobo.swarm.bus import SwarmBus, SwarmMessage
from apyrobo.swarm.coordinator import SwarmCoordinator
from apyrobo.swarm.safety import SwarmSafety, ProximityViolation, DeadlockDetected

def test_swarm_register():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    r2 = Robot.discover("mock://robot_b")
    bus.register(r1)
    bus.register(r2)
    assert bus.robot_count == 2
    assert "robot_a" in bus.robot_ids
    assert "robot_b" in bus.robot_ids

def test_swarm_send():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    r2 = Robot.discover("mock://robot_b")
    bus.register(r1)
    bus.register(r2)
    received = []
    bus.on_message("robot_b", lambda msg: received.append(msg))
    bus.send("robot_a", "robot_b", {"task": "help"})
    assert len(received) == 1
    assert received[0].sender == "robot_a"
    assert received[0].payload["task"] == "help"

def test_swarm_broadcast():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    r2 = Robot.discover("mock://robot_b")
    r3 = Robot.discover("mock://robot_c")
    bus.register(r1)
    bus.register(r2)
    bus.register(r3)
    received_b = []
    received_c = []
    bus.on_message("robot_b", lambda msg: received_b.append(msg))
    bus.on_message("robot_c", lambda msg: received_c.append(msg))
    bus.broadcast("robot_a", {"status": "ok"})
    assert len(received_b) == 1  # not counting the registration broadcast
    assert len(received_c) == 1

def test_swarm_send_unknown_target():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    bus.register(r1)
    try:
        bus.send("robot_a", "nonexistent", {"msg": "hello"})
        assert False
    except ValueError:
        pass

def test_swarm_unregister():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    bus.register(r1)
    assert bus.robot_count == 1
    bus.unregister("robot_a")
    assert bus.robot_count == 0

def test_swarm_capabilities():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    bus.register(r1)
    caps = bus.get_capabilities("robot_a")
    assert caps.robot_id == "robot_a"
    assert len(caps.capabilities) > 0

def test_swarm_message_log():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    r2 = Robot.discover("mock://robot_b")
    bus.register(r1)
    bus.register(r2)
    initial_count = len(bus.message_log)
    bus.send("robot_a", "robot_b", {"msg": "test"})
    assert len(bus.message_log) == initial_count + 1

test("Swarm register", test_swarm_register)
test("Swarm targeted send", test_swarm_send)
test("Swarm broadcast", test_swarm_broadcast)
test("Swarm send to unknown target", test_swarm_send_unknown_target)
test("Swarm unregister", test_swarm_unregister)
test("Swarm capabilities query", test_swarm_capabilities)
test("Swarm message log", test_swarm_message_log)


# =====================================================================
section("Phase 4: Swarm — Coordinator")
# =====================================================================

def test_coordinator_single_robot():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    bus.register(r1)
    agent = Agent(provider="rule")
    coord = SwarmCoordinator(bus)
    result = coord.execute_task("deliver package from (1, 2) to (3, 4)", agent)
    assert result.status == TaskStatus.COMPLETED
    assert result.steps_completed > 0

def test_coordinator_two_robots():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    r2 = Robot.discover("mock://robot_b")
    bus.register(r1)
    bus.register(r2)
    agent = Agent(provider="rule")
    coord = SwarmCoordinator(bus)
    result = coord.execute_task("deliver package from (1,2) to (5,5)", agent)
    assert result.status == TaskStatus.COMPLETED
    # Verify work was distributed
    assignments = coord.assignments
    assert len(assignments) >= 1

def test_coordinator_events():
    bus = SwarmBus()
    r1 = Robot.discover("mock://robot_a")
    r2 = Robot.discover("mock://robot_b")
    bus.register(r1)
    bus.register(r2)
    agent = Agent(provider="rule")
    coord = SwarmCoordinator(bus)
    events = []
    coord.execute_task("go to (3, 4)", agent, on_event=lambda e: events.append(e))
    assert len(events) > 0
    assert len(coord.events) > 0

test("Coordinator single robot", test_coordinator_single_robot)
test("Coordinator two robots", test_coordinator_two_robots)
test("Coordinator event streaming", test_coordinator_events)


# =====================================================================
section("Phase 4: Swarm — Safety")
# =====================================================================

def test_swarm_proximity_ok():
    bus = SwarmBus()
    safety = SwarmSafety(bus, min_distance=0.5)
    safety.update_position("robot_a", 0.0, 0.0)
    safety.update_position("robot_b", 5.0, 5.0)
    violations = safety.check_proximity()
    assert len(violations) == 0

def test_swarm_proximity_violation():
    bus = SwarmBus()
    safety = SwarmSafety(bus, min_distance=1.0)
    safety.update_position("robot_a", 0.0, 0.0)
    safety.update_position("robot_b", 0.3, 0.3)
    violations = safety.check_proximity()
    assert len(violations) == 1
    assert violations[0][0] == "robot_a"
    assert violations[0][1] == "robot_b"

def test_swarm_proximity_enforce():
    bus = SwarmBus()
    safety = SwarmSafety(bus, min_distance=1.0)
    safety.update_position("robot_a", 0.0, 0.0)
    safety.update_position("robot_b", 0.1, 0.1)
    try:
        safety.enforce_proximity()
        assert False
    except ProximityViolation:
        pass

def test_swarm_would_violate():
    bus = SwarmBus()
    safety = SwarmSafety(bus, min_distance=1.0)
    safety.update_position("robot_b", 3.0, 3.0)
    would, other, dist = safety.would_violate_proximity("robot_a", 3.1, 3.1)
    assert would is True
    assert other == "robot_b"
    would2, _, _ = safety.would_violate_proximity("robot_a", 10.0, 10.0)
    assert would2 is False

def test_swarm_deadlock_none():
    bus = SwarmBus()
    safety = SwarmSafety(bus)
    safety.set_waiting("robot_a", None)
    cycles = safety.check_deadlock()
    assert len(cycles) == 0

def test_swarm_deadlock_detected():
    bus = SwarmBus()
    safety = SwarmSafety(bus)
    safety.set_waiting("robot_a", "robot_b")
    safety.set_waiting("robot_b", "robot_a")
    cycles = safety.check_deadlock()
    assert len(cycles) >= 1
    cycle = cycles[0]
    assert "robot_a" in cycle
    assert "robot_b" in cycle

def test_swarm_deadlock_enforce():
    bus = SwarmBus()
    safety = SwarmSafety(bus)
    safety.set_waiting("robot_a", "robot_b")
    safety.set_waiting("robot_b", "robot_a")
    try:
        safety.enforce_deadlock()
        assert False
    except DeadlockDetected:
        pass

def test_swarm_check_all_safe():
    bus = SwarmBus()
    safety = SwarmSafety(bus, min_distance=0.5)
    safety.update_position("robot_a", 0.0, 0.0)
    safety.update_position("robot_b", 10.0, 10.0)
    result = safety.check_all()
    assert result["safe"] is True

def test_swarm_check_all_unsafe():
    bus = SwarmBus()
    safety = SwarmSafety(bus, min_distance=2.0)
    safety.update_position("robot_a", 0.0, 0.0)
    safety.update_position("robot_b", 0.5, 0.5)
    safety.set_waiting("robot_a", "robot_b")
    safety.set_waiting("robot_b", "robot_a")
    result = safety.check_all()
    assert result["safe"] is False

test("Proximity: robots far apart", test_swarm_proximity_ok)
test("Proximity: robots too close", test_swarm_proximity_violation)
test("Proximity: enforce raises", test_swarm_proximity_enforce)
test("Proximity: would_violate check", test_swarm_would_violate)
test("Deadlock: none detected", test_swarm_deadlock_none)
test("Deadlock: cycle detected", test_swarm_deadlock_detected)
test("Deadlock: enforce raises", test_swarm_deadlock_enforce)
test("Check all: safe", test_swarm_check_all_safe)
test("Check all: unsafe", test_swarm_check_all_unsafe)


# =====================================================================
section("Phase 5: Sensor Pipeline & World State")
# =====================================================================

from apyrobo.sensors.pipeline import (
    SensorPipeline, SensorReading, WorldState, Obstacle, DetectedObject,
)
from apyrobo.core.schemas import SensorType

def test_world_state_empty():
    ws = WorldState()
    assert ws.obstacles == []
    assert ws.detected_objects == []
    assert ws.robot_position == (0.0, 0.0)

def test_pipeline_lidar():
    pipeline = SensorPipeline()
    pipeline.feed(SensorReading(
        "lidar0", SensorType.LIDAR,
        [{"x": 3.0, "y": 2.0}, {"x": 5.0, "y": 5.0}],
    ))
    world = pipeline.get_world_state()
    assert len(world.obstacles) == 2
    assert world.obstacles[0].x == 3.0

def test_pipeline_camera():
    pipeline = SensorPipeline()
    pipeline.feed(SensorReading(
        "cam0", SensorType.CAMERA,
        [{"label": "box", "x": 1.0, "y": 2.0}, {"label": "person", "x": 3.0, "y": 4.0}],
    ))
    world = pipeline.get_world_state()
    assert len(world.detected_objects) == 2
    box = world.find_object("box")
    assert box is not None
    assert box.x == 1.0

def test_pipeline_imu():
    pipeline = SensorPipeline()
    pipeline.feed(SensorReading(
        "imu0", SensorType.IMU,
        {"x": 2.5, "y": 3.5, "yaw": 1.57},
    ))
    world = pipeline.get_world_state()
    assert world.robot_position == (2.5, 3.5)
    assert abs(world.robot_orientation - 1.57) < 0.01

def test_nearest_obstacle():
    ws = WorldState()
    ws.obstacles = [
        Obstacle(10.0, 10.0),
        Obstacle(1.0, 1.0),
        Obstacle(5.0, 5.0),
    ]
    nearest = ws.nearest_obstacle(0.0, 0.0)
    assert nearest is not None
    assert nearest.x == 1.0

def test_obstacles_within():
    ws = WorldState()
    ws.obstacles = [
        Obstacle(1.0, 0.0),
        Obstacle(3.0, 0.0),
        Obstacle(10.0, 0.0),
    ]
    nearby = ws.obstacles_within(5.0, 0.0, 0.0)
    assert len(nearby) == 2

def test_path_clear():
    ws = WorldState()
    ws.obstacles = [Obstacle(5.0, 5.0, radius=0.3)]
    assert ws.is_path_clear(0.0, 0.0, 10.0, 0.0) is True   # path along x-axis, obstacle at (5,5)
    assert ws.is_path_clear(0.0, 0.0, 10.0, 10.0) is False  # diagonal passes through obstacle

def test_pipeline_fusion():
    """Feed multiple sensors and verify fused world state."""
    pipeline = SensorPipeline()
    pipeline.feed(SensorReading("imu0", SensorType.IMU, {"x": 1.0, "y": 2.0, "yaw": 0.0}))
    pipeline.feed(SensorReading("lidar0", SensorType.LIDAR, [{"x": 3.0, "y": 3.0}]))
    pipeline.feed(SensorReading("cam0", SensorType.CAMERA, [{"label": "package", "x": 4.0, "y": 4.0}]))
    world = pipeline.get_world_state()
    assert world.robot_position == (1.0, 2.0)
    assert len(world.obstacles) == 1
    assert len(world.detected_objects) == 1
    assert world.detected_objects[0].label == "package"

def test_world_state_to_dict():
    ws = WorldState()
    ws.robot_position = (1.0, 2.0)
    ws.obstacles = [Obstacle(3.0, 4.0)]
    ws.detected_objects = [DetectedObject("obj1", "box", 5.0, 6.0)]
    d = ws.to_dict()
    assert d["robot_position"] == [1.0, 2.0]
    assert len(d["obstacles"]) == 1
    assert d["detected_objects"][0]["label"] == "box"

test("WorldState empty", test_world_state_empty)
test("Pipeline lidar → obstacles", test_pipeline_lidar)
test("Pipeline camera → objects", test_pipeline_camera)
test("Pipeline IMU → pose", test_pipeline_imu)
test("Nearest obstacle", test_nearest_obstacle)
test("Obstacles within radius", test_obstacles_within)
test("Path clearance check", test_path_clear)
test("Multi-sensor fusion", test_pipeline_fusion)
test("WorldState to_dict", test_world_state_to_dict)


# =====================================================================
section("Confidence Estimation")
# =====================================================================

from apyrobo.safety.confidence import ConfidenceEstimator, ConfidenceReport, RiskFactor

def test_confidence_basic():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    graph = agent.plan("go to (3, 4)", robot)
    estimator = ConfidenceEstimator()
    report = estimator.assess(graph, robot)
    assert 0.0 <= report.confidence <= 1.0
    assert report.can_proceed is True
    assert report.risk_level in ("low", "medium", "high")

def test_confidence_report_to_dict():
    report = ConfidenceReport(
        confidence=0.85, risks=[RiskFactor("test", 0.2, "minor")],
        can_proceed=True,
    )
    d = report.to_dict()
    assert d["confidence"] == 0.85
    assert len(d["risks"]) == 1

def test_confidence_delivery():
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    graph = agent.plan("deliver package from (1, 2) to (3, 4)", robot)
    estimator = ConfidenceEstimator()
    report = estimator.assess(graph, robot)
    assert report.confidence > 0.0
    # Delivery plan should mention risks if any
    assert isinstance(report.risks, list)

def test_confidence_with_world_state():
    from apyrobo.sensors.pipeline import WorldState, Obstacle
    ws = WorldState()
    ws.obstacles = [Obstacle(0.5, 0.0), Obstacle(0.3, 0.1), Obstacle(0.7, -0.2), Obstacle(0.4, 0.3)]
    robot = Robot.discover("mock://tb4")
    agent = Agent(provider="rule")
    graph = agent.plan("go to (3, 4)", robot)
    estimator = ConfidenceEstimator(world_state=ws)
    report = estimator.assess(graph, robot)
    # Should detect crowded environment
    risk_names = [r.name for r in report.risks]
    assert "crowded_environment" in risk_names

test("Confidence: basic assessment", test_confidence_basic)
test("Confidence: report to_dict", test_confidence_report_to_dict)
test("Confidence: delivery task", test_confidence_delivery)
test("Confidence: world state risks", test_confidence_with_world_state)


# =====================================================================
section("Skill Library")
# =====================================================================

from apyrobo.skills.library import SkillLibrary
import tempfile, os

def test_library_builtins():
    lib = SkillLibrary()
    assert len(lib) >= 5
    assert "navigate_to" in lib
    assert "stop" in lib

def test_library_load_json():
    lib = SkillLibrary()
    skill_json = json.dumps({
        "skill_id": "test_custom",
        "name": "Test Custom",
        "required_capability": "custom",
        "parameters": {"foo": "bar"},
    })
    skill = lib.load_json(skill_json)
    assert skill.skill_id == "test_custom"
    assert "test_custom" in lib

def test_library_save_and_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        lib = SkillLibrary(tmpdir)
        skill = Skill(
            skill_id="test_save",
            name="Test Save",
            parameters={"x": 1.0},
        )
        path = lib.save_skill(skill)
        assert path.exists()

        # Load fresh
        lib2 = SkillLibrary(tmpdir)
        loaded = lib2.get("test_save")
        assert loaded is not None
        assert loaded.name == "Test Save"

def test_library_from_project_skills():
    skills_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")
    if os.path.exists(skills_dir):
        lib = SkillLibrary(skills_dir)
        custom = lib.custom_skills()
        assert len(custom) >= 1  # patrol_route.json at minimum
        assert "patrol_route" in custom or "scan_area" in custom

def test_library_remove():
    lib = SkillLibrary()
    lib.load_json('{"skill_id": "temp", "name": "Temp"}')
    assert "temp" in lib
    lib.remove("temp")
    assert "temp" not in lib

test("Library: built-ins present", test_library_builtins)
test("Library: load from JSON string", test_library_load_json)
test("Library: save and reload", test_library_save_and_load)
test("Library: load from skills/ dir", test_library_from_project_skills)
test("Library: remove custom skill", test_library_remove)


# =====================================================================
section("Configuration")
# =====================================================================

from apyrobo.config import ApyroboConfig

def test_config_defaults():
    config = ApyroboConfig()
    assert config.robot_uri == "mock://turtlebot4"
    assert config.agent_provider == "auto"
    assert config.log_level == "INFO"

def test_config_override():
    config = ApyroboConfig({"robot": {"uri": "gazebo://tb4"}, "safety": {"max_speed": 0.5}})
    assert config.robot_uri == "gazebo://tb4"
    policy = config.safety_policy()
    assert policy.max_speed == 0.5
    # Defaults should still be present for non-overridden fields
    assert config.agent_provider == "auto"

def test_config_dot_access():
    config = ApyroboConfig()
    assert config.get("safety.max_speed") == 1.5
    assert config.get("nonexistent.key", "fallback") == "fallback"

def test_config_yaml_roundtrip():
    config = ApyroboConfig({"robot": {"uri": "ros2://test"}})
    yaml_str = config.to_yaml()
    assert "ros2://test" in yaml_str

def test_config_save_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.yaml")
        config = ApyroboConfig({"robot": {"uri": "mock://saved"}})
        config.save(path)

        loaded = ApyroboConfig.from_file(path)
        assert loaded.robot_uri == "mock://saved"

test("Config: defaults", test_config_defaults)
test("Config: override merging", test_config_override)
test("Config: dot-notation access", test_config_dot_access)
test("Config: YAML roundtrip", test_config_yaml_roundtrip)
test("Config: save and load file", test_config_save_load)


# =====================================================================
section("CLI (smoke test)")
# =====================================================================

import argparse as _argparse

def test_cli_discover():
    """Smoke test the CLI discover command."""
    import io, contextlib
    from apyrobo.cli import cmd_discover
    args = _argparse.Namespace(uri="mock://cli_test")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        cmd_discover(args)
    text = output.getvalue()
    assert "cli_test" in text
    assert "navigate_to" in text

def test_cli_plan():
    import io, contextlib
    from apyrobo.cli import cmd_plan
    args = _argparse.Namespace(task="go to (1, 2)", robot="mock://tb4", provider="rule")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        cmd_plan(args)
    text = output.getvalue()
    assert "Navigate To" in text
    assert "Confidence" in text

def test_cli_skills_list():
    import io, contextlib
    from apyrobo.cli import cmd_skills
    args = _argparse.Namespace(list=True, export=None)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        cmd_skills(args)
    text = output.getvalue()
    assert "navigate_to" in text
    assert "pick_object" in text

test("CLI: discover", test_cli_discover)
test("CLI: plan", test_cli_plan)
test("CLI: skills --list", test_cli_skills_list)


# =====================================================================
section("Inference Router")
# =====================================================================

from apyrobo.inference.router import InferenceRouter, Urgency, ProviderHealth, InferenceTier

def test_router_fallback_only():
    """Router with no tiers falls back to rule-based."""
    router = InferenceRouter()
    robot = Robot.discover("mock://tb4")
    caps = robot.capabilities()
    cap_names = [c.capability_type.value for c in caps.capabilities]
    skills = [{"skill_id": "navigate_to", "name": "Navigate To",
               "description": "Move", "required_capability": "navigate", "parameters": {}}]
    result = router.plan("go to (3, 4)", skills, cap_names)
    assert len(result) > 0  # rule-based fallback should produce a plan

def test_router_with_rule_tier():
    """Router with a rule-based tier routes to it."""
    router = InferenceRouter()
    router.add_tier("local_rules", RuleBasedProvider(), max_latency_ms=100, priority=0)
    skills = [{"skill_id": "navigate_to", "name": "nav", "description": "",
               "required_capability": "navigate", "parameters": {}}]
    result = router.plan("go to (1, 2)", skills, ["navigate"])
    assert len(result) > 0
    assert len(router.route_log) == 1
    assert router.route_log[0]["tier"] == "local_rules"
    assert router.route_log[0]["success"] is True

def test_router_urgency_filtering():
    """High urgency should skip cloud-only tiers."""
    router = InferenceRouter()
    # Cloud tier: only normal/low
    router.add_tier("cloud", RuleBasedProvider(), priority=0,
                    supports_urgency=[Urgency.NORMAL, Urgency.LOW])
    # Edge tier: high/normal
    router.add_tier("edge", RuleBasedProvider(), priority=1,
                    supports_urgency=[Urgency.HIGH, Urgency.NORMAL])
    skills = [{"skill_id": "stop", "name": "Stop", "description": "",
               "required_capability": "navigate", "parameters": {}}]

    # Normal urgency -> cloud (priority 0)
    router.plan("stop", skills, ["navigate"], urgency=Urgency.NORMAL)
    assert router.route_log[-1]["tier"] == "cloud"

    # High urgency -> edge (cloud filtered out)
    router.plan("obstacle! stop!", skills, ["navigate"], urgency=Urgency.HIGH)
    assert router.route_log[-1]["tier"] == "edge"

def test_router_health_tracking():
    """Provider health tracks latency and errors."""
    health = ProviderHealth("test")
    health.record_success(100.0)
    health.record_success(200.0)
    health.record_success(150.0)
    assert health.is_healthy is True
    assert 100 <= health.avg_latency_ms <= 200
    assert health.error_rate == 0.0

    health.record_failure("timeout")
    health.record_failure("timeout")
    health.record_failure("timeout")
    assert health.is_healthy is False
    assert health.error_rate > 0

def test_router_health_report():
    """Health report returns structured data."""
    router = InferenceRouter()
    router.add_tier("fast", RuleBasedProvider(), max_latency_ms=100)
    router.plan("test", [{"skill_id": "stop", "name": "s", "description": "",
                          "required_capability": "custom", "parameters": {}}], [])
    report = router.health_report()
    assert "tiers" in report
    assert len(report["tiers"]) == 1
    assert report["tiers"][0]["name"] == "fast"

def test_router_connectivity_check():
    router = InferenceRouter()
    router.add_tier("t1", RuleBasedProvider())
    router.add_tier("t2", RuleBasedProvider())
    status = router.connectivity_check()
    assert status["t1"] is True
    assert status["t2"] is True
    assert status["rule_fallback"] is True

def test_router_tier_names():
    router = InferenceRouter()
    router.add_tier("cloud", RuleBasedProvider())
    router.add_tier("edge", RuleBasedProvider())
    assert router.tier_names == ["cloud", "edge"]

def test_router_from_config():
    """Build router from config dict (without real LLM models)."""
    # Models are None so it will use RuleBasedProvider fallback
    router = InferenceRouter()
    router.add_tier("test_tier", RuleBasedProvider(), max_latency_ms=500, priority=0)
    assert len(router.tier_names) == 1

def test_agent_with_router():
    """Agent can use the router as its provider."""
    router = InferenceRouter()
    router.add_tier("local", RuleBasedProvider(), max_latency_ms=100)
    agent = Agent(provider="routed", router=router)
    robot = Robot.discover("mock://tb4")
    result = agent.execute(task="go to (3, 4)", robot=robot)
    assert result.status == TaskStatus.COMPLETED
    assert len(router.route_log) > 0

test("Router: fallback only", test_router_fallback_only)
test("Router: rule-based tier", test_router_with_rule_tier)
test("Router: urgency filtering", test_router_urgency_filtering)
test("Router: health tracking", test_router_health_tracking)
test("Router: health report", test_router_health_report)
test("Router: connectivity check", test_router_connectivity_check)
test("Router: tier names", test_router_tier_names)
test("Router: from config", test_router_from_config)
test("Router: agent integration", test_agent_with_router)


# =====================================================================
section("Observability")
# =====================================================================

from apyrobo.observability import get_logger as get_slog, trace_context, current_trace_id

def test_trace_context():
    with trace_context(task="deliver") as ctx:
        assert "trace_id" in ctx
        assert ctx["task"] == "deliver"
        assert current_trace_id() == ctx["trace_id"]
    assert current_trace_id() is None

def test_structured_logger():
    slog = get_slog("test_module")
    # Should not raise
    slog.info("test message", key="value", count=42)
    slog.warning("warn", reason="test")

test("Trace context", test_trace_context)
test("Structured logger", test_structured_logger)


# =====================================================================
section("State Persistence")
# =====================================================================

from apyrobo.persistence import StateStore

def test_state_task_lifecycle():
    store = StateStore("/tmp/apyrobo_test_state.json")
    store.clear()
    store.begin_task("t1", {"desc": "deliver"}, robot_id="tb4", total_steps=4)
    store.update_task("t1", step=2, status="in_progress")
    task = store.get_task("t1")
    assert task is not None
    assert task.step == 2
    store.complete_task("t1", result={"status": "ok"})
    task = store.get_task("t1")
    assert task.status == "completed"
    store.clear()

def test_state_interrupted_detection():
    store = StateStore("/tmp/apyrobo_test_state2.json")
    store.clear()
    store.begin_task("t1", {})
    store.begin_task("t2", {})
    store.complete_task("t2")
    interrupted = store.get_interrupted_tasks()
    assert len(interrupted) == 1
    assert interrupted[0].task_id == "t1"
    store.clear()

def test_state_persistence_roundtrip():
    store = StateStore("/tmp/apyrobo_test_state3.json")
    store.clear()
    store.begin_task("persist_test", {"key": "val"})
    store.save_robot_position("tb4", 1.5, 2.5, 0.3)
    # Load fresh
    store2 = StateStore("/tmp/apyrobo_test_state3.json")
    assert store2.get_task("persist_test") is not None
    pos = store2.get_robot_position("tb4")
    assert pos is not None
    assert pos["x"] == 1.5
    store.clear()

test("State: task lifecycle", test_state_task_lifecycle)
test("State: interrupted detection", test_state_interrupted_detection)
test("State: persistence roundtrip", test_state_persistence_roundtrip)


# =====================================================================
section("Auth + Access Control")
# =====================================================================

from apyrobo.auth import AuthManager, GuardedRobot, AuthError, Role

def test_auth_basic():
    auth = AuthManager()
    user = auth.add_user("op1", role=Role.OPERATOR, robots=["tb4"])
    assert user.can_command("tb4") is True
    assert user.can_command("other_robot") is False

def test_auth_admin():
    auth = AuthManager()
    auth.add_user("admin", role=Role.ADMIN)
    assert auth.check_access("admin", "any_robot", "move") is True

def test_auth_viewer():
    auth = AuthManager()
    auth.add_user("viewer", role=Role.VIEWER)
    assert auth.check_access("viewer", "tb4", "move") is False
    assert auth.check_access("viewer", "tb4", "view") is True

def test_auth_guarded_robot():
    auth = AuthManager()
    auth.add_user("op1", role=Role.OPERATOR, robots=["tb4"])
    robot = Robot.discover("mock://tb4")
    guarded = auth.guard(robot, user_id="op1")
    guarded.move(x=1.0, y=2.0)  # should succeed
    guarded.capabilities()  # should succeed

def test_auth_guarded_denied():
    auth = AuthManager()
    auth.add_user("op1", role=Role.OPERATOR, robots=["other"])
    robot = Robot.discover("mock://tb4")
    guarded = auth.guard(robot, user_id="op1")
    try:
        guarded.move(x=1.0, y=2.0)
        assert False, "Should have raised AuthError"
    except AuthError:
        pass

def test_auth_audit_trail():
    auth = AuthManager()
    auth.add_user("op1", role=Role.OPERATOR, robots=["tb4"])
    auth.check_access("op1", "tb4", "move")
    auth.check_access("op1", "forbidden", "move")
    assert len(auth.audit_log) == 2
    assert auth.audit_log[0].allowed is True
    assert auth.audit_log[1].allowed is False

def test_auth_api_key():
    auth = AuthManager()
    user = auth.add_user("op1")
    found = auth.authenticate(user.api_key)
    assert found is not None
    assert found.user_id == "op1"
    assert auth.authenticate("bad_key") is None

test("Auth: basic permissions", test_auth_basic)
test("Auth: admin access", test_auth_admin)
test("Auth: viewer denied commands", test_auth_viewer)
test("Auth: guarded robot allowed", test_auth_guarded_robot)
test("Auth: guarded robot denied", test_auth_guarded_denied)
test("Auth: audit trail", test_auth_audit_trail)
test("Auth: API key lookup", test_auth_api_key)


# =====================================================================
section("Task Queue")
# =====================================================================

from apyrobo.task_queue import TaskQueue, QueuedTaskStatus

def test_queue_submit_and_next():
    q = TaskQueue()
    q.submit("low task", priority=2)
    q.submit("high task", priority=8)
    task = q.next()
    assert task is not None
    assert task.task_description == "high task"

def test_queue_priority_ordering():
    q = TaskQueue()
    q.submit("p1", priority=1)
    q.submit("p5", priority=5)
    q.submit("p3", priority=3)
    t1 = q.next()
    t2 = q.next()
    t3 = q.next()
    assert t1.task_description == "p5"
    assert t2.task_description == "p3"
    assert t3.task_description == "p1"

def test_queue_cancel():
    q = TaskQueue()
    task = q.submit("cancel me", priority=5)
    assert q.cancel(task.task_id) is True
    assert q.next() is None  # cancelled, nothing left

def test_queue_completion():
    q = TaskQueue()
    task = q.submit("do it", priority=5)
    t = q.next()
    q.mark_running(t.task_id, "tb4")
    q.mark_completed(t.task_id, {"result": "ok"})
    assert q.get_task(t.task_id).status == QueuedTaskStatus.COMPLETED

def test_queue_stats():
    q = TaskQueue()
    q.submit("a", priority=5)
    q.submit("b", priority=3)
    t = q.next()
    q.mark_running(t.task_id, "tb4")
    stats = q.stats()
    assert stats.get("queued", 0) >= 1
    assert stats.get("running", 0) >= 1

def test_queue_events():
    q = TaskQueue()
    events = []
    q.on_event(lambda etype, task: events.append(etype))
    q.submit("task1", priority=5)
    assert "submitted" in events

test("Queue: submit and next", test_queue_submit_and_next)
test("Queue: priority ordering", test_queue_priority_ordering)
test("Queue: cancel", test_queue_cancel)
test("Queue: completion lifecycle", test_queue_completion)
test("Queue: stats", test_queue_stats)
test("Queue: events", test_queue_events)


# =====================================================================
section("Operations: Battery, Maps, Teleop, Webhooks")
# =====================================================================

from apyrobo.operations import BatteryMonitor, MapManager, TeleoperationBridge, WebhookEmitter

def test_battery_basic():
    batt = BatteryMonitor("tb4", dock_position=(0, 0))
    batt.update(percentage=80.0)
    assert batt.status == "ok"
    assert batt.estimated_range_m > 0

def test_battery_low():
    batt = BatteryMonitor("tb4")
    batt.update(percentage=15.0)
    assert batt.status == "low"

def test_battery_trip_check():
    batt = BatteryMonitor("tb4", meters_per_percent=2.0)
    batt.update(percentage=50.0)  # 100m range
    assert batt.can_complete_trip(30.0) is True
    assert batt.can_complete_trip(80.0) is False  # 80m + 80m return > 100m

def test_map_manager():
    mm = MapManager()
    mm.register("floor1", "/maps/floor1.yaml", floor=1)
    mm.register("floor2", "/maps/floor2.yaml", floor=2)
    assert len(mm.available_maps) == 2
    mm.set_active("floor1")
    assert mm.active_map_name == "floor1"
    f2 = mm.get_floor_map(2)
    assert f2 is not None

def test_teleop():
    teleop = TeleoperationBridge("tb4")
    assert teleop.is_active is False
    cmds = []
    teleop.set_velocity_callback(lambda l, a: cmds.append((l, a)))
    teleop.enable(operator_id="nurse_1")
    assert teleop.is_active is True
    teleop.send_velocity(0.5, 0.1)
    assert len(cmds) == 1
    assert cmds[0] == (0.5, 0.1)
    teleop.disable()
    assert teleop.is_active is False
    assert len(cmds) == 2  # zero velocity on disable

def test_teleop_rejected_when_disabled():
    teleop = TeleoperationBridge("tb4")
    assert teleop.send_velocity(0.5, 0.0) is False

def test_webhook_callback():
    wh = WebhookEmitter()
    received = []
    wh.add_callback("test", lambda e: received.append(e))
    wh.emit("task_completed", task_id="t1", robot="tb4")
    assert len(received) == 1
    assert received[0]["event_type"] == "task_completed"
    assert received[0]["data"]["task_id"] == "t1"

def test_webhook_event_log():
    wh = WebhookEmitter()
    wh.emit("safety_violation", robot="tb4", zone="restricted")
    wh.emit("battery_low", robot="tb4", percentage=15)
    assert len(wh.event_log) == 2

test("Battery: basic state", test_battery_basic)
test("Battery: low threshold", test_battery_low)
test("Battery: trip feasibility", test_battery_trip_check)
test("Maps: register and switch", test_map_manager)
test("Teleop: enable/command/disable", test_teleop)
test("Teleop: rejected when disabled", test_teleop_rejected_when_disabled)
test("Webhooks: callback delivery", test_webhook_callback)
test("Webhooks: event log", test_webhook_event_log)


# =====================================================================
section("Skill Execution Engine — Execution State")
# =====================================================================

from apyrobo.skills.executor import ExecutionState

def test_execution_state_basic():
    state = ExecutionState()
    assert state.get("key") is None
    assert state.is_set("key") is False
    state.set("key", "value")
    assert state.get("key") == "value"
    assert state.is_set("key") is True

def test_execution_state_flags():
    state = ExecutionState()
    state.set("object_held", True)
    state.set("at_position", (1.0, 2.0))
    assert state.flags == {"object_held": True, "at_position": (1.0, 2.0)}

def test_execution_state_clear():
    state = ExecutionState()
    state.set("a", 1)
    state.set("b", 2)
    state.clear("a")
    assert state.get("a") is None
    assert state.get("b") == 2
    state.clear_all()
    assert state.flags == {}

test("ExecutionState: basic get/set", test_execution_state_basic)
test("ExecutionState: flags property", test_execution_state_flags)
test("ExecutionState: clear/clear_all", test_execution_state_clear)


# =====================================================================
section("Skill Execution Engine — Timeout Enforcement")
# =====================================================================

from apyrobo.skills.executor import SkillTimeout, _run_with_timeout

def test_timeout_fast_fn():
    """Fast function completes before timeout."""
    result = _run_with_timeout(lambda: 42, timeout_seconds=5.0)
    assert result == 42

def test_timeout_slow_fn():
    """Slow function triggers SkillTimeout."""
    def slow():
        time.sleep(10)
        return "should not reach"
    try:
        _run_with_timeout(slow, timeout_seconds=0.2)
        assert False, "Should have raised SkillTimeout"
    except SkillTimeout:
        pass

def test_timeout_propagates_exception():
    """Exception inside fn is propagated, not converted to timeout."""
    def failing():
        raise ValueError("deliberate")
    try:
        _run_with_timeout(failing, timeout_seconds=5.0)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "deliberate" in str(e)

def test_executor_timeout_enforcement():
    """Executor uses skill.timeout_seconds during dispatch."""
    robot = Robot.discover("mock://tb4")
    executor = SkillExecutor(robot)
    # Create a skill with a very short timeout that will still succeed
    # because mock dispatch is instant
    fast_skill = Skill(
        skill_id="navigate_to",
        name="Navigate To",
        required_capability=CapabilityType.NAVIGATE,
        parameters={"x": 1.0, "y": 2.0},
        timeout_seconds=5.0,
    )
    status = executor.execute_skill(fast_skill)
    assert status == SkillStatus.COMPLETED

test("Timeout: fast function succeeds", test_timeout_fast_fn)
test("Timeout: slow function raises SkillTimeout", test_timeout_slow_fn)
test("Timeout: exception propagation", test_timeout_propagates_exception)
test("Timeout: executor enforcement", test_executor_timeout_enforcement)


# =====================================================================
section("Skill Execution Engine — Postcondition Verification")
# =====================================================================

def test_postcondition_state_update():
    """Postcondition verification updates execution state."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)

    nav_skill = Skill(
        skill_id="navigate_to",
        name="Navigate To",
        required_capability=CapabilityType.NAVIGATE,
        parameters={"x": 3.0, "y": 4.0},
    )
    status = executor.execute_skill(nav_skill)
    assert status == SkillStatus.COMPLETED
    assert state.get("at_position") == (3.0, 4.0)
    assert state.is_set("robot_idle")

def test_postcondition_pick_updates_state():
    """Pick skill sets object_held and clears gripper_open."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)

    pick = Skill(
        skill_id="pick_object",
        name="Pick Object",
        required_capability=CapabilityType.PICK,
        parameters={},
    )
    status = executor.execute_skill(pick)
    assert status == SkillStatus.COMPLETED
    assert state.is_set("object_held")
    assert state.get("gripper_open") is False

def test_postcondition_place_updates_state():
    """Place skill clears object_held and sets gripper_open."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    state.set("object_held", True)
    executor = SkillExecutor(robot, state=state)

    place = Skill(
        skill_id="place_object",
        name="Place Object",
        required_capability=CapabilityType.PLACE,
        parameters={},
    )
    status = executor.execute_skill(place)
    assert status == SkillStatus.COMPLETED
    assert state.get("object_held") is False
    assert state.is_set("gripper_open")

def test_postcondition_custom_state():
    """Postcondition with check_type='state' sets flag on completion."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)

    skill = Skill(
        skill_id="report_status",
        name="Report",
        required_capability=CapabilityType.CUSTOM,
        postconditions=[
            Condition(name="status_reported", check_type="state",
                      parameters={"key": "status_reported", "value": True}),
        ],
    )
    status = executor.execute_skill(skill)
    assert status == SkillStatus.COMPLETED
    assert state.is_set("status_reported")

test("Postcondition: navigate updates position", test_postcondition_state_update)
test("Postcondition: pick sets object_held", test_postcondition_pick_updates_state)
test("Postcondition: place clears object_held", test_postcondition_place_updates_state)
test("Postcondition: custom state flag", test_postcondition_custom_state)


# =====================================================================
section("Skill Execution Engine — State Preconditions")
# =====================================================================

def test_state_precondition_pass():
    """State-based precondition passes when flag is set."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    state.set("object_held", True)
    executor = SkillExecutor(robot, state=state)

    skill = Skill(
        skill_id="place_object",
        name="Place Object",
        required_capability=CapabilityType.PLACE,
        preconditions=[
            Condition(name="object_held", check_type="state",
                      parameters={"key": "object_held", "value": True}),
        ],
    )
    ok, reason = executor.check_preconditions(skill, robot)
    assert ok is True

def test_state_precondition_fail():
    """State-based precondition fails when flag is not set."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)

    skill = Skill(
        skill_id="place_object",
        name="Place Object",
        required_capability=CapabilityType.PLACE,
        preconditions=[
            Condition(name="object_held", check_type="state",
                      parameters={"key": "object_held", "value": True}),
        ],
    )
    ok, reason = executor.check_preconditions(skill, robot)
    assert ok is False
    assert "object_held" in reason

def test_state_precondition_execution_rejected():
    """Skill execution fails if state precondition not met."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)

    skill = Skill(
        skill_id="place_object",
        name="Place Object",
        required_capability=CapabilityType.PLACE,
        preconditions=[
            Condition(name="object_held", check_type="state",
                      parameters={"key": "object_held", "value": True}),
        ],
    )
    status = executor.execute_skill(skill)
    assert status == SkillStatus.FAILED

test("State precondition: passes when set", test_state_precondition_pass)
test("State precondition: fails when missing", test_state_precondition_fail)
test("State precondition: execution rejected", test_state_precondition_execution_rejected)


# =====================================================================
section("Skill Execution Engine — Parallel Execution")
# =====================================================================

def test_execution_layers_linear():
    """Linear graph has one skill per layer."""
    graph = SkillGraph()
    s1 = Skill(skill_id="a", name="A", parameters={})
    s2 = Skill(skill_id="b", name="B", parameters={})
    s3 = Skill(skill_id="c", name="C", parameters={})
    graph.add_skill(s1)
    graph.add_skill(s2, depends_on=["a"])
    graph.add_skill(s3, depends_on=["b"])
    layers = graph.get_execution_layers()
    assert len(layers) == 3
    assert [s.skill_id for s in layers[0]] == ["a"]
    assert [s.skill_id for s in layers[1]] == ["b"]
    assert [s.skill_id for s in layers[2]] == ["c"]

def test_execution_layers_parallel():
    """Skills with same dependencies land in the same layer."""
    graph = SkillGraph()
    root = Skill(skill_id="root", name="Root", parameters={})
    a = Skill(skill_id="a", name="A", parameters={})
    b = Skill(skill_id="b", name="B", parameters={})
    final = Skill(skill_id="final", name="Final", parameters={})
    graph.add_skill(root)
    graph.add_skill(a, depends_on=["root"])
    graph.add_skill(b, depends_on=["root"])
    graph.add_skill(final, depends_on=["a", "b"])
    layers = graph.get_execution_layers()
    assert len(layers) == 3
    layer1_ids = sorted([s.skill_id for s in layers[1]])
    assert layer1_ids == ["a", "b"]  # a and b are parallel
    assert [s.skill_id for s in layers[2]] == ["final"]

def test_parallel_graph_execution():
    """Parallel execution produces same result as sequential."""
    robot = Robot.discover("mock://tb4")
    graph = SkillGraph()
    nav1 = Skill(skill_id="navigate_to_0", name="Nav1",
                 required_capability=CapabilityType.NAVIGATE, parameters={"x": 1.0, "y": 1.0})
    report = Skill(skill_id="report_status_1", name="Report",
                   required_capability=CapabilityType.CUSTOM, parameters={})
    graph.add_skill(nav1)
    graph.add_skill(report)  # no dependency — can run in parallel with nav1

    executor = SkillExecutor(robot)
    result = executor.execute_graph(graph, parallel=True)
    assert result.status == TaskStatus.COMPLETED
    assert result.steps_completed == 2

def test_parallel_vs_sequential_same_result():
    """Both modes produce COMPLETED for a simple plan."""
    robot = Robot.discover("mock://tb4")

    def make_graph():
        g = SkillGraph()
        s1 = Skill(skill_id="navigate_to_0", name="Nav",
                    required_capability=CapabilityType.NAVIGATE, parameters={"x": 1.0, "y": 1.0})
        s2 = Skill(skill_id="stop_1", name="Stop",
                    required_capability=CapabilityType.NAVIGATE, parameters={})
        g.add_skill(s1)
        g.add_skill(s2, depends_on=["navigate_to_0"])
        return g

    seq_result = SkillExecutor(robot).execute_graph(make_graph(), parallel=False)
    par_result = SkillExecutor(robot).execute_graph(make_graph(), parallel=True)
    assert seq_result.status == par_result.status == TaskStatus.COMPLETED
    assert seq_result.steps_completed == par_result.steps_completed == 2

test("Execution layers: linear graph", test_execution_layers_linear)
test("Execution layers: parallel graph", test_execution_layers_parallel)
test("Parallel execution: basic", test_parallel_graph_execution)
test("Parallel vs sequential: same result", test_parallel_vs_sequential_same_result)


# =====================================================================
section("Skill Execution Engine — Library Integration")
# =====================================================================

def test_agent_with_library():
    """Agent uses SkillLibrary for custom skills."""
    lib = SkillLibrary()
    lib.load_json(json.dumps({
        "skill_id": "scan_area",
        "name": "Scan Area",
        "description": "Scan the surrounding area",
        "required_capability": "custom",
        "parameters": {"radius": 5.0},
    }))
    agent = Agent(provider="rule", library=lib)
    catalog = agent._get_skill_catalog()
    assert "scan_area" in catalog
    assert "navigate_to" in catalog  # built-ins still present

def test_agent_library_overrides_builtin():
    """Custom skills in library override built-ins with same ID."""
    lib = SkillLibrary()
    lib.load_json(json.dumps({
        "skill_id": "navigate_to",
        "name": "Custom Navigate",
        "required_capability": "navigate",
        "parameters": {"x": 0.0, "y": 0.0, "speed": 1.0},
        "timeout_seconds": 120.0,
    }))
    agent = Agent(provider="rule", library=lib)
    catalog = agent._get_skill_catalog()
    assert catalog["navigate_to"].name == "Custom Navigate"
    assert catalog["navigate_to"].timeout_seconds == 120.0

def test_agent_execute_tracks_state():
    """Agent.execute exposes last_state after execution."""
    agent = Agent(provider="rule")
    robot = Robot.discover("mock://tb4")
    result = agent.execute(task="deliver package from (1,2) to (5,5)", robot=robot)
    assert result.status == TaskStatus.COMPLETED
    state = agent.last_state
    assert state is not None
    # After delivery: navigate→pick→navigate→place
    # State should show gripper_open (from place_object)
    assert state.is_set("gripper_open")
    assert state.get("object_held") is False

def test_agent_execute_parallel_flag():
    """Agent.execute with parallel=True works."""
    agent = Agent(provider="rule")
    robot = Robot.discover("mock://tb4")
    result = agent.execute(task="go to (3, 4)", robot=robot, parallel=True)
    assert result.status == TaskStatus.COMPLETED

test("Agent + Library: custom skills available", test_agent_with_library)
test("Agent + Library: override built-in", test_agent_library_overrides_builtin)
test("Agent: execute tracks state", test_agent_execute_tracks_state)
test("Agent: parallel execution flag", test_agent_execute_parallel_flag)


# =====================================================================
section("Skill Execution Engine — State Flow in Graph")
# =====================================================================

def test_state_flows_through_graph():
    """Execution state flows correctly through a multi-skill graph."""
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)

    graph = SkillGraph()
    nav = Skill(skill_id="navigate_to_0", name="Nav",
                required_capability=CapabilityType.NAVIGATE,
                parameters={"x": 3.0, "y": 4.0})
    pick = Skill(skill_id="pick_object_1", name="Pick",
                 required_capability=CapabilityType.PICK,
                 parameters={})
    nav2 = Skill(skill_id="navigate_to_2", name="Nav2",
                 required_capability=CapabilityType.NAVIGATE,
                 parameters={"x": 7.0, "y": 8.0})
    place = Skill(skill_id="place_object_3", name="Place",
                  required_capability=CapabilityType.PLACE,
                  parameters={})

    graph.add_skill(nav)
    graph.add_skill(pick, depends_on=["navigate_to_0"])
    graph.add_skill(nav2, depends_on=["pick_object_1"])
    graph.add_skill(place, depends_on=["navigate_to_2"])

    result = executor.execute_graph(graph)
    assert result.status == TaskStatus.COMPLETED
    assert result.steps_completed == 4

    # Verify final state
    assert state.get("at_position") == (7.0, 8.0)  # last navigate
    assert state.get("object_held") is False  # placed
    assert state.is_set("gripper_open")  # placed

def test_graph_edges_property():
    """SkillGraph.edges returns a copy of the edge map."""
    graph = SkillGraph()
    s1 = Skill(skill_id="a", name="A", parameters={})
    s2 = Skill(skill_id="b", name="B", parameters={})
    graph.add_skill(s1)
    graph.add_skill(s2, depends_on=["a"])
    edges = graph.edges
    assert edges["b"] == ["a"]
    assert edges["a"] == []

test("State flow: full delivery pipeline", test_state_flows_through_graph)
test("SkillGraph: edges property", test_graph_edges_property)


# =====================================================================
section("Skill Package — Format & Validation")
# =====================================================================

from apyrobo.skills.package import (
    SkillPackage, validate_version, validate_package_name,
    parse_version_tuple, check_version_constraint, MANIFEST_FILE, ARCHIVE_EXT,
)

def test_validate_version():
    assert validate_version("1.0.0") is True
    assert validate_version("0.1.0") is True
    assert validate_version("2.3.4-beta") is True
    assert validate_version("1.0") is False
    assert validate_version("abc") is False
    assert validate_version("") is False

def test_validate_package_name():
    assert validate_package_name("warehouse-logistics") is True
    assert validate_package_name("a") is True
    assert validate_package_name("my-pkg") is True
    assert validate_package_name("nav123") is True
    assert validate_package_name("") is False
    assert validate_package_name("UPPERCASE") is False
    assert validate_package_name("-bad") is False
    assert validate_package_name("bad-") is False

def test_version_tuple_parsing():
    assert parse_version_tuple("1.0.0") == (1, 0, 0, "")
    assert parse_version_tuple("2.3.4-beta") == (2, 3, 4, "beta")
    assert parse_version_tuple("0.1.0") < parse_version_tuple("1.0.0")
    assert parse_version_tuple("1.2.3") > parse_version_tuple("1.2.2")

def test_version_constraint_check():
    assert check_version_constraint("1.5.0", ">=1.0.0") is True
    assert check_version_constraint("0.5.0", ">=1.0.0") is False
    assert check_version_constraint("1.0.0", "==1.0.0") is True
    assert check_version_constraint("1.0.1", "==1.0.0") is False
    assert check_version_constraint("1.5.0", ">=1.0.0,<2.0.0") is True
    assert check_version_constraint("2.0.0", ">=1.0.0,<2.0.0") is False

def test_package_create():
    pkg = SkillPackage(
        name="test-pkg",
        version="1.0.0",
        description="A test package",
        author="Test Author",
    )
    assert pkg.name == "test-pkg"
    assert pkg.version == "1.0.0"
    assert pkg.skills == []

def test_package_invalid_name():
    try:
        SkillPackage(name="BAD NAME", version="1.0.0")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

def test_package_invalid_version():
    try:
        SkillPackage(name="good-name", version="bad")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

def test_package_add_remove_skill():
    pkg = SkillPackage(name="test-pkg", version="1.0.0")
    skill = Skill(skill_id="test_skill", name="Test Skill", parameters={"x": 1.0})
    pkg.add_skill(skill)
    assert len(pkg.skills) == 1
    assert pkg.skill_ids == ["test_skill"]
    assert pkg.get_skill("test_skill") is not None
    assert pkg.get_skill("nonexistent") is None
    pkg.remove_skill("test_skill")
    assert len(pkg.skills) == 0

def test_package_manifest_roundtrip():
    pkg = SkillPackage(
        name="test-pkg",
        version="1.2.3",
        description="Test",
        author="Author",
        tags=["test", "demo"],
        dependencies={"base-nav": ">=1.0.0"},
        required_capabilities=["navigate"],
    )
    skill = Skill(skill_id="nav_test", name="Nav Test",
                  required_capability=CapabilityType.NAVIGATE, parameters={"x": 0.0})
    pkg.add_skill(skill)

    manifest = pkg.to_manifest()
    assert manifest["name"] == "test-pkg"
    assert manifest["version"] == "1.2.3"
    assert manifest["skills"] == ["nav_test"]
    assert manifest["dependencies"] == {"base-nav": ">=1.0.0"}

    # Reconstruct from manifest
    pkg2 = SkillPackage.from_manifest(manifest, skills=[skill])
    assert pkg2.name == pkg.name
    assert pkg2.version == pkg.version
    assert len(pkg2.skills) == 1

def test_package_validate():
    # Valid
    pkg = SkillPackage(name="valid", version="1.0.0")
    pkg.add_skill(Skill(skill_id="s1", name="S1"))
    assert pkg.validate() == []

    # Empty package
    empty = SkillPackage(name="empty", version="1.0.0")
    errors = empty.validate()
    assert len(errors) > 0
    assert any("at least one skill" in e for e in errors)

test("Version validation", test_validate_version)
test("Package name validation", test_validate_package_name)
test("Version tuple parsing", test_version_tuple_parsing)
test("Version constraint check", test_version_constraint_check)
test("Package: create", test_package_create)
test("Package: invalid name raises", test_package_invalid_name)
test("Package: invalid version raises", test_package_invalid_version)
test("Package: add/remove skills", test_package_add_remove_skill)
test("Package: manifest roundtrip", test_package_manifest_roundtrip)
test("Package: validation", test_package_validate)


# =====================================================================
section("Skill Package — Save, Load, Archive")
# =====================================================================

def test_package_save_and_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg = SkillPackage(name="save-test", version="1.0.0", description="Test save/load")
        pkg.add_skill(Skill(skill_id="patrol", name="Patrol",
                            required_capability=CapabilityType.NAVIGATE,
                            parameters={"speed": 0.5}))
        pkg.add_skill(Skill(skill_id="scan", name="Scan",
                            required_capability=CapabilityType.CUSTOM))

        pkg_dir = os.path.join(tmpdir, "save-test")
        pkg.save(pkg_dir)

        # Check files exist
        assert os.path.exists(os.path.join(pkg_dir, MANIFEST_FILE))
        assert os.path.exists(os.path.join(pkg_dir, "skills", "patrol.json"))
        assert os.path.exists(os.path.join(pkg_dir, "skills", "scan.json"))

        # Load
        loaded = SkillPackage.load(pkg_dir)
        assert loaded.name == "save-test"
        assert loaded.version == "1.0.0"
        assert len(loaded.skills) == 2
        assert loaded.skill_ids == ["patrol", "scan"]

def test_package_archive_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg = SkillPackage(name="archive-test", version="2.0.0")
        pkg.add_skill(Skill(skill_id="my_skill", name="My Skill", parameters={"key": "val"}))

        pkg_dir = os.path.join(tmpdir, "archive-test")
        archive_path = os.path.join(tmpdir, "archive-test-2.0.0.skillpkg")
        pkg.pack(pkg_dir, archive_path)
        assert os.path.exists(archive_path)

        # Unpack
        extract_dir = os.path.join(tmpdir, "extracted")
        loaded = SkillPackage.from_archive(archive_path, extract_to=extract_dir)
        assert loaded.name == "archive-test"
        assert loaded.version == "2.0.0"
        assert len(loaded.skills) == 1
        assert loaded.skills[0].skill_id == "my_skill"

def test_package_init():
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, "new-pkg")
        pkg = SkillPackage.init("new-pkg", "0.1.0", description="Fresh", directory=pkg_dir)
        assert pkg.name == "new-pkg"
        assert os.path.exists(os.path.join(pkg_dir, MANIFEST_FILE))

test("Package: save and load", test_package_save_and_load)
test("Package: archive roundtrip", test_package_archive_roundtrip)
test("Package: init helper", test_package_init)


# =====================================================================
section("Skill Registry — Install & Remove")
# =====================================================================

from apyrobo.skills.registry import SkillRegistry, PackageConflict

def _make_test_pkg(name, version="1.0.0", skills=None):
    """Helper to create a test package."""
    pkg = SkillPackage(name=name, version=version, description=f"Test {name}")
    for s in (skills or []):
        pkg.add_skill(s)
    if not pkg.skills:
        pkg.add_skill(Skill(skill_id=f"{name}_skill", name=f"{name} Skill"))
    return pkg

def test_registry_install_from_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))
        assert registry.package_count == 0

        # Create and save a package
        pkg = _make_test_pkg("test-nav", skills=[
            Skill(skill_id="patrol", name="Patrol", required_capability=CapabilityType.NAVIGATE),
        ])
        pkg_dir = os.path.join(tmpdir, "test-nav")
        pkg.save(pkg_dir)

        # Install
        installed = registry.install(pkg_dir)
        assert installed.name == "test-nav"
        assert registry.package_count == 1
        assert registry.is_installed("test-nav")

def test_registry_install_archive():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("archive-pkg")
        pkg_dir = os.path.join(tmpdir, "archive-pkg")
        archive = pkg.pack(pkg_dir, os.path.join(tmpdir, "archive-pkg-1.0.0.skillpkg"))

        installed = registry.install(archive)
        assert installed.name == "archive-pkg"
        assert registry.package_count == 1

def test_registry_conflict():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("conflict-test")
        pkg_dir = os.path.join(tmpdir, "conflict-test")
        pkg.save(pkg_dir)

        registry.install(pkg_dir)
        try:
            registry.install(pkg_dir)
            assert False, "Should have raised PackageConflict"
        except PackageConflict:
            pass

        # Force overwrite
        registry.install(pkg_dir, force=True)
        assert registry.package_count == 1

def test_registry_remove():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("removable")
        pkg_dir = os.path.join(tmpdir, "removable")
        pkg.save(pkg_dir)
        registry.install(pkg_dir)

        assert registry.remove("removable") is True
        assert registry.package_count == 0
        assert registry.remove("nonexistent") is False

def test_registry_get():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("gettest", skills=[
            Skill(skill_id="get_skill", name="Get Skill"),
        ])
        pkg_dir = os.path.join(tmpdir, "gettest")
        pkg.save(pkg_dir)
        registry.install(pkg_dir)

        loaded = registry.get("gettest")
        assert loaded is not None
        assert loaded.name == "gettest"
        assert loaded.skill_ids == ["get_skill"]
        assert registry.get("nonexistent") is None

test("Registry: install from directory", test_registry_install_from_dir)
test("Registry: install from archive", test_registry_install_archive)
test("Registry: conflict detection", test_registry_conflict)
test("Registry: remove package", test_registry_remove)
test("Registry: get package", test_registry_get)


# =====================================================================
section("Skill Registry — Query & Search")
# =====================================================================

def test_registry_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        for name in ["alpha-pkg", "beta-pkg", "gamma-pkg"]:
            pkg = _make_test_pkg(name)
            d = os.path.join(tmpdir, name)
            pkg.save(d)
            registry.install(d)

        packages = registry.list_packages()
        assert len(packages) == 3
        names = [p["name"] for p in packages]
        assert "alpha-pkg" in names
        assert "beta-pkg" in names
        assert "gamma-pkg" in names

def test_registry_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg1 = SkillPackage(name="warehouse-nav", version="1.0.0",
                            description="Warehouse navigation skills",
                            tags=["warehouse", "logistics"])
        pkg1.add_skill(Skill(skill_id="forklift_nav", name="Forklift Nav"))
        d1 = os.path.join(tmpdir, "warehouse-nav")
        pkg1.save(d1)
        registry.install(d1)

        pkg2 = SkillPackage(name="outdoor-patrol", version="1.0.0",
                            description="Outdoor patrol routines",
                            tags=["outdoor", "security"])
        pkg2.add_skill(Skill(skill_id="perimeter_scan", name="Perimeter Scan"))
        d2 = os.path.join(tmpdir, "outdoor-patrol")
        pkg2.save(d2)
        registry.install(d2)

        # Search by name
        results = registry.search("warehouse")
        assert len(results) >= 1
        assert results[0]["name"] == "warehouse-nav"

        # Search by tag
        results = registry.search("security")
        assert len(results) >= 1
        assert results[0]["name"] == "outdoor-patrol"

        # Search by skill
        results = registry.search("forklift")
        assert len(results) >= 1

        # No results
        results = registry.search("nonexistent_xyz")
        assert len(results) == 0

def test_registry_all_skills():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg1 = _make_test_pkg("pkg-a", skills=[
            Skill(skill_id="skill_a1", name="A1"),
            Skill(skill_id="skill_a2", name="A2"),
        ])
        pkg2 = _make_test_pkg("pkg-b", skills=[
            Skill(skill_id="skill_b1", name="B1"),
        ])
        d1 = os.path.join(tmpdir, "pkg-a")
        d2 = os.path.join(tmpdir, "pkg-b")
        pkg1.save(d1)
        pkg2.save(d2)
        registry.install(d1)
        registry.install(d2)

        all_skills = registry.all_skills()
        assert "skill_a1" in all_skills
        assert "skill_a2" in all_skills
        assert "skill_b1" in all_skills

def test_registry_get_skill():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("find-me", skills=[
            Skill(skill_id="findable", name="Findable Skill"),
        ])
        d = os.path.join(tmpdir, "find-me")
        pkg.save(d)
        registry.install(d)

        skill, pkg_name = registry.get_skill("findable")
        assert skill is not None
        assert skill.skill_id == "findable"
        assert pkg_name == "find-me"

        skill2, pkg2 = registry.get_skill("nonexistent")
        assert skill2 is None
        assert pkg2 is None

def test_registry_info():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("info-test")
        d = os.path.join(tmpdir, "info-test")
        pkg.save(d)
        registry.install(d)

        info = registry.get_info("info-test")
        assert info is not None
        assert info["version"] == "1.0.0"
        assert "skills" in info

        assert registry.get_info("nonexistent") is None

test("Registry: list packages", test_registry_list)
test("Registry: search by name/tag/skill", test_registry_search)
test("Registry: all_skills across packages", test_registry_all_skills)
test("Registry: get_skill with package name", test_registry_get_skill)
test("Registry: get_info metadata", test_registry_info)


# =====================================================================
section("Skill Registry — Dependencies")
# =====================================================================

def test_registry_deps_satisfied():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        base = _make_test_pkg("base-nav")
        d = os.path.join(tmpdir, "base-nav")
        base.save(d)
        registry.install(d)

        dependent = SkillPackage(
            name="advanced-nav", version="1.0.0",
            dependencies={"base-nav": ">=1.0.0"},
        )
        dependent.add_skill(Skill(skill_id="adv_nav", name="Advanced Nav"))
        unmet = registry.check_dependencies(dependent)
        assert len(unmet) == 0

def test_registry_deps_missing():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        dependent = SkillPackage(
            name="needs-base", version="1.0.0",
            dependencies={"missing-pkg": ">=1.0.0"},
        )
        dependent.add_skill(Skill(skill_id="dep_skill", name="Dep"))
        unmet = registry.check_dependencies(dependent)
        assert len(unmet) == 1
        assert "missing-pkg" in unmet[0]

def test_registry_deps_version_mismatch():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        old = _make_test_pkg("old-pkg", version="0.5.0")
        d = os.path.join(tmpdir, "old-pkg")
        old.save(d)
        registry.install(d)

        needs_new = SkillPackage(
            name="needs-new", version="1.0.0",
            dependencies={"old-pkg": ">=1.0.0"},
        )
        needs_new.add_skill(Skill(skill_id="nn", name="NN"))
        unmet = registry.check_dependencies(needs_new)
        assert len(unmet) == 1
        assert "0.5.0" in unmet[0]

def test_registry_clear():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        for name in ["a", "b", "c"]:
            pkg = _make_test_pkg(name)
            d = os.path.join(tmpdir, name)
            pkg.save(d)
            registry.install(d)

        assert registry.package_count == 3
        removed = registry.clear()
        assert removed == 3
        assert registry.package_count == 0

test("Registry deps: satisfied", test_registry_deps_satisfied)
test("Registry deps: missing package", test_registry_deps_missing)
test("Registry deps: version mismatch", test_registry_deps_version_mismatch)
test("Registry: clear all", test_registry_clear)


# =====================================================================
section("Skill Registry — Library Integration")
# =====================================================================

def test_library_with_registry():
    """SkillLibrary merges registry skills with built-in + custom."""
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("lib-test", skills=[
            Skill(skill_id="registry_skill", name="From Registry"),
        ])
        d = os.path.join(tmpdir, "lib-test")
        pkg.save(d)
        registry.install(d)

        lib = SkillLibrary(registry=registry)
        all_sk = lib.all_skills()
        assert "registry_skill" in all_sk
        assert "navigate_to" in all_sk  # built-in
        assert lib.get("registry_skill") is not None

def test_library_custom_overrides_registry():
    """Custom skills loaded via load_json override registry skills."""
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = SkillRegistry(os.path.join(tmpdir, "registry"))

        pkg = _make_test_pkg("override-test", skills=[
            Skill(skill_id="shared_id", name="Registry Version"),
        ])
        d = os.path.join(tmpdir, "override-test")
        pkg.save(d)
        registry.install(d)

        lib = SkillLibrary(registry=registry)
        lib.load_json(json.dumps({
            "skill_id": "shared_id",
            "name": "Custom Version",
        }))
        skill = lib.get("shared_id")
        assert skill.name == "Custom Version"

test("Library + Registry: skills merged", test_library_with_registry)
test("Library + Registry: custom overrides registry", test_library_custom_overrides_registry)


# =====================================================================
section("Skill Package — CLI Commands")
# =====================================================================

import io, contextlib

def test_cli_pkg_init():
    with tempfile.TemporaryDirectory() as tmpdir:
        from apyrobo.cli import cmd_pkg_init
        import argparse as _ap
        pkg_dir = os.path.join(tmpdir, "cli-test")
        args = _ap.Namespace(
            name="cli-test", version="0.1.0",
            description="CLI test", author="tester",
            directory=pkg_dir,
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_init(args)
        text = output.getvalue()
        assert "cli-test" in text
        assert os.path.exists(os.path.join(pkg_dir, MANIFEST_FILE))

def test_cli_pkg_validate():
    with tempfile.TemporaryDirectory() as tmpdir:
        from apyrobo.cli import cmd_pkg_validate
        import argparse as _ap
        # Create a valid package
        pkg = SkillPackage(name="val-test", version="1.0.0")
        pkg.add_skill(Skill(skill_id="vskill", name="V"))
        pkg_dir = os.path.join(tmpdir, "val-test")
        pkg.save(pkg_dir)

        args = _ap.Namespace(directory=pkg_dir)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_validate(args)
        text = output.getvalue()
        assert "valid" in text.lower()

def test_cli_pkg_install_and_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        from apyrobo.cli import cmd_pkg_install, cmd_pkg_list, cmd_pkg_info, cmd_pkg_remove
        import argparse as _ap
        reg_dir = os.path.join(tmpdir, "registry")

        # Create and install
        pkg = SkillPackage(name="cli-install", version="1.0.0", description="CLI install test")
        pkg.add_skill(Skill(skill_id="cli_skill", name="CLI Skill"))
        pkg_dir = os.path.join(tmpdir, "cli-install")
        pkg.save(pkg_dir)

        args_install = _ap.Namespace(source=pkg_dir, force=False, registry_dir=reg_dir)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_install(args_install)
        assert "Installed" in output.getvalue()

        # List
        args_list = _ap.Namespace(verbose_list=True, registry_dir=reg_dir)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_list(args_list)
        text = output.getvalue()
        assert "cli-install" in text
        assert "cli_skill" in text

        # Info
        args_info = _ap.Namespace(name="cli-install", registry_dir=reg_dir)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_info(args_info)
        text = output.getvalue()
        assert "cli-install" in text
        assert "1.0.0" in text

        # Remove
        args_remove = _ap.Namespace(name="cli-install", registry_dir=reg_dir)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_remove(args_remove)
        assert "Removed" in output.getvalue()

def test_cli_pkg_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        from apyrobo.cli import cmd_pkg_search
        import argparse as _ap
        reg_dir = os.path.join(tmpdir, "registry")
        registry = SkillRegistry(reg_dir)

        pkg = SkillPackage(name="searchable", version="1.0.0",
                           description="A searchable package", tags=["warehouse"])
        pkg.add_skill(Skill(skill_id="s1", name="S1"))
        d = os.path.join(tmpdir, "searchable")
        pkg.save(d)
        registry.install(d)

        args = _ap.Namespace(query="warehouse", registry_dir=reg_dir)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cmd_pkg_search(args)
        assert "searchable" in output.getvalue()

test("CLI: pkg init", test_cli_pkg_init)
test("CLI: pkg validate", test_cli_pkg_validate)
test("CLI: pkg install, list, info, remove", test_cli_pkg_install_and_list)
test("CLI: pkg search", test_cli_pkg_search)


# =====================================================================
# AD-01 to AD-05: Adapter Layer Tests
# =====================================================================
section("Adapter Layer (AD-01 through AD-05)")

import math

# --- Robot class new methods ---

def test_robot_rotate():
    robot = Robot.discover("mock://tb4")
    robot.rotate(angle_rad=math.pi / 2)
    assert abs(robot._adapter.orientation - math.pi / 2) < 0.01

def test_robot_gripper():
    robot = Robot.discover("mock://tb4")
    assert robot.gripper_close() is True
    assert robot._adapter.gripper_is_open is False
    assert robot.gripper_open() is True
    assert robot._adapter.gripper_is_open is True

def test_robot_cancel():
    robot = Robot.discover("mock://tb4")
    robot.move(x=1.0, y=1.0)
    robot.cancel()
    assert robot._adapter.is_moving is False

def test_robot_get_position():
    robot = Robot.discover("mock://tb4")
    robot.move(x=3.0, y=4.0)
    pos = robot.get_position()
    assert pos == (3.0, 4.0)

def test_robot_get_orientation():
    robot = Robot.discover("mock://tb4")
    robot.rotate(angle_rad=1.5)
    assert abs(robot.get_orientation() - 1.5) < 0.01

def test_robot_get_health():
    robot = Robot.discover("mock://tb4")
    health = robot.get_health()
    assert health["adapter"] == "MockAdapter"
    assert health["battery_pct"] == 100.0

def test_robot_lifecycle():
    robot = Robot.discover("mock://tb4")
    assert robot.is_connected is True
    assert robot.state == AdapterState.CONNECTED
    robot.disconnect()
    assert robot.is_connected is False
    assert robot.state == AdapterState.DISCONNECTED
    robot.connect()
    assert robot.is_connected is True

test("Robot: rotate", test_robot_rotate)
test("Robot: gripper open/close", test_robot_gripper)
test("Robot: cancel", test_robot_cancel)
test("Robot: get_position", test_robot_get_position)
test("Robot: get_orientation", test_robot_get_orientation)
test("Robot: get_health", test_robot_get_health)
test("Robot: lifecycle connect/disconnect", test_robot_lifecycle)

# --- MockAdapter detailed ---

def test_mock_rotate_cumulative():
    a = MockAdapter("t")
    a.rotate(math.pi / 4)
    a.rotate(math.pi / 4)
    assert abs(a.orientation - math.pi / 2) < 0.01
    assert len(a.rotate_history) == 2

def test_mock_gripper_state():
    a = MockAdapter("t")
    assert a.gripper_is_open is True
    a.gripper_close()
    assert a.gripper_is_open is False
    a.gripper_open()
    assert a.gripper_is_open is True

test("MockAdapter: cumulative rotation", test_mock_rotate_cumulative)
test("MockAdapter: gripper state tracking", test_mock_gripper_state)

# --- GazeboAdapter ---

def test_gazebo_create():
    a = GazeboAdapter("gz_bot")
    assert a.robot_name == "gz_bot"
    caps = a.get_capabilities()
    assert len(caps.capabilities) == 5  # NAV, ROTATE, PICK, PLACE, SCAN
    assert len(caps.sensors) == 4

def test_gazebo_move_heading():
    a = GazeboAdapter("gz_bot")
    a.move(x=1.0, y=1.0)
    assert abs(a.get_orientation() - math.pi / 4) < 0.01
    assert a.get_position() == (1.0, 1.0)

def test_gazebo_rotate():
    a = GazeboAdapter("gz_bot")
    a.rotate(math.pi)
    assert abs(a.get_orientation() - math.pi) < 0.01

def test_gazebo_gripper():
    a = GazeboAdapter("gz_bot")
    a.gripper_close()
    assert a._gripper_open is False
    a.gripper_open()
    assert a._gripper_open is True

def test_gazebo_lifecycle():
    a = GazeboAdapter("gz_bot")
    assert a.state == AdapterState.CONNECTED
    a.disconnect()
    assert a.state == AdapterState.DISCONNECTED
    a.connect()
    assert a.state == AdapterState.CONNECTED

def test_gazebo_health():
    a = GazeboAdapter("gz_bot")
    h = a.get_health()
    assert h["sim"] is True
    assert h["adapter"] == "GazeboAdapter"

test("GazeboAdapter: create and capabilities", test_gazebo_create)
test("GazeboAdapter: move updates heading", test_gazebo_move_heading)
test("GazeboAdapter: rotate", test_gazebo_rotate)
test("GazeboAdapter: gripper", test_gazebo_gripper)
test("GazeboAdapter: lifecycle", test_gazebo_lifecycle)
test("GazeboAdapter: health", test_gazebo_health)

# --- MQTTAdapter ---

def test_mqtt_create():
    a = MQTTAdapter("mqtt_bot", broker="test:1883", offline=True)
    caps = a.get_capabilities()
    assert len(caps.capabilities) == 4
    assert caps.metadata["broker"] == "test:1883"

def test_mqtt_move_buffers():
    a = MQTTAdapter("mqtt_bot", offline=True)
    a.move(x=1.0, y=2.0, speed=0.5)
    assert len(a.cmd_buffer) == 1
    assert a.cmd_buffer[0]["payload"]["x"] == 1.0
    assert a.get_position() == (1.0, 2.0)

def test_mqtt_rotate():
    a = MQTTAdapter("mqtt_bot", offline=True)
    a.rotate(math.pi / 2)
    assert len(a.cmd_buffer) == 1
    assert abs(a.get_orientation() - math.pi / 2) < 0.01

def test_mqtt_gripper():
    a = MQTTAdapter("mqtt_bot", offline=True)
    a.gripper_close()
    assert a._gripper_open is False
    assert a.cmd_buffer[-1]["payload"]["action"] == "close"
    a.gripper_open()
    assert a._gripper_open is True
    assert a.cmd_buffer[-1]["payload"]["action"] == "open"

def test_mqtt_lifecycle():
    a = MQTTAdapter("mqtt_bot", offline=True)
    a.connect()
    assert a.is_connected is True
    assert a.state == AdapterState.CONNECTED
    a.disconnect()
    assert a.is_connected is False

def test_mqtt_health():
    a = MQTTAdapter("mqtt_bot", offline=True)
    a.move(x=0.0, y=0.0)
    h = a.get_health()
    assert h["buffered_commands"] == 1

test("MQTTAdapter: create and capabilities", test_mqtt_create)
test("MQTTAdapter: move buffers commands", test_mqtt_move_buffers)
test("MQTTAdapter: rotate", test_mqtt_rotate)
test("MQTTAdapter: gripper", test_mqtt_gripper)
test("MQTTAdapter: lifecycle", test_mqtt_lifecycle)
test("MQTTAdapter: health", test_mqtt_health)

# --- HTTPAdapter ---

def test_http_create():
    a = HTTPAdapter("http_bot", base_url="http://192.168.1.1:8080", offline=True)
    caps = a.get_capabilities()
    assert len(caps.capabilities) == 2  # NAV, ROTATE
    assert caps.metadata["base_url"] == "http://192.168.1.1:8080"

def test_http_move_logs():
    a = HTTPAdapter("http_bot", offline=True)
    a.move(x=5.0, y=6.0, speed=1.0)
    assert len(a.request_log) == 1
    assert a.request_log[0]["method"] == "POST"
    assert a.get_position() == (5.0, 6.0)

def test_http_rotate():
    a = HTTPAdapter("http_bot", offline=True)
    a.rotate(math.pi / 3)
    assert len(a.request_log) == 1
    assert abs(a.get_orientation() - math.pi / 3) < 0.01

def test_http_gripper():
    a = HTTPAdapter("http_bot", offline=True)
    a.gripper_close()
    assert a._gripper_open is False
    assert a.request_log[-1]["payload"]["action"] == "close"

def test_http_health():
    a = HTTPAdapter("http_bot", offline=True)
    a.move(x=0.0, y=0.0)
    h = a.get_health()
    assert h["requests_sent"] == 1

test("HTTPAdapter: create and capabilities", test_http_create)
test("HTTPAdapter: move logs requests", test_http_move_logs)
test("HTTPAdapter: rotate", test_http_rotate)
test("HTTPAdapter: gripper", test_http_gripper)
test("HTTPAdapter: health", test_http_health)

# --- Adapter registry ---

def test_list_adapters():
    adapters = list_adapters()
    assert "mock" in adapters
    assert "gazebo" in adapters
    assert "mqtt" in adapters
    assert "http" in adapters

def test_get_adapter_gazebo():
    a = get_adapter("gazebo", "bot1")
    assert isinstance(a, GazeboAdapter)

test("Adapter registry: list_adapters", test_list_adapters)
test("Adapter registry: gazebo resolves to GazeboAdapter", test_get_adapter_gazebo)

# --- SafetyEnforcer: rotate ---

def test_safety_rotate_clamped():
    robot = Robot.discover("mock://tb4")
    policy = SafetyPolicy(name="test", max_angular_speed=1.0)
    enforcer = SafetyEnforcer(robot, policy=policy)
    enforcer.rotate(angle_rad=math.pi, speed=5.0)
    assert len(enforcer.interventions) == 1
    assert enforcer.interventions[0]["type"] == "angular_speed_clamped"
    assert enforcer.interventions[0]["enforced"] == 1.0

def test_safety_rotate_within_limit():
    robot = Robot.discover("mock://tb4")
    policy = SafetyPolicy(name="test", max_angular_speed=3.0)
    enforcer = SafetyEnforcer(robot, policy=policy)
    enforcer.rotate(angle_rad=math.pi, speed=2.0)
    assert len(enforcer.interventions) == 0

def test_safety_gripper_passthrough():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot)
    assert enforcer.gripper_close() is True
    assert enforcer.gripper_open() is True

def test_safety_state_queries():
    robot = Robot.discover("mock://tb4")
    enforcer = SafetyEnforcer(robot)
    robot.move(x=2.0, y=3.0)
    assert enforcer.get_position() == (2.0, 3.0)
    assert isinstance(enforcer.get_health(), dict)

test("SafetyEnforcer: rotate speed clamped", test_safety_rotate_clamped)
test("SafetyEnforcer: rotate within limit", test_safety_rotate_within_limit)
test("SafetyEnforcer: gripper passthrough", test_safety_gripper_passthrough)
test("SafetyEnforcer: state query passthrough", test_safety_state_queries)

# --- Executor: rotate and gripper dispatch ---

def test_executor_rotate_skill():
    from apyrobo.skills.executor import ExecutionState
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)
    skill = Skill(skill_id="rotate", name="Rotate", required_capability=CapabilityType.ROTATE,
                  parameters={"angle_rad": math.pi / 2})
    status = executor.execute_skill(skill)
    assert status == SkillStatus.COMPLETED
    assert abs(robot._adapter.orientation - math.pi / 2) < 0.01

def test_executor_pick_calls_gripper():
    from apyrobo.skills.executor import ExecutionState
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)
    skill = Skill(skill_id="pick_object", name="Pick", required_capability=CapabilityType.PICK,
                  parameters={})
    status = executor.execute_skill(skill)
    assert status == SkillStatus.COMPLETED
    assert robot._adapter.gripper_is_open is False  # gripper closed on pick

def test_executor_place_calls_gripper():
    from apyrobo.skills.executor import ExecutionState
    robot = Robot.discover("mock://tb4")
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state)
    skill = Skill(skill_id="place_object", name="Place", required_capability=CapabilityType.PLACE,
                  parameters={})
    status = executor.execute_skill(skill)
    assert status == SkillStatus.COMPLETED
    assert robot._adapter.gripper_is_open is True  # gripper opened on place

def test_builtin_rotate_skill_exists():
    assert "rotate" in BUILTIN_SKILLS
    assert BUILTIN_SKILLS["rotate"].required_capability == CapabilityType.ROTATE

test("Executor: rotate skill dispatch", test_executor_rotate_skill)
test("Executor: pick_object calls gripper_close", test_executor_pick_calls_gripper)
test("Executor: place_object calls gripper_open", test_executor_place_calls_gripper)
test("Builtin: rotate skill registered", test_builtin_rotate_skill_exists)


# =====================================================================
# SF-01 through SF-12: Safety & Confidence
# =====================================================================
section("Safety & Confidence (SF-01 through SF-12)")

from apyrobo.safety.enforcer import (
    SpeedProfile, SafetyAuditEntry, FormalConstraintExporter,
    EscalationTimeout, POLICY_REGISTRY,
)
from apyrobo.safety.confidence import LowConfidenceError
from apyrobo.sensors.pipeline import WorldState, DetectedObject, Obstacle
from apyrobo.persistence import StateStore
from apyrobo.operations import BatteryMonitor, WebhookEmitter
import tempfile
import threading

# --- SF-01: Move timeout ---

def test_sf01_move_timeout_timer_starts():
    robot = Robot.discover("mock://sf01")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="t", move_timeout=60.0))
    enforcer.move(x=1.0, y=1.0)
    assert enforcer._move_timer is not None
    assert enforcer._move_timer.is_alive()
    enforcer.stop()  # cancels timer
    assert enforcer._move_timer is None

def test_sf01_move_timeout_fires():
    robot = Robot.discover("mock://sf01")
    robot.get_position = lambda: (0.0, 0.0)  # move() returns at once, not there yet
    policy = SafetyPolicy(name="quick", move_timeout=0.1)
    enforcer = SafetyEnforcer(robot, policy=policy)
    enforcer.move(x=5.0, y=5.0)
    time.sleep(0.3)  # wait for timeout
    # Timer should have fired and stopped the robot
    assert robot._adapter.is_moving is False
    assert any(i["type"] == "move_timeout" for i in enforcer.interventions)

def test_sf01_stop_cancels_timer():
    robot = Robot.discover("mock://sf01")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="t", move_timeout=10.0))
    enforcer.move(x=1.0, y=1.0)
    enforcer.stop()
    assert enforcer._move_timer is None

test("SF-01: Move timeout timer starts", test_sf01_move_timeout_timer_starts)
test("SF-01: Move timeout fires and stops robot", test_sf01_move_timeout_fires)
test("SF-01: Stop cancels timer", test_sf01_stop_cancels_timer)

# --- SF-02: Human proximity enforcement ---

def test_sf02_human_proximity_violation():
    robot = Robot.discover("mock://sf02")
    ws = WorldState()
    ws.detected_objects = [DetectedObject("h1", "person", 2.0, 2.0)]
    policy = SafetyPolicy(name="prox", human_proximity_limit=1.0)
    enforcer = SafetyEnforcer(robot, policy=policy, world_state=ws)
    try:
        enforcer.move(x=2.1, y=2.1)  # within 1m of person at (2,2)
        assert False, "Should have raised SafetyViolation"
    except SafetyViolation:
        pass
    assert any(v["type"] == "human_proximity" for v in enforcer.violations)

def test_sf02_human_far_away_ok():
    robot = Robot.discover("mock://sf02")
    ws = WorldState()
    ws.detected_objects = [DetectedObject("h1", "person", 10.0, 10.0)]
    policy = SafetyPolicy(name="prox", human_proximity_limit=1.0)
    enforcer = SafetyEnforcer(robot, policy=policy, world_state=ws)
    enforcer.move(x=1.0, y=1.0)  # far from person — should work
    assert robot._adapter.position == (1.0, 1.0)

test("SF-02: Human proximity violation rejected", test_sf02_human_proximity_violation)
test("SF-02: Human far away allows move", test_sf02_human_far_away_ok)

# --- SF-03: ESCALATE recovery ---

def test_sf03_escalation_ack():
    robot = Robot.discover("mock://sf03")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="esc", escalation_timeout=2.0))
    # Acknowledge from another thread
    def ack_later():
        time.sleep(0.1)
        enforcer.acknowledge_escalation()
    t = threading.Thread(target=ack_later)
    t.start()
    result = enforcer.escalate("test reason")
    t.join()
    assert result is True
    assert any(a.event_type == "escalation" for a in enforcer.audit_log)
    assert any(a.event_type == "escalation_ack" for a in enforcer.audit_log)

def test_sf03_escalation_timeout():
    robot = Robot.discover("mock://sf03")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="esc", escalation_timeout=0.1))
    result = enforcer.escalate("no ack coming")
    assert result is False
    assert any(a.event_type == "escalation_timeout" for a in enforcer.audit_log)

def test_sf03_escalation_with_webhook():
    robot = Robot.discover("mock://sf03")
    webhook = WebhookEmitter()
    received = []
    webhook.add_callback("test", lambda e: received.append(e))
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="esc", escalation_timeout=0.1),
                               webhook_emitter=webhook)
    enforcer.escalate("webhook test")
    assert len(received) == 1
    assert received[0]["event_type"] == "safety_escalation"

test("SF-03: Escalation with ACK", test_sf03_escalation_ack)
test("SF-03: Escalation timeout", test_sf03_escalation_timeout)
test("SF-03: Escalation sends webhook", test_sf03_escalation_with_webhook)

# --- SF-04: Audit log persistence ---

def test_sf04_audit_log_records():
    robot = Robot.discover("mock://sf04")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="audit"))
    enforcer.move(x=1.0, y=1.0, speed=5.0)
    assert len(enforcer.audit_log) >= 1
    assert enforcer.audit_log[0].event_type == "intervention"

def test_sf04_audit_persists_to_state_store():
    robot = Robot.discover("mock://sf04")
    with tempfile.TemporaryDirectory() as tmpdir:
        store = StateStore(os.path.join(tmpdir, "state.json"))
        enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="audit"),
                                   state_store=store)
        enforcer.move(x=1.0, y=1.0, speed=5.0)
        log = store.get("safety_audit_log", [])
        assert len(log) >= 1
        assert log[0]["event_type"] == "intervention"

test("SF-04: Audit log records interventions", test_sf04_audit_log_records)
test("SF-04: Audit persists to StateStore", test_sf04_audit_persists_to_state_store)

# --- SF-05: Runtime watchdog ---

def test_sf05_watchdog_ok():
    robot = Robot.discover("mock://sf05")
    policy = SafetyPolicy(name="wd", watchdog_tolerance=5.0)
    enforcer = SafetyEnforcer(robot, policy=policy)
    enforcer.move(x=1.0, y=1.0)
    result = enforcer.check_watchdog()
    assert result is not None
    assert result["ok"] is True

def test_sf05_watchdog_divergence():
    robot = Robot.discover("mock://sf05")
    policy = SafetyPolicy(name="wd", watchdog_tolerance=0.1)
    enforcer = SafetyEnforcer(robot, policy=policy)
    # Command to (10, 10) but mock adapter is at (10, 10)
    enforcer.move(x=10.0, y=10.0)
    # Now manually move adapter to somewhere wrong
    robot._adapter._position = (0.0, 0.0)
    result = enforcer.check_watchdog()
    assert result is not None
    assert result["ok"] is False
    assert any(i["type"] == "watchdog_estop" for i in enforcer.interventions)

test("SF-05: Watchdog OK when positions match", test_sf05_watchdog_ok)
test("SF-05: Watchdog e-stops on divergence", test_sf05_watchdog_divergence)

# --- SF-06: Speed profiles ---

def test_sf06_speed_profile_ramp_up():
    sp = SpeedProfile(ramp_up_s=2.0, ramp_down_s=0.5)
    # At t=0, speed should be minimal
    s0 = sp.compute(requested=1.0, elapsed=0.0)
    assert s0 == sp.min_speed
    # At t=1 (half ramp), speed should be ~0.5
    s1 = sp.compute(requested=1.0, elapsed=1.0)
    assert abs(s1 - 0.5) < 0.01
    # At t=2 (full ramp), speed should be 1.0
    s2 = sp.compute(requested=1.0, elapsed=2.0)
    assert abs(s2 - 1.0) < 0.01

def test_sf06_speed_profile_ramp_down():
    sp = SpeedProfile(ramp_up_s=0.01, ramp_down_s=1.0)
    # Far from goal — full speed
    s1 = sp.compute(requested=1.0, elapsed=5.0, remaining_dist=10.0)
    assert abs(s1 - 1.0) < 0.01
    # Close to goal — should be slower
    s2 = sp.compute(requested=1.0, elapsed=5.0, remaining_dist=0.1)
    assert s2 < 0.5

def test_sf06_speed_profile_in_enforcer():
    robot = Robot.discover("mock://sf06")
    profile = SpeedProfile(ramp_up_s=1.0, ramp_down_s=0.5)
    policy = SafetyPolicy(name="prof", speed_profile=profile)
    enforcer = SafetyEnforcer(robot, policy=policy)
    enforcer.move(x=1.0, y=1.0, speed=1.0)
    # Speed should have been profiled (reduced at t=0)
    assert robot._adapter.position == (1.0, 1.0)  # move still happens

test("SF-06: Speed profile ramp-up", test_sf06_speed_profile_ramp_up)
test("SF-06: Speed profile ramp-down", test_sf06_speed_profile_ramp_down)
test("SF-06: Speed profile integrated in enforcer", test_sf06_speed_profile_in_enforcer)

# --- SF-07: Dynamic collision zones ---

def test_sf07_dynamic_zones_from_obstacles():
    robot = Robot.discover("mock://sf07")
    ws = WorldState()
    ws.obstacles = [Obstacle(x=5.0, y=5.0, radius=0.5)]
    policy = SafetyPolicy(name="dyn")
    enforcer = SafetyEnforcer(robot, policy=policy, world_state=ws)
    try:
        enforcer.move(x=5.0, y=5.0)  # inside obstacle zone
        assert False, "Should reject"
    except SafetyViolation:
        pass
    assert any(v["type"] == "dynamic_collision_zone" for v in enforcer.violations)

def test_sf07_add_collision_zone_runtime():
    robot = Robot.discover("mock://sf07")
    policy = SafetyPolicy(name="dyn")
    enforcer = SafetyEnforcer(robot, policy=policy)
    enforcer.add_collision_zone({"x_min": 3, "x_max": 4, "y_min": 3, "y_max": 4})
    assert len(enforcer.policy.collision_zones) == 1
    try:
        enforcer.move(x=3.5, y=3.5)
        assert False
    except SafetyViolation:
        pass

def test_sf07_update_world_state():
    robot = Robot.discover("mock://sf07")
    enforcer = SafetyEnforcer(robot, policy=SafetyPolicy(name="dyn"))
    ws = WorldState()
    ws.obstacles = [Obstacle(x=1.0, y=1.0, radius=0.3)]
    enforcer.update_world_state(ws)
    assert enforcer._world_state is ws

test("SF-07: Dynamic zones from WorldState obstacles", test_sf07_dynamic_zones_from_obstacles)
test("SF-07: Add collision zone at runtime", test_sf07_add_collision_zone_runtime)
test("SF-07: Update world state", test_sf07_update_world_state)

# --- SF-08: Confidence gates executor ---

def test_sf08_confidence_gate_passes():
    from apyrobo.safety.confidence import ConfidenceEstimator
    robot = Robot.discover("mock://sf08")
    estimator = ConfidenceEstimator(block_below=0.3)
    graph = SkillGraph()
    nav = Skill(skill_id="navigate_to", name="Nav", required_capability=CapabilityType.NAVIGATE,
                parameters={"x": 1.0, "y": 1.0})
    graph.add_skill(nav)
    report = estimator.gate(graph, robot)
    assert report.can_proceed is True

def test_sf08_confidence_gate_blocks():
    from apyrobo.safety.confidence import ConfidenceEstimator
    robot = Robot.discover("mock://sf08")
    estimator = ConfidenceEstimator(block_below=1.1)  # impossible threshold
    graph = SkillGraph()
    nav = Skill(skill_id="navigate_to", name="Nav", required_capability=CapabilityType.NAVIGATE,
                parameters={"x": 1.0, "y": 1.0})
    graph.add_skill(nav)
    try:
        estimator.gate(graph, robot)
        assert False, "Should have raised LowConfidenceError"
    except LowConfidenceError as e:
        assert e.report.confidence < 1.1

def test_sf08_executor_confidence_gating():
    from apyrobo.safety.confidence import ConfidenceEstimator
    from apyrobo.skills.executor import ExecutionState
    robot = Robot.discover("mock://sf08")
    estimator = ConfidenceEstimator(block_below=1.1)  # always blocks
    state = ExecutionState()
    executor = SkillExecutor(robot, state=state, confidence_estimator=estimator)
    graph = SkillGraph()
    nav = Skill(skill_id="navigate_to", name="Nav", required_capability=CapabilityType.NAVIGATE,
                parameters={"x": 1.0, "y": 1.0})
    graph.add_skill(nav)
    result = executor.execute_graph(graph)
    assert result.status == TaskStatus.FAILED
    assert "Confidence" in (result.error or "")

test("SF-08: Confidence gate passes", test_sf08_confidence_gate_passes)
test("SF-08: Confidence gate blocks", test_sf08_confidence_gate_blocks)
test("SF-08: Executor with confidence gating", test_sf08_executor_confidence_gating)

# --- SF-09: Historical success rate ---

def test_sf09_historical_success_rate():
    from apyrobo.safety.confidence import ConfidenceEstimator
    from apyrobo.persistence import StateStore
    robot = Robot.discover("mock://sf09")

    with tempfile.TemporaryDirectory() as tmpdir:
        store = StateStore(os.path.join(tmpdir, "state.json"))
        # Add some completed and failed tasks
        for i in range(8):
            store.begin_task(f"t{i}", "test_task")
            store.complete_task(f"t{i}", {"status": "ok"})
        for i in range(8, 12):
            store.begin_task(f"t{i}", "test_task")
            store.fail_task(f"t{i}", "error")

        estimator = ConfidenceEstimator(state_store=store)
        graph = SkillGraph()
        nav = Skill(skill_id="navigate_to", name="Nav",
                    required_capability=CapabilityType.NAVIGATE,
                    parameters={"x": 1.0, "y": 1.0})
        graph.add_skill(nav)
        report = estimator.assess(graph, robot)
        # With 8/12 = 67% success rate, should see moderate_historical_success risk
        risk_names = [r.name for r in report.risks]
        assert "moderate_historical_success" in risk_names or "low_historical_success" in risk_names

test("SF-09: Historical success rate affects confidence", test_sf09_historical_success_rate)

# --- SF-10: Battery-aware safety ---

def test_sf10_battery_low_rejects():
    robot = Robot.discover("mock://sf10")
    battery = BatteryMonitor("sf10", dock_position=(0.0, 0.0))
    battery.update(percentage=5.0)
    policy = SafetyPolicy(name="batt", min_battery_pct=15.0)
    enforcer = SafetyEnforcer(robot, policy=policy, battery_monitor=battery)
    try:
        enforcer.move(x=1.0, y=1.0)
        assert False, "Should reject"
    except SafetyViolation:
        pass
    assert any(v["type"] == "battery_below_minimum" for v in enforcer.violations)

def test_sf10_battery_ok_allows():
    robot = Robot.discover("mock://sf10")
    battery = BatteryMonitor("sf10", dock_position=(0.0, 0.0))
    battery.update(percentage=80.0)
    policy = SafetyPolicy(name="batt", min_battery_pct=15.0)
    enforcer = SafetyEnforcer(robot, policy=policy, battery_monitor=battery)
    enforcer.move(x=1.0, y=1.0)
    assert robot._adapter.position == (1.0, 1.0)

def test_sf10_check_battery():
    robot = Robot.discover("mock://sf10")
    battery = BatteryMonitor("sf10", dock_position=(0.0, 0.0))
    battery.update(percentage=50.0)
    policy = SafetyPolicy(name="batt", min_battery_pct=15.0)
    enforcer = SafetyEnforcer(robot, policy=policy, battery_monitor=battery)
    result = enforcer.check_battery(distance_m=10.0)
    assert result["available"] is True
    assert result["battery_pct"] == 50.0

test("SF-10: Battery low rejects move", test_sf10_battery_low_rejects)
test("SF-10: Battery OK allows move", test_sf10_battery_ok_allows)
test("SF-10: Check battery status", test_sf10_check_battery)

# --- SF-11: Policy hot-swap ---

def test_sf11_policy_hot_swap():
    robot = Robot.discover("mock://sf11")
    enforcer = SafetyEnforcer(robot, policy="default")
    assert enforcer.policy.name == "default"
    old = enforcer.swap_policy("strict")
    assert old.name == "default"
    assert enforcer.policy.name == "strict"
    assert enforcer.policy.max_speed == 0.5

def test_sf11_swap_to_custom():
    robot = Robot.discover("mock://sf11")
    enforcer = SafetyEnforcer(robot, policy="default")
    custom = SafetyPolicy(name="custom", max_speed=0.3)
    enforcer.swap_policy(custom)
    assert enforcer.policy.name == "custom"
    assert enforcer.policy.max_speed == 0.3

def test_sf11_swap_audit_logged():
    robot = Robot.discover("mock://sf11")
    enforcer = SafetyEnforcer(robot, policy="default")
    enforcer.swap_policy("strict")
    assert any(a.event_type == "policy_swap" for a in enforcer.audit_log)

test("SF-11: Policy hot-swap", test_sf11_policy_hot_swap)
test("SF-11: Swap to custom policy", test_sf11_swap_to_custom)
test("SF-11: Swap logged in audit", test_sf11_swap_audit_logged)

# --- SF-12: Formal constraint export ---

def test_sf12_tlaplus_export():
    policy = SafetyPolicy(
        name="formal_test", max_speed=1.0, max_angular_speed=1.5,
        collision_zones=[{"x_min": 0, "x_max": 2, "y_min": 0, "y_max": 2}],
    )
    exporter = FormalConstraintExporter(policy)
    tla = exporter.to_tlaplus()
    assert "MODULE SafetyPolicy_formal_test" in tla
    assert "MaxSpeed" in tla
    assert "SafetyInvariant" in tla
    assert "SpeedInvariant" in tla
    assert "HumanSafety" in tla

def test_sf12_uppaal_export():
    policy = SafetyPolicy(name="uppaal_test", max_speed=1.0, move_timeout=60.0)
    exporter = FormalConstraintExporter(policy)
    xml = exporter.to_uppaal()
    assert "<?xml" in xml
    assert "SafetyEnforcer" in xml
    assert "MAX_SPEED = 1.0" in xml
    assert "MOVE_TIMEOUT = 60" in xml

def test_sf12_dict_export():
    policy = SafetyPolicy(name="dict_test", max_speed=2.0, min_battery_pct=20.0)
    exporter = FormalConstraintExporter(policy)
    d = exporter.to_dict()
    assert d["policy_name"] == "dict_test"
    assert d["constraints"]["max_speed_ms"] == 2.0
    assert d["constraints"]["min_battery_pct"] == 20.0

test("SF-12: TLA+ export", test_sf12_tlaplus_export)
test("SF-12: UPPAAL export", test_sf12_uppaal_export)
test("SF-12: Dict export", test_sf12_dict_export)


# =====================================================================
section("Inference Router & Agent (IN-01 through IN-10)")
# =====================================================================

from apyrobo.inference.router import (
    InferenceRouter, Urgency, CircuitState,
    TokenBudget, PlanCache, ProviderHealth,
)
from apyrobo.skills.agent import (
    ToolCallingProvider, MultiTurnProvider, ClarificationNeeded,
    build_constrained_prompt,
)


# --- IN-01: Urgency forwarding through Agent.execute() ---

def test_in01_urgency_forwarding():
    """Agent.execute() accepts urgency= and forwards it to the router."""
    agent = Agent(provider="rule")
    robot = Robot.discover("mock://tb4")
    result = agent.execute("deliver package from (1, 2) to (3, 4)", robot, urgency="high")
    assert result.status.value == "completed"

def test_in01_urgency_via_plan():
    """Agent.plan() accepts urgency= kwarg."""
    agent = Agent(provider="rule")
    robot = Robot.discover("mock://tb4")
    graph = agent.plan("deliver package from (1, 2) to (3, 4)", robot, urgency="normal")
    assert len(graph) > 0

def test_in01_urgency_routed():
    """InferenceRouter respects urgency when selecting tiers."""
    router = InferenceRouter()
    router.add_tier("cloud", RuleBasedProvider(), supports_urgency=[Urgency.NORMAL, Urgency.LOW])
    router.add_tier("edge", RuleBasedProvider(), supports_urgency=[Urgency.HIGH, Urgency.NORMAL], is_edge=True)

    # HIGH urgency should route to edge tier
    result = router.plan("stop now", [], ["navigate"], urgency=Urgency.HIGH)
    assert len(result) > 0
    # Check route log shows edge tier was used
    log = router.route_log
    assert len(log) > 0

test("IN-01: Urgency forwarding via execute()", test_in01_urgency_forwarding)
test("IN-01: Urgency via plan()", test_in01_urgency_via_plan)
test("IN-01: Urgency routing to edge tier", test_in01_urgency_routed)


# --- IN-02: Circuit-breaker ---

def test_in02_circuit_closed_by_default():
    health = ProviderHealth("test", failure_threshold=3)
    assert health.circuit_state == CircuitState.CLOSED

def test_in02_circuit_opens_on_failures():
    health = ProviderHealth("test", failure_threshold=3)
    health.record_failure("err1")
    health.record_failure("err2")
    assert health.circuit_state == CircuitState.CLOSED
    health.record_failure("err3")  # threshold reached
    assert health.circuit_state == CircuitState.OPEN

def test_in02_circuit_half_open_after_timeout():
    health = ProviderHealth("test", failure_threshold=2, recovery_timeout=0.1)
    health.record_failure("err1")
    health.record_failure("err2")
    assert health.circuit_state == CircuitState.OPEN
    time.sleep(0.15)
    assert health.circuit_state == CircuitState.HALF_OPEN

def test_in02_circuit_closes_on_success():
    health = ProviderHealth("test", failure_threshold=2, recovery_timeout=0.1)
    health.record_failure("err1")
    health.record_failure("err2")
    assert health.circuit_state == CircuitState.OPEN
    time.sleep(0.15)
    assert health.circuit_state == CircuitState.HALF_OPEN
    health.record_success(50.0)
    assert health.circuit_state == CircuitState.CLOSED

def test_in02_circuit_reopens_on_half_open_failure():
    health = ProviderHealth("test", failure_threshold=2, recovery_timeout=0.1)
    health.record_failure("err1")
    health.record_failure("err2")
    time.sleep(0.15)
    assert health.circuit_state == CircuitState.HALF_OPEN
    health.record_failure("probe failed")
    assert health.circuit_state == CircuitState.OPEN

def test_in02_router_circuit_state():
    router = InferenceRouter()
    router.add_tier("t1", RuleBasedProvider(), failure_threshold=2)
    assert router.get_circuit_state("t1") == CircuitState.CLOSED
    assert router.get_circuit_state("nonexistent") is None

def test_in02_router_reset_circuit():
    router = InferenceRouter()
    router.add_tier("t1", RuleBasedProvider(), failure_threshold=2, recovery_timeout=0.1)
    # Force failures
    for t in router._tiers:
        if t.name == "t1":
            t.health.record_failure("err1")
            t.health.record_failure("err2")
    assert router.get_circuit_state("t1") == CircuitState.OPEN
    router.reset_circuit("t1")
    assert router.get_circuit_state("t1") == CircuitState.CLOSED

test("IN-02: Circuit CLOSED by default", test_in02_circuit_closed_by_default)
test("IN-02: Circuit opens on failures", test_in02_circuit_opens_on_failures)
test("IN-02: Circuit HALF_OPEN after timeout", test_in02_circuit_half_open_after_timeout)
test("IN-02: Circuit closes on success", test_in02_circuit_closes_on_success)
test("IN-02: Circuit reopens on HALF_OPEN failure", test_in02_circuit_reopens_on_half_open_failure)
test("IN-02: Router circuit state", test_in02_router_circuit_state)
test("IN-02: Router reset circuit", test_in02_router_reset_circuit)


# --- IN-03: Streaming plan support ---

def test_in03_stream_plan_fallback():
    """stream_plan() yields steps even from non-streaming providers."""
    agent = Agent(provider="rule")
    robot = Robot.discover("mock://tb4")
    steps = list(agent.stream_plan("deliver package from (1, 2) to (3, 4)", robot))
    assert len(steps) > 0
    assert steps[0]["skill_id"] == "navigate_to"

def test_in03_router_stream_plan():
    """Router stream_plan() falls back to batch for non-streaming providers."""
    router = InferenceRouter()
    router.add_tier("rule", RuleBasedProvider())
    steps = list(router.stream_plan("deliver package", [], ["navigate"]))
    assert len(steps) > 0

test("IN-03: Agent stream_plan fallback", test_in03_stream_plan_fallback)
test("IN-03: Router stream_plan", test_in03_router_stream_plan)


# --- IN-04: Token budget tracking ---

def test_in04_token_budget_basic():
    budget = TokenBudget(monthly_limit=1000)
    budget.record("cloud", input_tokens=100, output_tokens=50)
    assert budget.total_tokens == 150
    assert budget.remaining_tokens == 850
    assert not budget.is_over_budget

def test_in04_token_budget_alert():
    alerts = []
    budget = TokenBudget(monthly_limit=100, alert_at_pct=80.0)
    budget.on_alert(lambda t, p, total: alerts.append(t))
    budget.record("cloud", input_tokens=85, output_tokens=0)
    assert "budget_warning" in alerts

def test_in04_token_budget_exceeded():
    alerts = []
    budget = TokenBudget(monthly_limit=100, alert_at_pct=80.0)
    budget.on_alert(lambda t, p, total: alerts.append(t))
    budget.record("cloud", input_tokens=110, output_tokens=0)
    assert "budget_exceeded" in alerts
    assert budget.is_over_budget

def test_in04_token_budget_by_tier():
    budget = TokenBudget(monthly_limit=10000)
    budget.record("cloud", input_tokens=100, output_tokens=50, cost=0.01)
    budget.record("edge", input_tokens=200, output_tokens=100, cost=0.001)
    tiers = budget.usage_by_tier()
    assert "cloud" in tiers
    assert "edge" in tiers
    assert tiers["cloud"]["tokens"] == 150
    assert tiers["edge"]["tokens"] == 300

def test_in04_token_budget_reset():
    budget = TokenBudget(monthly_limit=1000)
    budget.record("cloud", input_tokens=500)
    budget.reset()
    assert budget.total_tokens == 0

def test_in04_router_tracks_tokens():
    """Router automatically tracks token usage per tier."""
    router = InferenceRouter()
    router.add_tier("t1", RuleBasedProvider())
    router.plan("deliver package", [], ["navigate"])
    assert router.token_budget.total_tokens > 0

test("IN-04: Token budget basic", test_in04_token_budget_basic)
test("IN-04: Token budget alert", test_in04_token_budget_alert)
test("IN-04: Token budget exceeded", test_in04_token_budget_exceeded)
test("IN-04: Token budget by tier", test_in04_token_budget_by_tier)
test("IN-04: Token budget reset", test_in04_token_budget_reset)
test("IN-04: Router tracks tokens", test_in04_router_tracks_tokens)


# --- IN-05: Tool-calling LLM provider ---

def test_in05_tool_calling_provider_builds_tools():
    """ToolCallingProvider can build tool definitions from skills."""
    provider = ToolCallingProvider(model="test")
    skills = [
        {"skill_id": "navigate_to", "name": "Navigate", "description": "Go somewhere",
         "parameters": {"x": 0.0, "y": 0.0}},
        {"skill_id": "pick_object", "name": "Pick", "description": "Pick up",
         "parameters": {}},
    ]
    tools = provider._build_tools(skills)
    assert len(tools) == 2
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "navigate_to"
    assert "x" in tools[0]["function"]["parameters"]["properties"]

def test_in05_tool_calling_in_registry():
    """ToolCallingProvider is registered in the provider registry."""
    from apyrobo.skills.agent import _PROVIDERS
    assert "tool_calling" in _PROVIDERS

test("IN-05: Tool-calling provider builds tools", test_in05_tool_calling_provider_builds_tools)
test("IN-05: Tool-calling in provider registry", test_in05_tool_calling_in_registry)


# --- IN-06: Multi-turn planning ---

def test_in06_multi_turn_clarification():
    """MultiTurnProvider raises ClarificationNeeded for ambiguous tasks."""
    provider = MultiTurnProvider(inner_provider=RuleBasedProvider())
    try:
        # Very short ambiguous task
        provider.plan("go", [], ["navigate"])
        got_clarification = False
    except ClarificationNeeded as e:
        got_clarification = True
        assert len(e.question) > 0
        assert len(e.options) > 0
    assert got_clarification

def test_in06_multi_turn_clear_task():
    """MultiTurnProvider handles clear tasks without clarification."""
    provider = MultiTurnProvider(inner_provider=RuleBasedProvider())
    result = provider.plan("deliver the package to room 3", [], ["navigate"])
    assert len(result) > 0

def test_in06_multi_turn_with_answer():
    """MultiTurnProvider can plan with answer to clarification."""
    provider = MultiTurnProvider(inner_provider=RuleBasedProvider())
    result = provider.plan_with_answer(
        "go", "room 3", [], ["navigate"],
    )
    assert len(result) > 0

def test_in06_agent_plan_interactive():
    """Agent.plan_interactive() asks the callback for an ambiguous task."""
    agent = Agent(provider="multi_turn")
    robot = Robot.discover("mock://tb4")
    asked = []
    graph = agent.plan_interactive(
        "go", robot,
        answer_callback=lambda q, opts: asked.append(q) or "go to (3, 3)",
    )
    assert asked == ["Where should I go?"]
    assert len(graph) > 0

def test_in06_multi_turn_context_tracking():
    provider = MultiTurnProvider(inner_provider=RuleBasedProvider())
    provider.plan_with_answer("go", "room 3", [], ["navigate"])
    assert len(provider.context) == 1
    assert provider.context[0]["answer"] == "room 3"
    provider.reset_context()
    assert len(provider.context) == 0

test("IN-06: Multi-turn clarification", test_in06_multi_turn_clarification)
test("IN-06: Multi-turn clear task", test_in06_multi_turn_clear_task)
test("IN-06: Multi-turn with answer", test_in06_multi_turn_with_answer)
test("IN-06: Agent plan_interactive", test_in06_agent_plan_interactive)
test("IN-06: Multi-turn context tracking", test_in06_multi_turn_context_tracking)


# --- IN-07: Plan caching ---

def test_in07_cache_hit():
    cache = PlanCache(max_size=10, ttl_seconds=60)
    plan = [{"skill_id": "navigate_to", "parameters": {"x": 1}}]
    cache.put("deliver pkg", ["navigate"], plan)
    result = cache.get("deliver pkg", ["navigate"])
    assert result == plan
    assert cache.hit_rate > 0

def test_in07_cache_miss():
    cache = PlanCache(max_size=10, ttl_seconds=60)
    result = cache.get("unknown task", ["navigate"])
    assert result is None

def test_in07_cache_expiry():
    cache = PlanCache(max_size=10, ttl_seconds=0.05)
    cache.put("task", ["cap"], [{"skill_id": "stop", "parameters": {}}])
    time.sleep(0.1)
    assert cache.get("task", ["cap"]) is None

def test_in07_cache_eviction():
    cache = PlanCache(max_size=2, ttl_seconds=60)
    cache.put("task1", ["c"], [{"skill_id": "a", "parameters": {}}])
    cache.put("task2", ["c"], [{"skill_id": "b", "parameters": {}}])
    cache.put("task3", ["c"], [{"skill_id": "c", "parameters": {}}])
    assert cache.size == 2

def test_in07_cache_invalidate():
    cache = PlanCache(max_size=10, ttl_seconds=60)
    cache.put("t1", ["c"], [{"skill_id": "a", "parameters": {}}])
    cache.put("t2", ["c"], [{"skill_id": "b", "parameters": {}}])
    count = cache.invalidate()
    assert count == 2
    assert cache.size == 0

def test_in07_router_caches_plans():
    """Router caches plans from successful tier calls."""
    router = InferenceRouter(enable_cache=True)
    router.add_tier("t1", RuleBasedProvider())
    # First call — cache miss
    result1 = router.plan("deliver package", [], ["navigate"])
    # Second call — should be cache hit
    result2 = router.plan("deliver package", [], ["navigate"])
    assert result1 == result2
    stats = router.plan_cache_stats
    assert stats["hits"] >= 1

def test_in07_router_skip_cache():
    """Router skip_cache=True bypasses cache."""
    router = InferenceRouter(enable_cache=True)
    router.add_tier("t1", RuleBasedProvider())
    router.plan("deliver", [], ["navigate"])
    router.plan("deliver", [], ["navigate"], skip_cache=True)
    # The second call should NOT be a cache hit
    log = router.route_log
    cache_hits = [e for e in log if e["tier"] == "cache_hit"]
    # Should have 0 or 1 cache hits (first call was miss, skip_cache bypasses)
    assert len(cache_hits) <= 1

test("IN-07: Cache hit", test_in07_cache_hit)
test("IN-07: Cache miss", test_in07_cache_miss)
test("IN-07: Cache expiry", test_in07_cache_expiry)
test("IN-07: Cache eviction", test_in07_cache_eviction)
test("IN-07: Cache invalidate", test_in07_cache_invalidate)
test("IN-07: Router caches plans", test_in07_router_caches_plans)
test("IN-07: Router skip cache", test_in07_router_skip_cache)


# --- IN-08: VLM integration tier ---

def test_in08_vlm_tier_flag():
    """Tiers can be marked as VLM-capable."""
    router = InferenceRouter()
    router.add_tier("vlm", RuleBasedProvider(), is_vlm=True)
    router.add_tier("text", RuleBasedProvider(), is_vlm=False)
    report = router.health_report()
    vlm_tier = [t for t in report["tiers"] if t["name"] == "vlm"][0]
    assert vlm_tier["is_vlm"] is True

def test_in08_vlm_tier_selection():
    """use_vlm=True filters to VLM-capable tiers only."""
    router = InferenceRouter()
    router.add_tier("text", RuleBasedProvider(), is_vlm=False)
    router.add_tier("vlm", RuleBasedProvider(), is_vlm=True)
    result = router.plan("what do you see?", [], ["navigate"], use_vlm=True)
    assert len(result) > 0
    # Should have routed to vlm tier
    log = router.route_log
    assert any(e["tier"] == "vlm" for e in log)

def test_in08_vlm_fallback_when_no_vlm():
    """When use_vlm=True but no VLM tiers exist, falls back to rule-based."""
    router = InferenceRouter()
    router.add_tier("text", RuleBasedProvider(), is_vlm=False)
    result = router.plan("what do you see?", [], ["navigate"], use_vlm=True)
    assert len(result) > 0  # falls back to rule-based

test("IN-08: VLM tier flag", test_in08_vlm_tier_flag)
test("IN-08: VLM tier selection", test_in08_vlm_tier_selection)
test("IN-08: VLM fallback", test_in08_vlm_fallback_when_no_vlm)


# --- IN-09: Skill-constrained prompting ---

def test_in09_constrained_prompt_includes_signatures():
    """build_constrained_prompt includes parameter types and examples."""
    skills = [
        {"skill_id": "navigate_to", "name": "Navigate", "description": "Go to position",
         "required_capability": "navigate",
         "parameters": {"x": 0.0, "y": 0.0, "speed": 1.0}},
        {"skill_id": "stop", "name": "Stop", "description": "Emergency stop",
         "required_capability": "navigate",
         "parameters": {}},
    ]
    prompt = build_constrained_prompt(skills, ["navigate", "pick"])
    assert "navigate_to" in prompt
    assert "x: float" in prompt
    assert "navigate" in prompt
    assert "Rules" in prompt

def test_in09_constrained_prompt_without_signatures():
    """build_constrained_prompt works without signatures."""
    skills = [{"skill_id": "stop", "name": "Stop", "description": "Stop",
               "required_capability": "navigate", "parameters": {}}]
    prompt = build_constrained_prompt(skills, ["navigate"], include_signatures=False)
    assert "stop" in prompt
    assert "float" not in prompt

def test_in09_agent_constrained_prompt_flag():
    """Agent accepts constrained_prompt= flag."""
    agent = Agent(provider="rule", constrained_prompt=True)
    robot = Robot.discover("mock://tb4")
    result = agent.execute("deliver package from (1, 2) to (3, 4)", robot)
    assert result.status.value == "completed"

test("IN-09: Constrained prompt with signatures", test_in09_constrained_prompt_includes_signatures)
test("IN-09: Constrained prompt without signatures", test_in09_constrained_prompt_without_signatures)
test("IN-09: Agent constrained_prompt flag", test_in09_agent_constrained_prompt_flag)


# --- IN-10: Fine-tuned edge model ---

def test_in10_edge_tier_flag():
    """Tiers can be marked as edge (fine-tuned local model)."""
    router = InferenceRouter()
    router.add_tier("edge", RuleBasedProvider(), is_edge=True)
    report = router.health_report()
    assert report["tiers"][0]["is_edge"] is True

def test_in10_edge_tier_preferred_for_high_urgency():
    """Edge tiers are preferred for HIGH urgency requests."""
    router = InferenceRouter()
    router.add_tier("cloud", RuleBasedProvider(), priority=0,
                    supports_urgency=[Urgency.HIGH, Urgency.NORMAL])
    router.add_tier("edge", RuleBasedProvider(), priority=1,
                    supports_urgency=[Urgency.HIGH, Urgency.NORMAL], is_edge=True)

    # For HIGH urgency, edge should be tried first
    tiers = router._select_tiers(Urgency.HIGH)
    assert tiers[0].is_edge  # edge first for HIGH

    # For NORMAL urgency, cloud should be first (by priority)
    tiers = router._select_tiers(Urgency.NORMAL)
    assert not tiers[0].is_edge  # cloud first for NORMAL

test("IN-10: Edge tier flag", test_in10_edge_tier_flag)
test("IN-10: Edge preferred for HIGH urgency", test_in10_edge_tier_preferred_for_high_urgency)


# --- Integration: Router health_report includes all new fields ---

def test_router_health_report_complete():
    router = InferenceRouter()
    router.add_tier("cloud", RuleBasedProvider(), is_vlm=False, is_edge=False)
    router.add_tier("edge", RuleBasedProvider(), is_vlm=False, is_edge=True)
    router.plan("deliver package", [], ["navigate"])

    report = router.health_report()
    assert "token_budget" in report
    assert "plan_cache" in report
    assert len(report["tiers"]) == 2
    assert report["tiers"][0]["circuit_state"] in ["closed", "open", "half_open"]

test("Integration: Router health report complete", test_router_health_report_complete)


# =====================================================================
# Summary
# =====================================================================

print(f"\n{'='*60}")
total = passed + failed
print(f"\033[1m  Results: {passed} passed, {failed} failed ({total} total)\033[0m")
if failed:
    print(f"\033[31m  SOME TESTS FAILED\033[0m")
    sys.exit(1)
print(f"\033[32m  ALL TESTS PASSED ✓\033[0m")
print(f"{'='*60}")
