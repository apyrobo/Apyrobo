"""ros2:// robots are locked per ROS_DOMAIN_ID, not per name.

The ros2 adapter drives /cmd_vel and navigate_to_pose whatever name follows
ros2://, so two servers started as ros2://turtlebot4 and ros2://TurtleBot4
(or ros2://tb4) on one domain drive the same robot and must share one lock.
"""
from __future__ import annotations

import pytest

from apyrobo.robot_lock import RobotInUseError, RobotLock, lock_path


@pytest.fixture(autouse=True)
def domain(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "7")


@pytest.mark.parametrize("other", ["ros2://TurtleBot4", "ros2://tb4", " ros2://turtlebot4 "])
def test_names_on_one_domain_share_a_lock_file(tmp_path, other):
    assert lock_path("ros2://turtlebot4", tmp_path) == lock_path(other, tmp_path)


def test_the_second_name_on_one_domain_is_refused(tmp_path):
    first = RobotLock("ros2://turtlebot4", directory=tmp_path)
    second = RobotLock("ros2://tb4", directory=tmp_path)
    first.acquire()
    try:
        with pytest.raises(RobotInUseError):
            second.acquire()
        assert not second.held
    finally:
        first.release()
    second.acquire()
    assert second.held
    second.release()


def test_another_domain_is_another_robot(tmp_path, monkeypatch):
    seven = lock_path("ros2://turtlebot4", tmp_path)
    monkeypatch.setenv("ROS_DOMAIN_ID", "8")
    assert lock_path("ros2://turtlebot4", tmp_path) != seven


@pytest.mark.parametrize("unset", [None, "", "  ", "0", "00"])
def test_unset_or_empty_domain_is_domain_0(tmp_path, monkeypatch, unset):
    monkeypatch.setenv("ROS_DOMAIN_ID", "0")
    zero = lock_path("ros2://a", tmp_path)
    if unset is None:
        monkeypatch.delenv("ROS_DOMAIN_ID")
    else:
        monkeypatch.setenv("ROS_DOMAIN_ID", unset)
    assert lock_path("ros2://b", tmp_path) == zero


def test_leading_zeros_are_the_same_domain(tmp_path, monkeypatch):
    seven = lock_path("ros2://a", tmp_path)
    monkeypatch.setenv("ROS_DOMAIN_ID", "07")
    assert lock_path("ros2://b", tmp_path) == seven


def test_other_schemes_still_lock_per_name(tmp_path):
    assert lock_path("unitree://a", tmp_path) != lock_path("unitree://b", tmp_path)
