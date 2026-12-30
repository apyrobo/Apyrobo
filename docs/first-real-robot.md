# From `mock://` to your first real robot

This is the order to go in when you move `apyrobo mcp` from the simulated robot
to hardware. It assumes a ROS 2 mobile robot running Nav2, and that the
[try-out in `docs/mcp.md`](mcp.md) already works for you.

**Read this first.** APYROBO is a software check between a model and a robot. It
is not a certified safety system and it does not replace a hardware e-stop. Keep
the robot's own e-stop within reach for every step below, and keep its bumpers,
cliff sensors and other onboard protection on.

CI runs this stack against a simulated TurtleBot3 with Nav2 in Gazebo, not
against real hardware. Each step below was run on `mock://` or printed as a
config. The commands in step 1 and in "Start on the robot" need a live ROS 2
robot, so CI does not run them.

Tested versions: CI runs the Nav2-in-Gazebo jobs on ROS 2 Humble only
(`docker/Dockerfile.gazebo`, Gazebo Classic). A Jazzy profile with Gazebo
Harmonic exists in `docker/docker-compose.yml` (`gz-jazzy-nav`) but is not in
CI, and Kilted and Lyrical are not tested. From Nav2, `ros2://` uses only the
NavigateToPose and ComputePathToPose actions and the `speed_limit` topic, and
reports a goal Nav2 rejects or aborts as failed; with no Nav2 running it drives
on `/cmd_vel` instead. On another distro, run step 3 and a slow first drive
before you trust it.

## 1. Find your coordinates in the map frame

No-go zones and allowed areas are axis-aligned rectangles in metres, in the map
frame (in a `--policy-file`, either may also be a polygon,
`points: [[x, y], ...]`): goals go to Nav2 in `map`, and Nav2's route comes
back in it.

Check `position_frame` in `robot_status`. On `ros2://` the position comes from
the map-to-base transform when TF has a fresh one, and the field says `map`. If
it says `odom`, localisation is not running or has stopped: the position is raw
odometry, which only matches the map if the robot started at the map's origin
and has not drifted, and the checks that use the robot's position are off by
that difference. Fix localisation before you trust them.

To read a point, open your map in RViz with the fixed frame set to `map`, use
the Publish Point tool on the spot, and watch the result:

```bash
ros2 topic echo /clicked_point
```

Take the corners of each place the robot must stay out of, and of the area it
may work in. Add a margin: the robot has a width, and zones are checked against
its centre.

## 2. Write a policy file

Start from a comment-rich example in
[`examples/policies/`](../examples/policies/), or from this:

```yaml
name: first-robot
base: default
max_speed: 0.2          # m/s; start low
max_angular_speed: 0.5  # rad/s

no_go_zones:
  - name: stairs
    x_min: 2.0
    y_min: 2.0
    x_max: 4.0
    y_max: 4.0

allowed_areas:
  - name: room
    x_min: -1.0
    y_min: -1.0
    x_max: 5.0
    y_max: 5.0

check_zones_during_move: true  # also check while the robot drives
watchdog_interval: 0.5         # seconds between those checks
```

With `allowed_areas` set, a target outside every area is refused, so a place you
forgot to write down is off limits. Nav2's planned route is checked too: a plan
that leaves the areas on the way to an allowed target is refused, so two areas
with a gap between them need a third area joining them. A robot that starts
outside every area may drive in.

The last two lines turn on the drive-time check, which is off by default. While
a move runs, the server reads the position the robot reports every 0.5 s and
stops the robot once it has entered a no-go zone or left the allowed areas. It
reads the robot's reported position, not sensors. On `ros2://` it also stops the
robot when no odometry has arrived for more than 1 s. See
[Check the drive, not only the plan](mcp.md#check-the-drive-not-only-the-plan).

The file can also name the spots you send the robot to, like `kitchen: [4.0, 1.5]`
under `places:`, read off the map the same way. See
[Name the places](mcp.md#name-the-places).

## 3. Check it on `mock://`

Install APYROBO from GitHub on the robot, in a shell where ROS 2 is sourced, so
the same install runs this check and the server in step 4. `apyrobo mcp` is not
in the PyPI release (4.0.0), so `pip install apyrobo` gives a command without
it, and a `uvx` try-out leaves nothing installed. The virtual environment sees
the system's `rclpy`; activate it again in every new shell.
[`TURTLEBOT4.md` step 1](TURTLEBOT4.md#1-install-apyrobo-next-to-ros-2) also
lists the Nav2 message packages to install.

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages ~/apyrobo-venv
. ~/apyrobo-venv/bin/activate
pip install "git+https://github.com/apyrobo/Apyrobo"
```

Then run the check:

```bash
apyrobo mcp selftest --policy-file first-robot.yaml --confirm-moves
```

This moves no hardware. It runs a normal move, shows an over-limit move clamped,
and tries each zone and a target outside your areas. It exits 0 if all of that
held. Read the `warn` lines too: they name what your policy leaves unset.

A pass only says that the limits you wrote hold. It cannot know what is missing
from your map.

## 4. Start on the robot, slow, with confirmation

Run the server on the robot, in a shell where ROS 2 is sourced and the step 3
environment is active:

```bash
source /opt/ros/jazzy/setup.bash
. ~/apyrobo-venv/bin/activate
apyrobo mcp --robot ros2://myrobot --policy-file first-robot.yaml --confirm-moves
```

The name after `ros2://` is a label for status and logs; any name works, but
it can't be left out (`ros2://` alone is refused).

Before the first move, lower the velocity limits in your Nav2 controller
parameters (for DWB, `max_vel_x` and `max_speed_xy`). `ros2://` sends
`max_speed` to Nav2's controller on its `speed_limit` topic before each goal.
CI checks that on ROS 2 Humble with DWB only, so on Jazzy or another controller
check that `ros2 topic info /speed_limit` lists a subscriber, and watch the
first drive. If nothing subscribes, the robot goes as fast as the controller
allows and the reply says `"speed_limit_applied": false`. See
[Speed on `ros2://`](mcp.md#speed-on-ros2).

`--confirm-moves` makes each `move_to`, `rotate` and `execute_task` wait for your
yes, and shows the speed the policy will allow (or says the speed comes from
Nav2's controller when nothing takes the limit). Your MCP client must support
form elicitation. If it does not, every motion command is refused, which is the
safe way round.

For the first session, clear the area of people, send one short move at a time
into open floor, and then send one target inside a no-go zone and check that it
is refused and the robot stays still. Compare where the robot ends up with where
you sent it. If they disagree, fix that before you widen anything.

At a very low speed limit the robot may turn, stand still for a while and then
start again before it drives, and Nav2 logs `Failed to make progress`. That is
Nav2's progress checker, which by default wants 0.5 m of movement within 10 s,
not a refusal by `apyrobo`. The limit slows turning too, so a half turn can use up
most of those 10 s. In Gazebo, with a TurtleBot3 burger, DWB and moves of 0.8 m
that began with a half turn, it happened in 10 of 10 moves at 0.1 m/s, 1 of 10 at
0.15 m/s and none of 10 at 0.22 m/s. Every move still arrived. Stay clear of a
robot that is standing still during a move, or call `stop` to end the move.

### Measure your stop

Before the robot drives anywhere near a zone or a person, measure how far it
goes after a stop. Two distances add up:

- Noticing. The drive-time check reads the position once per
  `watchdog_interval`, so the robot can cover speed × interval past a zone edge
  before the stop is sent: with the 0.5 s in the step 2 file, up to 0.1 m at
  0.2 m/s and 0.25 m at 0.5 m/s. Without that line the interval is 2 s, which
  is 1 m at 0.5 m/s.
- Braking. After the stop is sent, the base still needs time and floor to reach
  zero. `mock://` cannot show this: a mock stops at once.

Run the server with an audit log, in the step 4 shell on the robot, so the log
and ROS 2 read the same clock:

```bash
apyrobo mcp --robot ros2://myrobot --policy-file first-robot.yaml --confirm-moves --audit-log stop-test.jsonl
```

In a second shell on the robot, with ROS 2 sourced, record the odometry:

```bash
ros2 bag record /odom
```

At two or three speeds up to your `max_speed`, send a long move into open floor
and call `stop` halfway. For each run, note:

1. Stop sent: `stop_received` on the audit log's `stop` line (UTC), the moment
   the server read the stop, just before it told the robot. Do not use that
   line's `time`: it is written only after the interrupted move has returned and
   the stop call has finished, so the distance would come out too small.
2. Stopped: the `header.stamp` of the first `/odom` message whose
   `twist.twist.linear.x` reads zero.
3. The distance between the `/odom` pose at the first time and at the second.

Size your margins from the worst run: keep each no-go zone that far, plus
speed × interval for the drive-time check, from what it protects, or shorten
`watchdog_interval` (0.2 s is the shortest). If the braking distance alone is
more than you can accept, lower `max_speed`.

## 5. Connect your laptop over ssh

The client usually runs on a laptop. Print a config that runs the server on the
robot, so the policy is enforced there:

```bash
apyrobo mcp config claude-desktop --ssh ubuntu@robot.local \
    --ssh-setup /home/ubuntu/apyrobo-ros.bash \
    --robot ros2://myrobot --policy-file /home/ubuntu/first-robot.yaml --confirm-moves
```

Both file paths are on the robot, and login must be key-based. The setup file
sources ROS 2 and activates the step 3 environment, so the ssh shell finds
`apyrobo`:

```bash
# /home/ubuntu/apyrobo-ros.bash on the robot
source /opt/ros/jazzy/setup.bash
. /home/ubuntu/apyrobo-venv/bin/activate
```

See
[Client on your laptop, robot elsewhere](mcp.md#client-on-your-laptop-robot-elsewhere).

There is no rosbridge to install and no websocket port to open. `ros2://` talks
to ROS 2 through `rclpy` inside the server's own process, so the server has to
run where ROS 2 is sourced and on the robot's `ROS_DOMAIN_ID`. On the robot, or
over `--ssh` as above, that is the robot's own ROS 2.

If your robot uses a domain other than 0, set it in the same setup file, for
example `export ROS_DOMAIN_ID=30`. A non-interactive ssh shell may skip
`.bashrc`, and an `env` block in the client config stays on your laptop.

The server stops the robot when its client goes away, tested on `mock://`, a
slow test adapter and a Nav2 goal in Gazebo, not yet on hardware. A dead network link is not seen
until TCP gives up, so set `ClientAliveInterval` and `ClientAliveCountMax` in the
robot's `sshd_config` to bound the wait. If the server itself is killed or
freezes during a move, nothing sends the stop and Nav2 drives on to the goal
([what we saw](mcp.md#when-the-server-itself-dies)), so keep the e-stop within
reach.

## 6. Add a keepout filter for anywhere the robot must never enter

On `ros2://` with Nav2 the server checks Nav2's planned route before it sends the
goal. After that the controller can stray from the plan and Nav2 can replan.
Without the drive-time check from step 2, the server does not see that. With it,
the server stops the robot, but only after the robot is already in the zone. For
an area that matters, add a Nav2 keepout filter to both the global and the local
costmap. That is the stronger layer: it keeps Nav2 from planning into the area.
[`apyrobo mcp keepout`](mcp.md#write-a-nav2-keepout-mask) writes the mask from
your zones and prints the parameters, but it is experimental and the wiring is
yours: check in simulation that Nav2 routes around the zone.

## 7. Put collision_monitor between Nav2 and the base

APYROBO checks the target and Nav2's planned route against your policy. It
never reads a sensor. The keepout filter keeps Nav2's plans out of an area.
Neither stops the robot for a person or a box that is in front of it now.
Nav2's collision_monitor does: it reads the scan and stops or slows the
velocity command before it reaches the base.

In Nav2's words ([Collision Monitor, Nav2 docs, Jazzy](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/collision_monitor/configuring_collision_monitor_node/)),
it "performs several collision avoidance related tasks using incoming data from
the sensors, bypassing the costmap and trajectory planners", and it "does not
provide hard real-time safety certifications".

It sits on the velocity command. It reads `cmd_vel_in_topic` (default
`cmd_vel_smoothed` on Jazzy, `cmd_vel_raw` before Jazzy) and publishes to
`cmd_vel_out_topic` (default `cmd_vel`). So the base must listen to
collision_monitor's output, and Nav2's controller or velocity smoother must
publish to its input. If the base still takes commands straight from the
controller, collision_monitor runs and stops nothing.

A minimal stop zone, taken from Nav2's
[Using Collision Monitor](https://docs.nav2.org/jazzy/tutorials/general_tutorials/using_collision_monitor/using_collision_monitor/)
tutorial for Jazzy (a box 0.4 m ahead of the base, 0.6 m wide; stop when 4 or
more scan points fall inside it):

```yaml
collision_monitor:
  ros__parameters:
    base_frame_id: "base_footprint"
    odom_frame_id: "odom"
    cmd_vel_in_topic: "cmd_vel_smoothed"
    cmd_vel_out_topic: "cmd_vel"
    transform_tolerance: 0.5
    source_timeout: 5.0
    stop_pub_timeout: 2.0
    polygons: ["PolygonStop"]
    PolygonStop:
      type: "polygon"
      points: "[[0.4, 0.3], [0.4, -0.3], [0.0, -0.3], [0.0, 0.3]]"
      action_type: "stop"
      min_points: 4  # max_points: 3 for Humble
      visualize: True
      polygon_pub_topic: "polygon_stop"
    observation_sources: ["scan"]
    scan:
      type: "scan"
      topic: "scan"
```

Size the box to your robot's footprint and speed, and check the topic names
against your own launch files. A `source_timeout` under a source (here
`scan:`) overrides the node's; keep it at least two scan periods. TurtleBot3's
Jazzy `burger.yaml` sets 0.2 s for its 5 Hz lidar, and in our Gazebo runs that
stopped the robot about 100 times on one short round trip; 1.0 s stopped it
none. collision_monitor judges a scan stale by comparing its time stamp with
collision_monitor's own clock, so a clock mismatch makes every scan stale: if
the warning `Robot to stop due to invalid source` repeats and the robot never
moves, check that every Nav2 node and the sensor driver use the same clock
(`use_sim_time` on all of them in simulation; time sync such as chrony between
computers on a real robot). Test it in simulation and then at low speed with
a person at the e-stop: put an object in front of the robot and see that it
stops.

What each layer catches:

| Layer | Catches | Does not catch |
| --- | --- | --- |
| APYROBO (`apyrobo mcp`) | Speed over the cap, a target in a no-go zone or outside the allowed areas, a planned route that enters a zone; with the drive-time check, a robot that has driven into a zone or out of the areas; keeps an audit log with `--audit-log` | Anything a sensor sees; a robot leaving its planned route, until it is in a zone or outside the areas |
| Nav2 keepout filter | Plans and replans into a keepout area, on the global and local costmaps | An obstacle in front of the robot now, if the costmaps have not seen it |
| Nav2 collision_monitor | Scan points inside its zone around the robot, on every velocity command | Areas on the map; anything its sensors do not see |

Only raise `max_speed` or drop `--confirm-moves` once short supervised runs have
behaved as you expect.

## What APYROBO does not protect against

- **People and obstacles it was not told about.** It does not read sensors to
  stop for a person. That is Nav2's costmaps, collision_monitor (step 7) and
  your robot's own protection.
- **Anything outside the limits you wrote.** A hazard you left off the policy
  looks like free space, unless `allowed_areas` happens to rule out the target.
- **A wrong map or a bad localisation estimate.** Zones are only as good as the
  frame they are drawn in.
- **The path actually driven, until it breaks a limit.** The drive-time check
  stops the robot after it has entered a zone, not before. See step 6.
- **The speed of a Nav2 drive, beyond what Nav2 takes.** The limit is a
  request to Nav2's controller, tested on Humble with DWB; recovery behaviours
  use their own speeds. Keep the controller's own limits low, as step 4 says.
  `rotate` is not available on `ros2://` and returns an error.
- **Software that bypasses it.** Limits apply to commands that go through
  `apyrobo mcp`. Anything else publishing to `/cmd_vel` or sending Nav2 goals is
  not checked.
- **Failure of the machine it runs on.** It is ordinary software on an ordinary
  computer. That is what the hardware e-stop is for.
