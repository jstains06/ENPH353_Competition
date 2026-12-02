# controller_pkg — ENPH 353 Fizz Detective

Autonomous driving and signboard recognition package for ENPH 353.

## Package Layout
- `controller_pkg/signboard_vision_node.py` — ROS2 vision node (board detection, 36-class TFLite CNN inference, consensus voting, `/score_tracker` publisher).
- `controller_pkg/detect_and_warp.py` — HSV blue border detection and `320x256` perspective flattening.
- `controller_pkg/segment_chars.py` — Dynamic inner-banner cropping and `(32, 32)` character tile extraction.
- `controller_pkg/eval_char_cnn.py` — Batched CPU inference wrapper (`ai-edge-litert`).
- `controller_pkg/clue_tracker.py` — Levenshtein Clue ID matcher (`1..8`), multi-frame voter, and `180 ms` cooldown queue.
- `models/char_cnn_36cls.tflite` — Trained `79,484`-parameter 36-class character CNN.
- `controller_pkg/bridge_drive.py` — Camera-based bridge perception and PD steering.
- `launch/competition.launch.py` — Launches driving and signboard recognition together.

## One-Time Python Environment Setup (`~/tflite_venv`)
On any machine running `signboard_vision_node`, create the system-site-packages venv once:

    python3 -m venv --system-site-packages ~/tflite_venv
    ~/tflite_venv/bin/pip install "numpy<2" ai-edge-litert

## ROS2 Topic Interface (Vision <-> Driving Handshake)

### Subscribed by Vision
- `/camera/image_raw` (`sensor_msgs/msg/Image`, `SensorDataQoS` depth 1) — Raw `720x480` simulation camera feed.
- `/clock` (`rosgraph_msgs/msg/Clock`, `SensorDataQoS`) — Monitors sim time for automatic `-1,NA` stop at `236.0 s`.
- `/vision/stop_run` (`std_msgs/msg/Bool`, depth 10) — Optional signal to send `-1,NA` when running the vision node standalone.

### Published by Vision
- `/clue_submission` (`std_msgs/msg/String`, depth 10) — Formatted `TeamID,Password,ClueID,VALUE` in the competition launch. The driver forwards clues to `/score_tracker` between its timer messages. Standalone vision publishes directly to `/score_tracker`.
- `/vision/board_in_view` (`std_msgs/msg/Bool`, depth 10) — `True` while an unlocked signboard is in reading range; flips `False` immediately once locked.
- `/vision/debug_image` (`sensor_msgs/msg/Image`, depth 1) — Annotated debug feed (rendered only when a viewer is subscribed).

## Launch Command

    source /opt/ros/jazzy/setup.bash
    source ~/2026_competition_ws/install/setup.bash
    ros2 launch controller_pkg competition.launch.py team_id:=FizzBot password:=pw123

The driving node samples one in three camera frames during the water crossing.
It aligns at the dirt exit stripe and approaches clue 7 using timed moves.
After scanning clue 7, the robot turns back toward the tunnel and drives
straight for a fixed simulation duration aimed at the middle of the tunnel.
It then respawns on the pink line outside the entrance, facing west.
The climb uses velocity commands timed by the simulation clock. At the
summit the camera centers the final clue before the robot parks for the scan.
For practice, use `stop_at_tunnel:=true` to stop after the clue 7 scan.
Use `mountain_only:=true` to respawn directly on the pink line and practice the climb.
Use `bridge_vision:=false` to compare against the original timed route.
These arguments also work with `control.launch.xml` for driving without the
signboard reader.

During an active round, press `r` in Gazebo to reset to the starting box and
replay the driving route. The competition clock keeps running and submitted
clues carry over. If driving stops after a navigation error, the controller
waits for a reset until the round expires.

The competition launch reads `/camera/image_raw` and `/clock` from the
simulator. The driver uses Gazebo's pose service for the pink-line respawn.
The Gazebo Harmonic Python packages `python3-gz-msgs10` and
`python3-gz-transport13` support that request. The fixed-step physics controls
are available through `control.launch.xml` for practice.

The signboard reader also runs standalone with `vision.launch.py`.
