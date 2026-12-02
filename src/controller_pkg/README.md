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
- `/vision/stop_run` (`std_msgs/msg/Bool`, depth 10) — Driving node publishes `True` after clearing the tunnel to send `-1,NA` immediately.

### Published by Vision
- `/score_tracker` (`std_msgs/msg/String`, depth 10) — Formatted `TeamID,Password,ClueID,VALUE` (`1.05 s` start delay, `180 ms` cooldown).
- `/vision/board_in_view` (`std_msgs/msg/Bool`, depth 10) — `True` while an unlocked signboard is in reading range; flips `False` immediately once locked.
- `/vision/debug_image` (`sensor_msgs/msg/Image`, depth 1) — Annotated debug feed (rendered only when a viewer is subscribed).

## Launch Command

    source /opt/ros/jazzy/setup.bash
    source ~/2026_competition_ws/install/setup.bash
    ros2 launch controller_pkg competition.launch.py team_id:=FizzBot password:=pw123

The driving node samples one in three camera frames during the water crossing.
It uses the pink dirt-exit and tunnel lines for alignment after the crossing.
The normal route includes the clue 6 and 7 stops and continues up the mountain.
For practice, use `stop_at_tunnel:=true` to stop before the timed climb.
Use `bridge_vision:=false` to compare against the original timed route.
These arguments also work with `control.launch.xml` for driving without the
signboard reader.

The signboard reader also runs standalone with `vision.launch.py`.
