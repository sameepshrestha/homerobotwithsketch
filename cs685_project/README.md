# cs685_project

CS685 final project for the Hello Robot Stretch in MuJoCo. The robot explores and maps a house, builds a knowledge base of rooms, furniture, and items from RGB-D views, and executes natural-language commands to move items around the house.

House preparation (`tools/prepare_house.sh`) runs SLAM exploration, collects head-camera views across free space, detects surfaces, sinks, and drawers from depth (optionally with YOLOE + SAM labels), computes reachable standing spots and room regions, and scans for items. At task time, `run_task` translates the user's request into PDDL goals using a local Ollama model (`qwen3.5:9b`), plans with Fast Downward (`unified_planning`) over `config/domain.pddl`, and executes navigation, grasping, placing, and drawer skills while checking results with the cameras.

## Setup

This submission has three ROS 2 packages: `cs685_project` (this package), plus our earlier milestone packages `cs685_nav` (its `odom_tf` node is used for SLAM and AMCL bringup) and `cs685_cv`. They need the course workspace (`cs685_fall26_materials`, `stretch_ros2`) and ROS 2 Humble with Nav2 and `slam_toolbox`.

Copy all three packages into `~/ament_ws/src` (the scripts expect this location) and build them:

```bash
cp -r cs685_project cs685_nav cs685_cv ~/ament_ws/src/
cd ~/ament_ws
colcon build --packages-select cs685_project cs685_nav cs685_cv
source install/setup.bash
```

Install YOLOE (`ultralytics >= 8.4`) into a separate directory so system packages stay untouched, then download the weights:

```bash
pip install --no-deps --target ~/.local/yoloe_pkgs ultralytics==8.4.228 polars ftfy wcwidth regex nvidia-ml-py
mkdir -p ~/.cache/cs685_models && cd ~/.cache/cs685_models
PYTHONPATH=~/.local/yoloe_pkgs python3 -c "from ultralytics import YOLOE; YOLOE('yoloe-26s-seg.pt')"
export PYTHONPATH=~/.local/yoloe_pkgs:$PYTHONPATH
```

Start Ollama and pull the goal translation model:

```bash
ollama serve &
ollama pull qwen3.5:9b
```

To test command translation on its own:

```bash
python3 -m cs685_project.llm_goals config/known_house_kb.json "put the jam jar on the coffee table"
```

## Running

### Prepare a house from scratch

```bash
tools/prepare_house.sh ~/cs685_houses/my_house
```

Each stage saves its output in the target folder (`map.yaml`, `views/`, `kb_furniture.json`, `map_nav.yaml`, `kb.json`) and is skipped on reruns if already done. Optional flags: `--stages 1,2,3,4`, `--labels learned`, `--explore-min 150`, `--keep-sim`.

### Run a task

`tools/run_e2e.sh` restarts the sim, loads a map, and runs `run_task` (pass `MAP=.../maps/known_house_nav.yaml` to use the furniture-stamped nav map; `tools/sim_up.sh` defaults to `maps/known_house.yaml`):

```bash
MAP=~/ament_ws/src/cs685_project/maps/known_house_nav.yaml \
KB=~/ament_ws/src/cs685_project/config/known_house_kb.json \
  tools/run_e2e.sh ~/cs685_runs/test1 "put the jam jar on the coffee table"
```

Or bring up the sim once and run commands directly or via the web UI (`http://localhost:8085`):

```bash
MAP=~/ament_ws/src/cs685_project/maps/known_house_nav.yaml tools/sim_up.sh ~/cs685_runs/sim
ros2 run cs685_project run_task --ros-args \
  -p kb:=$HOME/ament_ws/src/cs685_project/config/known_house_kb.json \
  -p command:="put the milk carton on the nightstand"

# or launch the local web UI
ros2 run cs685_project task_ui
```

Stop all sim and ROS 2 processes with `tools/stop_sim.sh`.

## Main Components

- **Task & skills**: `task.py`, `skills.py`, `llm_goals.py`, `kb.py`, `planner.py`, `geometry.py`
- **Perception & mapping**: `perception.py`, `detector.py`, `furniture.py`, `furniture_ov.py`, `waypoints.py`, `rooms.py`, `nav_map.py`, `prepare_house.py`, `map_house.py`, `collect_views.py`, `scan_items.py`
- **Sim & UI**: `sim_driver.py`, `explore_map_filter.py`, `task_ui.py`, `trace.py`, `ui/index.html`

Note that the simulator stamps TF and sensor topics with wall time while `/clock` uses sim time, so `use_sim_time` is kept `false`. Only prismatic drawers with horizontal bar handles are supported, and item search only checks open surfaces rather than opening closed drawers.
