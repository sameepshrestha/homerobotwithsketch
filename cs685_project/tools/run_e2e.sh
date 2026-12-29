#!/bin/bash
D=$1; CMD=$2
mkdir -p $D
P=$HOME/ament_ws/src/cs685_project
KB=${KB:-$P/config/known_house_kb.json}
$P/tools/stop_sim.sh >/dev/null 2>&1
$P/tools/sim_up.sh $D "${@:3}"
source $HOME/ament_ws/install/setup.bash
export PYTHONPATH=~/.local/yoloe_pkgs:$PYTHONPATH
echo "kb $KB, map ${MAP:-known_house}, launch args: ${*:3}" > $D/run_info.txt
start=$(date +%s)
timeout ${TASK_TIMEOUT:-3600} ros2 run cs685_project run_task --ros-args -p kb:=$KB \
  -p command:="$CMD" -p trace_dir:=$D/trace -p save_kb:=$D/kb_after.json > $D/task.log 2>&1
rc=$?
echo "exit $rc after $(( $(date +%s) - start )) s (log: $D/task.log)"
tail -n 20 $D/task.log
