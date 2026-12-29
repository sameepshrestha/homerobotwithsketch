#!/bin/bash
LOG=${1:-$HOME/cs685_runs}; mkdir -p $LOG
source $HOME/ament_ws/install/setup.bash
P=$HOME/ament_ws/src/cs685_project
MAP=${MAP:-$P/maps/known_house.yaml}
if [ "$MAP" = slam ]; then MAPARG=""; else MAPARG="map:=$MAP"; fi
nohup ros2 launch cs685_project bringup.launch.py $MAPARG ${@:2} > $LOG/bringup.log 2>&1 &
for i in $(seq 1 150); do grep -q "lifecycle_manager_navigation\]: .*Managed nodes are active" $LOG/bringup.log && break; sleep 2; done
if [ "$MAP" = slam ]; then
  sleep 20
  echo "sim up (SLAM): $(grep -c 'Managed nodes are active' $LOG/bringup.log) lifecycle managers active"
  exit 0
fi
for i in $(seq 1 30); do ros2 lifecycle get /map_server 2>/dev/null | grep -q active && break; sleep 2; done
sleep 20
echo "sim up: map $MAP, map_server $(ros2 lifecycle get /map_server 2>/dev/null)"
