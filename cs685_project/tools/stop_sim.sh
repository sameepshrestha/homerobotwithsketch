#!/bin/bash
pat='mujoco_driver|stretch_mujoco|sim_driver|ros2 launch|slam_toolbox|nav2|controller_server|planner_server|bt_navigator|behavior_server|lifecycle_manager|odom_tf|autonomous_explorer|robot_state_publisher|static_transform_publisher|velocity_smoother|smoother_server|waypoint_follower|map_server|amcl|collision_monitor|rviz2|detect_aruco|run_task|explore_map_filter|joint_state_publisher|collect_views|scan_items'
pids=$(pgrep -f "$pat" | grep -vw $$ | grep -vw $PPID)
[ -n "$pids" ] && kill $pids 2>/dev/null
for i in $(seq 1 10); do left=$(pgrep -f "$pat" | grep -vw $$ | grep -vw $PPID); [ -z "$left" ] && { echo "all stopped"; exit 0; }; sleep 1; done
kill -9 $left 2>/dev/null; echo "force-killed: $left"
