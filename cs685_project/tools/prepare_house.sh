#!/bin/bash
source $HOME/ament_ws/install/setup.bash
exec python3 -m cs685_project.prepare_house "$@"
