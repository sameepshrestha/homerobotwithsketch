# CS685 final project submission

Three ROS 2 packages for the Hello Robot Stretch in MuJoCo:

- `cs685_project`: the project (exploration, mapping, knowledge base, natural-language tasks). Setup and usage: [cs685_project/README.md](cs685_project/README.md).
- `cs685_nav`: milestone 4 navigation package; `cs685_project` uses its `odom_tf` node.
- `cs685_cv`: milestone vision package.

Requires the course workspace (`cs685_fall26_materials`, `stretch_ros2`) and ROS 2 Humble with Nav2 and `slam_toolbox`.
