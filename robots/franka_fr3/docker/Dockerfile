# The model image of this repo (ROS Noetic, Gazebo 11, NEST 3.4 (commit 41892a5), Python 3.8; docker/image.env MODEL_IMAGE)
# plus the official ROS packages of the Franka Research 3 (franka_ros: franka_description, franka_gazebo).
# Build: robots/franka_fr3/docker/run.bash build
ARG MODEL_IMAGE
FROM ${MODEL_IMAGE}
USER root
# the model image's ROS apt key has expired (2025): take the current one before updating
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-key del F42ED6FBAB17C654 > /dev/null 2>&1 || true
RUN apt-get update && apt-get install -y --no-install-recommends ros-noetic-franka-gazebo ros-noetic-franka-description \
    && rm -rf /var/lib/apt/lists/*
# franka_gazebo's own panda.launch with the FR3 description (the released 0.10.1 has no FR3 launch)
COPY fr3_gazebo.launch /opt/fr3_gazebo.launch
# a visual-only pedestal under the base (the base is raised to 0.8 m in fr3_gazebo.launch)
COPY pedestal.sdf /opt/pedestal.sdf
