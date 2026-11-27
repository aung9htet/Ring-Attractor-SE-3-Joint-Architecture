# The model image of this repo (ROS Noetic, Gazebo 11, NEST HEAD@41892a5, Python 3.8; docker/image.env MODEL_IMAGE)
# plus the official ROS packages of the Universal Robots UR5e (universal_robot: ur_description, ur_gazebo).
# Build: ur5e_rak/docker/run.bash build
ARG MODEL_IMAGE
FROM ${MODEL_IMAGE}
USER root
# the model image's ROS apt key has expired (2025): take the current one before updating
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-key del F42ED6FBAB17C654 > /dev/null 2>&1 || true
RUN apt-get update && apt-get install -y --no-install-recommends ros-noetic-ur-gazebo ros-noetic-ur-description \
    && rm -rf /var/lib/apt/lists/*
