# The model image of this repo (ROS Noetic, Gazebo 11, NEST 3.4 (commit 41892a5), Python 3.8; docker/image.env MODEL_IMAGE)
# plus the official ROS packages of the Universal Robots UR5e (universal_robot: ur_description, ur_gazebo).
# Build: robots/ur5e/docker/run.bash build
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
# the arm on a 0.8 m pedestal (14 of its 30 test start poses go below its base): ur_gazebo's own files with the base
# raised, and a visual-only pedestal
COPY ur5e_pedestal.xacro load_ur5e_pedestal.launch.xml ur5e_gazebo.launch pedestal.sdf /opt/
# self-collision off, as on the other arms: with it on, the arm caught on itself between test poses and Gazebo's
# physics then wound its joints several turns past their limits, so no later start pose could be reached
RUN sed -i 's|<selfCollide>true</selfCollide>|<selfCollide>false</selfCollide>|' /opt/ros/noetic/share/ur_gazebo/urdf/ur_macro.xacro
