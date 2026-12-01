# ROS 2 Humble + MuJoCo + PAL Kangaroo simulation, all from ROS apt binaries.
# Copied from the SO-3 repo (docker/kangaroo/Dockerfile, origin/kangaroo-migration 39a3ad9); the launch file is copied last
# so editing it keeps the NEST layer. Build: robots/kangaroo/docker/run.bash build
# Base pinned by digest (osrf/ros:humble-desktop, built 2026-09-10).
FROM osrf/ros@sha256:fb07245b32187d74350be25323d8ad2f8ca5c25c325759911a1eff2267a49c1e

# kangaroo-simulation pulls kangaroo_mujoco, kangaroo_robot, pal_sea_arm, mujoco_ros2_control, mujoco_vendor (MuJoCo).
# kangaroo-moveit-config: PAL's launch resolves it even with moveit:=False but does not declare it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ros-humble-kangaroo-simulation ros-humble-kangaroo-moveit-config \
    && rm -rf /var/lib/apt/lists/*

# Ring network: NEST 3.4 (commit 41892a5, as docker/image.env), built from source; matplotlib for the figures.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake cython3 libgsl-dev libltdl-dev libboost-dev libreadline-dev \
      python3-dev python3-numpy python3-scipy python3-pandas python3-colorcet python3-matplotlib git \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/nest/nest-simulator.git /tmp/nest-src \
    && git -C /tmp/nest-src checkout --detach 41892a50f95ddf50966e2371151b207d098e814a \
    && cmake -S /tmp/nest-src -B /tmp/nest-build -DCMAKE_INSTALL_PREFIX=/usr/local/nest \
    && cmake --build /tmp/nest-build -j"$(nproc)" && cmake --install /tmp/nest-build \
    && rm -rf /tmp/nest-build /tmp/nest-src
ENV PYTHONPATH=/usr/local/nest/lib/python3.10/site-packages

# Every interactive shell (including `docker exec`) gets ROS sourced.
RUN echo 'source /opt/ros/humble/setup.bash' >> /etc/bash.bashrc
ENV NVIDIA_DRIVER_CAPABILITIES=all

# a virtual display: MuJoCo's window opens there, never on the desktop (this build of the plugin needs a display)
RUN apt-get update && apt-get install -y --no-install-recommends xvfb && rm -rf /var/lib/apt/lists/*

COPY kangaroo_sim.launch.py /opt/kangaroo_sim.launch.py

# MuJoCo's Python bindings and software OpenGL, only for the set-up picture of Fig. 6a (experiments/robots/capture.py renders
# PAL's model off-screen; the simulation itself is PAL's mujoco_ros2_control, unchanged)
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 python3-pip && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir mujoco==3.2.7
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
