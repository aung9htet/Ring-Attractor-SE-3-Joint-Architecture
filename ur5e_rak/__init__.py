"""The RAK model on the UR5e in Gazebo (ROS Noetic), in lock step, to compare robots (Fig. 6). See README.md.

Importing this package registers the arm (``ur5e``) in the shared chain table, so the rest of the repository is used
unchanged.
"""

try:
    from .chains import register
except ImportError:               # on a host without NumPy: only ``python3 -m ur5e_rak status`` is used there
    pass
else:
    register()
