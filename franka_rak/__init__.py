"""The RAK model on the Franka Research 3 in Gazebo (ROS Noetic), in lock step, to compare robots (Fig. 6). See README.md.

Importing this package registers the arm (``fr3``) in the shared chain table, so the rest of the repository is used
unchanged.
"""

from .chains import register

register()
