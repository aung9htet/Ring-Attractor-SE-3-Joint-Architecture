"""The RAK model on PAL's Kangaroo arms in MuJoCo, through ROS 2 in lock step, to compare robots (Fig. 6). See README.md.

Importing this package registers the two Kangaroo arms (``kangaroo_left4``, ``kangaroo_right4``) in the shared chain
table, so the rest of the repository is used unchanged.
"""

try:
    from .chains import register
except ImportError:               # on a host without NumPy: only ``python3 -m kangaroo_rak status`` is used there
    pass
else:
    register()
