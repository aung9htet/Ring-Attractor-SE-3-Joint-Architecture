"""``python -m kangaroo_rak.capture``: the Kangaroo set-up picture of Fig. 6a, rendered by MuJoCo itself.

PAL's model as the simulation loads it (``kangaroo_mujoco``'s 4-DoF ``scene_empty.xml``), in its ``home`` keyframe,
with the left arm at the start of test pair 0 (as the TIAGo picture of the paper), drawn off-screen (software OpenGL)
from in front of the robot and to its left, looking at the arm. Writes ``robot_comparison/setups/kangaroo.png``. No
simulation runs and nothing is read from the screen. A picture, not a result. Run in the Kangaroo image:
``kangaroo_rak/docker/run.bash run -- 'python3 -B -m kangaroo_rak.capture'``.
"""

from __future__ import annotations

import os

SCENE = ("/opt/ros/humble/share/kangaroo_mujoco/models/mjcf_data_floating_4dof_no-end-effector_no-end-effector_fixed/"
         "scene_empty.xml")
WIDTH, HEIGHT = 640, 480


def main() -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    from reaching_benchmark.benchmark import test_pairs
    from reaching_benchmark.geometry.chains import get_chain

    from . import chains as _chains  # noqa: F401  (registers the arms)

    spec = mujoco.MjSpec.from_file(SCENE)
    # PAL's IMU and sole links carry only geoms of zero mass, which this MuJoCo version refuses to compile (the
    # simulation's newer one accepts them): 0.1 g each lets it compile; the picture is only drawn, nothing is simulated
    for body in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY):
        if body.mass == 0 and not body.explicitinertial:
            for geom in body.geoms:
                geom.mass = 1e-4
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
    chain = get_chain("kangaroo_left4")
    for joint, angle in zip(chain.joints, test_pairs(chain, 1)[0].start):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint.name)]] = angle
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    torso = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")]
    camera.lookat[:] = torso + [0.0, 0.1, 0.05]
    camera.distance, camera.azimuth, camera.elevation = 3.0, 210.0, -12.0
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    renderer.update_scene(data, camera)
    image = renderer.render()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot_comparison", "setups", "kangaroo.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.imsave(out, image)
    print("set-up picture written to", out)
    return out


if __name__ == "__main__":
    main()
