from math import sqrt

import genesis as gs
from train import get_cfgs

gs.init(backend=gs.gpu, logging_level="warning", seed=1, performance_mode=False)

NUM_ENVS = 16
SHOW_VIEWER = True
ENV_SPACING = (1.5, 1.5)
ENVS_PER_ROW = int(sqrt(NUM_ENVS))

scene = gs.Scene(
    show_viewer=SHOW_VIEWER,
    sim_options=gs.options.SimOptions(dt=0.01),
    vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(NUM_ENVS))),
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(5.0, -5.0, 5.0),
        camera_lookat=(0.0, 0.0, 0.0),
    ),
)

plane =  scene.add_entity(gs.morphs.Plane())

robot = scene.add_entity(
    gs.morphs.URDF(
        file="./robot/urdf/go2/urdf/go2.urdf",
        pos=[0.0, 0.0, 0.42],
        quat=[1.0, 0.0, 0.0, 0.0],
    ),
)

scene.build(n_envs=NUM_ENVS, n_envs_per_row=ENVS_PER_ROW, env_spacing=ENV_SPACING)

while True:
    scene.step()
