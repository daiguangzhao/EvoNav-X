# Third-party notices

EvoNav-X builds on the projects below. Their licenses apply to the parts named here.

## habitat-lab v0.1.7

`thirdparty/habitat-lab/habitat/` is the `habitat` package of [habitat-lab](https://github.com/facebookresearch/habitat-lab)
v0.1.7, MIT License, Copyright (c) Facebook, Inc. and its affiliates; see `thirdparty/habitat-lab/LICENSE`.
One line differs from the release: in `habitat/tasks/vln/vln.py` the instruction sensor's observation space is
`spaces.Discrete(4)` instead of `spaces.Discrete(0)`, because gym 0.26 does not accept an empty discrete space. The
sensor's observations are unchanged.

## VLN-CE and Open-Nav

`habitat_extensions/` (the R2R-CE dataset loader, the simulator and the navigation measures) comes from
[Open-Nav](https://github.com/YanyuanQiao/Open-Nav), Apache License 2.0 (`thirdparty/licenses/Open-Nav-LICENSE`), which
takes it from [VLN-CE](https://github.com/jacobkrantz/VLN-CE), MIT License, Copyright (c) 2020 Jacob Krantz, Erik Wijmans,
Arjun Majumdar, Dhruv Batra, Stefan Lee (`thirdparty/licenses/VLN-CE-LICENSE`). Our changes to the Open-Nav files:

- `task.py`: the episode filter keeps the requested episode order;
- `nav.py`, `config/default.py`: one more forward action, not used in this repository;
- `__init__.py`: does not import `obs_transformers`, which is not used.

The `VLNCEEnv` class in `runtime/habitat_env.py` is a reduced copy of `VLNCEDaggerEnv` from the same projects.

The 100 episodes in `splits/r2r_ce_100/` are the R2R-CE val-unseen subset used by Open-Nav. The episodes come from the
R2R-CE dataset of VLN-CE; the Matterport3D scenes are under the [Matterport3D terms of use](https://niessner.github.io/Matterport/).
