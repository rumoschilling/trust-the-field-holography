"""Seeded off-axis hologram stacks with known ground truth. See README.md."""
from .config import MAGNETITE, SCENES, SPLITS, Config, sample_config, split_of
from .objects import Scene, make_scene
from .simulate import Truth, simulate
