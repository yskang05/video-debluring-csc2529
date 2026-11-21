"""Train one variant with DAVIDE's basicsr training loop.

Usage (repo root):
    python -m src.train --opt src/config/rgbd_kinfilm.yml --name rgbd_kinfilm_v1 --set dataset=v1
Each experiment config (src/config/<variant>.yml) holds every parameter. Any key can be overridden with --set (e.g. in_seq_length=7 out_seq_length=5).
--name sets the run name (default: the config's `name`, <variant>_<dataset>_in<N>_seed<S>).
--use_wandb logs to wandb (project `logger.wandb.project`); without it neither wandb nor tensorboard is written.
Outputs: results/<name>/ (checkpoints, logs, config_<time>.yml = the exact config of each launch, val images;
src.eval.run later adds results/<name>/eval/ next to them) and results/tb_logger/<name>/ (tensorboard).
"""
import argparse
import copy
import importlib.metadata
import os
import os.path as osp
import shlex
import sys
import types

# wandb run files go to <repo>/wandb/ (unless WANDB_DIR is set explicitly)
os.environ.setdefault("WANDB_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# DAVIDE's pyproject install never generates basicsr/version.py, which basicsr's logger imports
_version = types.ModuleType("basicsr.version")
_version.__version__ = importlib.metadata.version("basicsr")
sys.modules.setdefault("basicsr.version", _version)

import basicsr.data  # noqa: E402
import basicsr.models
import basicsr.models.archs
import basicsr.utils.options as basicsr_options
from basicsr import train as basicsr_train
from basicsr.utils import get_time_str

from src.models import arch, model
from src import dataloader
from src.options import load_options, save_config, split_overrides

# make our classes visible to basicsr's type-name lookup (config `type:` fields)
basicsr.models.archs._arch_modules.append(arch)
basicsr.data._dataset_modules.append(dataloader)
basicsr.models._model_modules.append(model)

if __name__ == "__main__":
    command = shlex.join(["python", "-m", "src.train", *sys.argv[1:]])
    pre = argparse.ArgumentParser(add_help=False)  # our flags; the rest goes to basicsr's own parser
    pre.add_argument("--name", default=None, help="run name -> results/<name>/ (default: the config's `name`)")
    pre.add_argument("--use_wandb", action="store_true", help="log to wandb (off by default)")
    args, rest = pre.parse_known_args(sys.argv[1:])
    sys.argv, overrides = split_overrides([sys.argv[0], *rest])
    if args.name:
        overrides.append(f"name={args.name}")  # an override, so ${name} interpolations (wandb id) follow it
    if not args.use_wandb:
        # basicsr starts wandb only when logger.wandb.project is set; tensorboard only feeds wandb, so drop it too
        overrides += ["logger.wandb.project=null", "logger.use_tb_logger=false"]
    resolved: dict = {}  # this launch's config, before basicsr adds its derived keys

    def load_yaml_options(paths: list[str]) -> dict:
        """basicsr hook: our YAML loading (with --set overrides); keeps a copy for save_config."""
        opt = load_options(paths, overrides)
        resolved.update(copy.deepcopy(opt))
        return opt

    basicsr_init_loggers = basicsr_train.init_loggers

    def init_loggers(opt: dict):
        """basicsr's init_loggers, then save the config next to the log: results/<name>/config_<time>.yml.

        Runs once per launch (also on resume), so every launch of an experiment leaves its own copy.
        """
        loggers = basicsr_init_loggers(opt)
        save_config(resolved, osp.join(opt["path"]["log"], f"config_{get_time_str()}.yml"), command)
        return loggers

    basicsr_options.load_yaml_options = load_yaml_options
    basicsr_train.init_loggers = init_loggers
    basicsr_train.main()
