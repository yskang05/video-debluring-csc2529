"""Option loading for the launchers: merge YAML files, then command-line `--set key=value` overrides."""
import os
import os.path as osp
import time

from omegaconf import OmegaConf


def split_overrides(argv: list[str]) -> tuple[list[str], list[str]]:
    """Remove `--set a.b=1 c=2 ...` from argv. Returns (remaining argv, dotlist overrides)."""
    rest, dotlist, in_set = [], [], False
    for arg in argv:
        if arg == "--set":
            in_set = True
        elif in_set and not arg.startswith("--"):
            dotlist.append(arg)
        else:
            in_set = False
            rest.append(arg)
    return rest, dotlist


def load_options(opt_paths: list[str], overrides: list[str]) -> dict:
    """Merge YAMLs in order, apply overrides, then resolve interpolations (so the run name follows overrides)."""
    cfg = OmegaConf.merge(*[OmegaConf.load(p) for p in opt_paths], OmegaConf.from_dotlist(overrides))
    opt = OmegaConf.to_container(cfg, resolve=True)
    opt["opt_path"] = list(opt_paths)
    return opt


def save_config(opt: dict, path: str, command: str) -> None:
    """Write the fully resolved config (YAML files + `--set` overrides) of one launch to `path`.

    The header records when and how it was launched; the body is self-contained, so
    `--opt <path>` re-runs exactly this configuration.
    """
    os.makedirs(osp.dirname(path), exist_ok=True)
    body = OmegaConf.to_yaml(OmegaConf.create({k: v for k, v in opt.items() if k != "opt_path"}), sort_keys=False)
    with open(path, "w") as f:
        f.write(f"# saved:   {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"# command: {command}\n"
                f"# from:    {', '.join(opt.get('opt_path', []))}\n{body}")
