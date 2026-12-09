"""Train a FateAvatar from prepared FLAME inputs for baseline or MiA."""
import argparse
from pathlib import Path
import subprocess
import sys
import os


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fate-root", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--dataset-type", choices=("insta", "imavatar", "4dface"), default="insta")
    p.add_argument("--stages", nargs="+", choices=("mono", "pseudo", "full"), default=["mono", "pseudo", "full"])
    a = p.parse_args()
    root,data,workspace,config = [Path(v).resolve() for v in (a.fate_root,a.data,a.workspace,a.config)]
    if not (data/"transforms_train.json").is_file() or not config.is_file():
        raise FileNotFoundError("Prepared dataset and config are required")
    scripts = {"mono":"train_mono_avatar.py", "pseudo":"train_generate_pseudo.py", "full":"train_full_avatar.py"}
    workspace.mkdir(parents=True, exist_ok=True)
    import json
    with (workspace / "ofera_run.json").open("w") as stream:
        json.dump(vars(a), stream, indent=2)
    # Upstream selects its loader from the path name. Adapt outside the submodule.
    alias = workspace / "inputs" / a.dataset_type / "subject"
    alias.parent.mkdir(parents=True, exist_ok=True)
    if alias.is_symlink():
        if alias.resolve() != data:
            raise ValueError("Existing dataset alias points to a different input")
    elif alias.exists():
        raise FileExistsError(alias)
    else:
        alias.symlink_to(os.path.relpath(data, alias.parent), target_is_directory=True)
    data = alias
    for stage in a.stages:
        command = [a.python, str(root/scripts[stage]), "--config", str(config), "--workspace", str(workspace), "--name", a.name]
        command += ["--model_name", "FateAvatar"]
        if stage != "pseudo":
            command += ["--root_path", str(data)]
        with (workspace/(stage+".log")).open("a") as stream:
            subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
