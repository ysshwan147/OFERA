"""Use a separately installed metrical-tracker to extract evaluation geometry."""
import argparse
import importlib.util
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracker-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--cfg", required=True)
    a = p.parse_args()
    output = Path(a.output).resolve()
    checkpoint = Path(a.checkpoint).resolve()
    config = Path(a.cfg).resolve()
    tracker_root = Path(a.tracker_root).resolve()
    if output.exists():
        raise FileExistsError(a.output)
    if not tracker_root.is_dir():
        raise NotADirectoryError(tracker_root)
    extractor = Path(__file__).resolve().with_name("geometry_legacy.py")
    original_directory = Path.cwd()
    original_argv = sys.argv
    sys.path.insert(0, str(tracker_root))
    try:
        os.chdir(tracker_root)
        from configs.config import parse_args
        sys.argv = [original_argv[0], "--cfg", str(config)]
        cfg = parse_args()
        spec = importlib.util.spec_from_file_location("ofera_tracker_geometry", extractor)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.extract_and_save(cfg, str(checkpoint), str(output))
    finally:
        sys.argv = original_argv
        sys.path.remove(str(tracker_root))
        os.chdir(original_directory)


if __name__ == "__main__":
    main()
