"""Dataset-independent media staging and canonical EPM pair preparation."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
import numpy as np


def stage(video, identity, output):
    sources = [(Path(video), 'video.mp4'), (Path(identity), 'identity.npy')]
    for source, _ in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    for source, name in sources:
        shutil.copy2(source, destination / name)


def concatenate(videos, output):
    paths = [Path(name).resolve() for name in videos]
    if Path(output).exists():
        raise FileExistsError(output)
    if any(not p.is_file() or any(c in str(p) for c in ("'", '\n', '\r')) for p in paths):
        raise ValueError('Video inputs must exist and have concat-safe paths')
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        manifest = Path(directory) / 'concat.txt'
        manifest.write_text(''.join("file '" + p.as_posix() + "'\n" for p in paths), encoding='utf-8')
        subprocess.run(['ffmpeg', '-n', '-f', 'concat', '-safe', '0', '-i', str(manifest),
                        '-c', 'copy', str(output)], check=True)


def convert_images(source, output):
    import pillow_avif  # Register AVIF support with Pillow.
    from PIL import Image
    files = sorted(Path(source).glob('*.avif'))
    if not files:
        raise ValueError('No AVIF frames found')
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    for path in files:
        with Image.open(path) as image:
            image.convert('RGB').save(destination / (path.stem + '.png'))


def prepare_pairs(features, reference, output, legacy_offset=None, frame_ids=None):
    from .datasets import tracker_targets, validate_pairs
    destination = Path(output)
    if destination.suffix != '.npz' or destination.exists():
        raise ValueError('Output must be a new .npz file')
    if Path(features).suffix == '.npy':
        if legacy_offset is None or frame_ids is None:
            raise ValueError('Legacy NPY requires explicit --legacy-offset and --frame-ids NPY')
        x = np.load(features)[legacy_offset:]
        if x.ndim == 2 and x.shape[1] == 52:
            x = x[:, 1:]
        ids = np.load(frame_ids).astype(str)
    else:
        with np.load(features) as data:
            x, ids = data['blendshapes'], data['frame_ids'].astype(str)
    with np.load(reference) as data:
        if 'frame_ids' not in data or not np.array_equal(ids, data['frame_ids'].astype(str)):
            raise ValueError('Reference frame IDs must match features; re-merge tracker .frame files if missing')
        y = tracker_targets(data)
    x, y = validate_pairs(x, y, ids)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, blendshapes=x, targets=y, frame_ids=ids)


def extract_cameras(root, cameras, output):
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if any(not str(camera).isdigit() for camera in cameras):
        raise ValueError('Camera IDs must be numeric')
    archives = [(subject.name, camera, subject / 'decoder/image' / f'cam{camera}.zip')
                for subject in sorted(Path(root).iterdir()) if subject.is_dir()
                for camera in cameras if (subject / 'decoder/image' / f'cam{camera}.zip').is_file()]
    if not archives:
        raise ValueError('No selected camera archives found')
    for subject, camera, path in archives:
        target = destination / subject / f'cam{camera}'
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if not (target / member.filename).resolve().is_relative_to(target):
                    raise ValueError(f'Archive member escapes output: {member.filename}')
            target.mkdir(parents=True, exist_ok=False)
            archive.extractall(target)


def main(argv=None, command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    stage_parser = sub.add_parser('stage')
    stage_parser.add_argument('--video', required=True)
    stage_parser.add_argument('--identity', required=True)
    stage_parser.add_argument('--output', required=True)
    concat = sub.add_parser('concat')
    concat.add_argument('--videos', nargs='+', required=True)
    concat.add_argument('--output', required=True)
    images = sub.add_parser('images')
    images.add_argument('--input', required=True)
    images.add_argument('--output', required=True)
    pairs = sub.add_parser('pairs')
    pairs.add_argument('--features', required=True)
    pairs.add_argument('--reference', required=True)
    pairs.add_argument('--output', required=True)
    pairs.add_argument('--legacy-offset', type=int, choices=(0, 1))
    pairs.add_argument('--frame-ids', help='NPY IDs after applying the legacy offset')
    cameras = sub.add_parser('cameras')
    cameras.add_argument('--root', required=True)
    cameras.add_argument('--cameras', nargs='+', required=True)
    cameras.add_argument('--output', required=True)
    if command is not None:
        import sys
        argv = [command] + (sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.command == 'stage':
        stage(args.video, args.identity, args.output)
    elif args.command == 'concat':
        concatenate(args.videos, args.output)
    elif args.command == 'images':
        convert_images(args.input, args.output)
    elif args.command == 'pairs':
        prepare_pairs(args.features, args.reference, args.output, args.legacy_offset, args.frame_ids)
    else:
        extract_cameras(args.root, args.cameras, args.output)


if __name__ == '__main__':
    main()
