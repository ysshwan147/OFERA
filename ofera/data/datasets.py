"""Shared EPM pair validation and adapters for dataset-specific source layouts."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

DATASETS = ('insta', 'NeRSemble-dataset', 'ava-256-dataset')


def validate_pairs(inputs, targets, ids=None):
    x, y = np.asarray(inputs), np.asarray(targets)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != 51 or y.shape != (len(x), 68) or len(x) < 1:
        raise ValueError(f'Expected aligned N x 51 / N x 68 pairs, N >= 1; got {x.shape}, {y.shape}')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Pairs contain non-finite values; filter both inputs by frame ID')
    if ids is not None:
        ids = np.asarray(ids).astype(str)
        if ids.shape != (len(x),) or len(set(ids)) != len(x):
            raise ValueError('Pairs need one unique frame ID per row')
    return x, y


def tracker_targets(data):
    parts = []
    for name, width in [('exp', 50), ('jaw', 6), ('eyes', 12)]:
        value = np.asarray(data[name])
        if value.ndim != 2 or value.shape[1] < width:
            raise ValueError(f'{name} requires at least {width} columns (jaw/eyes use rotation-6D)')
        parts.append(value[:, :width])
    if len({len(p) for p in parts}) != 1:
        raise ValueError('Tracker parameter lengths differ')
    return np.concatenate(parts, axis=1)


def _subject_path(root, dataset, subject):
    if dataset not in DATASETS:
        raise ValueError(f'Unknown dataset: {dataset}')
    if not isinstance(subject, str) or Path(subject).name != subject or subject in ('', '.', '..'):
        raise ValueError('Subject must be a plain directory name')
    return Path(root) / dataset / subject


def _legacy_paths(base, subject):
    return (base / 'arkit/video_bs_param_scores.npy',
            base / 'met/output' / subject / 'checkpoint.npz')


def source_paths(root, dataset, subject, *, legacy_subdir=None):
    base = _subject_path(root, dataset, subject)
    if dataset == 'ava-256-dataset':
        return (base / 'decoder/arkit/video_bs_param_scores.npy',
                base / 'decoder/metrical-tracker/output' / subject[-6:] / 'checkpoint.npz')
    if legacy_subdir is not None:
        if Path(legacy_subdir).name != legacy_subdir or legacy_subdir in ('', '.', '..'):
            raise ValueError('Legacy capture subdirectory must be a plain directory name')
        return _legacy_paths(base / legacy_subdir, subject)

    direct = _legacy_paths(base, subject)
    if not base.is_dir() or all(path.is_file() for path in direct):
        return direct
    matches = [_legacy_paths(child, subject) for child in sorted(base.iterdir()) if child.is_dir()]
    matches = [paths for paths in matches if all(path.is_file() for path in paths)]
    if len(matches) > 1:
        raise ValueError(f'Multiple legacy recording layouts in {base}; specify --legacy-subdir')
    return matches[0] if matches else direct


def load_subject(root, dataset, subject, legacy_frame_offset=1, *, legacy_subdir=None):
    features, reference = source_paths(root, dataset, subject, legacy_subdir=legacy_subdir)
    canonical = Path(root) / dataset / subject / 'epm_pairs.npz'
    if canonical.is_file() and not (features.is_file() and reference.is_file()):
        with np.load(canonical) as data:
            return validate_pairs(data['blendshapes'], data['targets'], data['frame_ids'])
    x = np.load(features)
    if x.ndim != 2 or x.shape[1] not in (51, 52):
        raise ValueError(f'Invalid feature shape in {features}: {x.shape}')
    x = x[legacy_frame_offset:, 1:] if x.shape[1] == 52 else x[legacy_frame_offset:]
    with np.load(reference) as data:
        y = tracker_targets(data)
    return validate_pairs(x, y)


class PairedFrameDataset(Dataset):
    in_dim, out_dim = 51, 68
    flame_num, jaw_pose_num, eyes_pose_num = 50, 6, 12

    def __init__(self, inputs, targets, normalize, dtype=np.float32, min_frames=2):
        inputs, targets = validate_pairs(inputs, targets)
        self.input_data = np.asarray(inputs, dtype=dtype).copy()
        self.output_data = np.asarray(targets, dtype=dtype).copy()
        if len(inputs) < min_frames:
            raise ValueError(f'Expected at least {min_frames} frames')
        for name, values in (("input", self.input_data), ("expr", self.output_data[:,:50]), ("jaw", self.output_data[:,50:56]), ("eyes", self.output_data[:,56:])):
            mean = values.mean(0) if normalize else np.zeros(values.shape[1], dtype=np.float32)
            std = values.std(0) if normalize else np.ones(values.shape[1], dtype=np.float32)
            std[std < 1e-4] = 1.0
            setattr(self, name+"_mean", mean)
            setattr(self, name+"_std", std)
        if normalize:
            self.input_data = (self.input_data-self.input_mean)/self.input_std
            self.output_data = np.concatenate([(self.output_data[:,a:b]-getattr(self,n+"_mean"))/getattr(self,n+"_std") for n,a,b in (("expr",0,50),("jaw",50,56),("eyes",56,68))],axis=1)

    def __len__(self):
        return len(self.input_data)

    def __getitem__(self, index):
        return torch.from_numpy(self.input_data[index]), torch.from_numpy(self.output_data[index])


class SubjectDataset(PairedFrameDataset):
    """Preserve legacy row alignment, shortest-subject balancing and NumPy RNG order."""
    def __init__(self, subjects, base_path, normalize=True, *, legacy_subdir=None):
        if not subjects or not any(subjects.values()):
            raise ValueError('Dataset split is empty')
        rows = []
        for dataset, ids in subjects.items():
            for subject in ids:
                x, y = load_subject(base_path, dataset, subject, legacy_subdir=legacy_subdir)
                rows.append((x, y))
        limit = min(10000, *(len(x) for x, _ in rows))
        balanced = []
        for x, y in rows:
            if len(x) > limit:
                selected = np.random.choice(len(x), size=limit, replace=False)
                x, y = x[selected], y[selected]
            balanced.append((x, y))
        super().__init__(np.concatenate([x for x, _ in balanced]),
                         np.concatenate([y for _, y in balanced]), normalize, dtype=None, min_frames=1)
        self.expr_data = self.output_data[:, :50]
        self.jaw_data = self.output_data[:, 50:56]
        self.eyes_data = self.output_data[:, 56:68]
        if not normalize:
            self.input_mean = self.expr_mean = self.jaw_mean = self.eyes_mean = 0
            self.input_std = self.expr_std = self.jaw_std = self.eyes_std = 1

    def __getitem__(self, index):
        return (torch.tensor(self.input_data[index], dtype=torch.float32),
                torch.tensor(self.output_data[index], dtype=torch.float32))


def read_subject_splits(path):
    with open(path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    roles = ('train', 'validation', 'test')
    if set(manifest) != set(roles):
        raise ValueError('Split manifest requires train, validation and test')
    seen = set()
    for role in roles:
        if not isinstance(manifest[role], dict) or not any(manifest[role].values()):
            raise ValueError(f'{role} split is empty')
        for dataset, subjects in manifest[role].items():
            if dataset not in DATASETS or not isinstance(subjects, list):
                raise ValueError(f'Invalid dataset/subjects in {role}: {dataset}')
            for subject in subjects:
                _subject_path('.', dataset, subject)
                key = (dataset, subject)
                if key in seen:
                    raise ValueError(f'Duplicate or overlapping subject: {key}')
                seen.add(key)
    return tuple(manifest[role] for role in roles)
