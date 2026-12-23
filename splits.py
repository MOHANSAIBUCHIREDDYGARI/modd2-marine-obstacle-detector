"""Write reproducible YOLO manifests from converted, sequence-organized frames."""
from pathlib import Path
import argparse
import json
import random


def partitions(items, rng):
    items = sorted(items)
    rng.shuffle(items)
    n = max(1, round(len(items) / 6))
    return dict(test=items[:n], val=items[n:2*n], train=items[2*n:])


def make(root, dest, seed):
    root = root.resolve()
    sequences = {}
    for folder in sorted((root / 'images').iterdir()):
        if folder.is_dir():
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg', '.png', '.jpeg'})
            if files:
                sequences[folder.name] = files
    if len(sequences) != 12:
        raise ValueError('Expected 12 annotated sequences under images/.')
    for name, files in sequences.items():
        for p in files:
            label = root / 'labels' / name / (p.stem + '.txt')
            if not label.is_file():
                raise ValueError(f'Missing label {label}. Empty frames need empty label files.')
    a = partitions([p for files in sequences.values() for p in files], random.Random(seed))
    groups = partitions(sequences, random.Random(seed))
    b = {k: [p for name in names for p in sequences[name]] for k, names in groups.items()}
    for split, parts in [('A', a), ('B', b)]:
        folder = dest / split
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for role, files in parts.items():
            manifest[role] = [str(p.relative_to(root)) for p in files]
            (folder / f'{role}.txt').write_text(''.join(f'{p}\n' for p in files))
            if not any((root / 'labels' / p.parent.name / (p.stem+'.txt')).stat().st_size for p in files):
                raise ValueError(f'{split}/{role} contains no positive labels. Review partition before training.')
        (folder / 'frames.json').write_text(json.dumps(manifest, indent=2))
        (folder / 'sequences.json').write_text(json.dumps({r: sorted({p.parent.name for p in v}) for r,v in parts.items()}, indent=2))
        (folder / 'data.yaml').write_text('path: '+json.dumps(str(folder.resolve()))+'\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames: [obstacle]\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--dest', type=Path, default=Path('splits'))
    parser.add_argument('--seed', type=int, default=41)
    args = parser.parse_args()
    make(args.root, args.dest, args.seed)
