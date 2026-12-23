"""Prepare local evaluation paths from the original MODD2 test-results archive."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('frames', type=Path, help='Directory containing sequence/frame.jpg')
    parser.add_argument('--split', choices=['A', 'B'], default='B')
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        gt = json.loads(archive.read(args.split + '_ground_truth.json'))
    with open(f'evidence/split_{args.split}_stride4_seed41.csv') as stream:
        expected = {r['sequence'] + '/' + r['frame'] + '.jpg'
                    for r in csv.DictReader(stream) if r['role'] == 'test'}
    names = [im['file_name'] for im in gt['images']]
    if set(names) != expected or len(names) != len(expected):
        raise ValueError('Test images differ from the frozen split')
    boxes = defaultdict(list)
    for ann in gt['annotations']:
        boxes[ann['image_id']].append(ann['bbox'])
    root = Path('data') / args.split
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    from PIL import Image
    for im in gt['images']:
        name = im['file_name']
        source = (args.frames / name).resolve()
        if not source.exists():
            source = source.parent / 'frames' / source.name
        if not source.is_file():
            raise SystemExit(f'Missing test frame: {source}')
        w, h = im['width'], im['height']
        with Image.open(source) as image:
            if image.size != (w, h):
                raise ValueError(f'Unexpected dimensions for {source}')
        target = root / 'images' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        label = (root / 'labels' / name).with_suffix('.txt')
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(''.join(
            f'0 {(x+bw/2)/w} {(y+bh/2)/h} {bw/w} {bh/h}\n'
            for x, y, bw, bh in boxes[im['id']]))
        paths.append(str(target.resolve()))
    (root / 'test.txt').write_text('\n'.join(paths) + '\n')


if __name__ == '__main__':
    main()
