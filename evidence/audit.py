"""Usage: python audit.py MODD2_annotations_v2.zip OUTPUT_DIRECTORY"""
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import loadmat

archive, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
groups = {
    'kope67-00': 'train', 'kope71-01': 'train', 'kope75-00': 'train',
    'kope81-00': 'test', 'kope82-00': 'val'
}
rows = []
seen = {}
duplicates = []
with zipfile.ZipFile(archive) as z:
    for member in sorted(z.namelist()):
        if not member.endswith('L.mat'):
            continue
        p = Path(member)
        seq = p.parts[-3]
        source = '-'.join(seq.split('-')[:2])
        key = (source, p.stem)
        ann = loadmat(io.BytesIO(z.read(member)), simplify_cells=True)['annotations']
        empty = np.asarray(ann['obstacles']).size == 0
        if key in seen:
            duplicates.append([seen[key], member])
            continue
        seen[key] = member
        rows.append((source, seq, p.stem, member, int(empty), groups[source]))
assert set(groups) == {r[0] for r in rows}
with (out / 'left_frame_manifest.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['source','sequence','frame','annotation_member','empty','split_b'])
    writer.writerows(rows)
summary = dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
               sequences=len({r[1] for r in rows}), distinct_frame_ids=len(rows),
               duplicate_source_frame_ids=duplicates, empty_after_dedup=sum(r[4] for r in rows),
               split_b_counts=dict(Counter(r[5] for r in rows)), split_b_groups=groups)
(out/'audit.json').write_text(json.dumps(summary, indent=2))
print(summary)
