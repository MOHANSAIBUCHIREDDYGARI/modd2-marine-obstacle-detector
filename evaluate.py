"""Single-class, IoU .5, 101-point interpolated AP; CPU timing includes pre/postprocessing."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
from PIL import Image
from detector import Detector, overlap


def average_precision(scored, positives):
    if not positives:
        raise ValueError('No positive objects in test set')
    if not scored:
        return 0.
    scored.sort(key=lambda entry: -entry[0])
    hits = np.cumsum([int(hit) for _,hit in scored])
    recall = hits/positives
    precision = hits/np.arange(1,len(scored)+1)
    return float(np.mean([precision[recall>=r].max(initial=0.) for r in np.linspace(0,1,101)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('manifest', type=Path)
    p.add_argument('--coco',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    model = Detector(args.model, 8 if args.coco else 0)
    paths = [Path(line) for line in args.manifest.read_text().splitlines() if line]
    times, scored, cases = [], [], []
    positives = 0
    for i, path in enumerate(paths):
        with Image.open(path) as source:
            image = source.convert('RGB')
        w,h = image.size
        label = path.parents[2]/'labels'/path.parent.name/(path.stem+'.txt')
        truths = []
        for line in label.read_text().splitlines():
            cls,cx,cy,bw,bh = map(float,line.split())
            if cls != 0: raise ValueError(label)
            truths.append([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
        if i==0:
            for _ in range(5): model.detect(image,.001)
        start = time.perf_counter()
        boxes = model.detect(image,.001)
        times.append((time.perf_counter()-start)*1000)
        positives += len(truths)
        unused = set(range(len(truths)))
        matches = []
        for b in boxes:
            ids = sorted(unused)
            hit = False
            if ids:
                ious = overlap(np.array([b[k] for k in ('x1','y1','x2','y2')]),np.array([truths[j] for j in ids]))
                best = int(ious.argmax())
                if ious[best]>=.5:
                    hit = True
                    unused.remove(ids[best])
            matches.append(hit)
            scored.append((b['score'],hit))
        cases.append(dict(frame=str(path),predictions=boxes,matched=matches,ground_truth=truths))
    summary = dict(model=args.model, frames=len(paths),objects=positives,AP50=average_precision(scored, positives),
                   mean_cpu_ms_per_frame=float(np.mean(times)),threads=1,machine=platform.platform())
    print(json.dumps(summary, indent=2))
    args.output.write_text(json.dumps(dict(summary=summary,frames=cases)))
if __name__=='__main__': main()
