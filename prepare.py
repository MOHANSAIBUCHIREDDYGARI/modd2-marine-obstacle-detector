"""Inspect MAT structure, then convert an explicitly selected per-frame record array."""
import argparse
import random
import re
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat
from detector import draw


def fields(record):
    return getattr(record, '_fieldnames', []) or []


def unwrap(value):
    while isinstance(value,np.ndarray) and value.size==1 and value.dtype==object:
        value = value.item()
    return value


def describe(value, indent=0):
    if indent>3: return
    arr=np.asarray(value)
    first=unwrap(arr.flatten(order='F')[0]) if arr.size else None
    print('  '*indent, arr.shape, arr.dtype, fields(first))
    for field in fields(first):
        print('  '*indent,field,end=' ')
        describe(getattr(first,field),indent+1)


def rectangles(raw):
    raw=unwrap(raw)
    a=np.asarray(raw)
    if not a.size: return []
    if a.dtype==object:
        return [box for item in a.flatten(order='F') for box in rectangles(item)]
    a=np.atleast_2d(a)
    if a.ndim!=2 or a.shape[1]!=4 or not np.issubdtype(a.dtype,np.number):
        raise ValueError(f'Expected an N by 4 box matrix, got {a.shape} {a.dtype}. Inspect the MAT file.')
    return a.tolist()


def convert(args):
    rng=random.Random(41)
    preview=[]
    for mat in sorted(args.source.rglob('gt.mat')):
        folder=mat.parent
        if not (folder/'images').is_dir(): continue
        data=loadmat(mat,struct_as_record=False,squeeze_me=False)
        if args.inspect:
            print(mat)
            for key,value in data.items():
                if not key.startswith('__'):
                    print(key,end=' '); describe(value)
            return
        records=data
        for key in args.records.split('.'):
            records=records[key] if isinstance(records,dict) else getattr(unwrap(records),key)
        records=np.asarray(records).flatten(order='F')
        def natural(path):
            return [int(t) if t.isdecimal() else t.lower() for t in re.split(r'(\d+)',path.name)]
        files=sorted((p for p in (folder/'images').iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'}),key=natural)
        if len(records)!=len(files):
            raise ValueError(f'{folder}: {len(files)} images and {len(records)} frame records. Inspect indexing.')
        for idx in range(0,len(files),args.stride):
            src=files[idx]
            frame=unwrap(records[idx])
            with Image.open(src) as image: w,h=image.size
            yolo=[]; boxes=[]
            for field in ('largeobjects','smallobjects'):
                for x1,y1,x2,y2 in rectangles(getattr(frame,field)):
                    if args.coordinates=='matlab-inclusive': x1-=1; y1-=1
                    if not (0<=x1<x2<=w and 0<=y1<y2<=h):
                        raise ValueError(f'{src}: invalid bounds {(x1,y1,x2,y2)}')
                    yolo.append(f'0 {(x1+x2)/(2*w):.9f} {(y1+y2)/(2*h):.9f} {(x2-x1)/w:.9f} {(y2-y1)/h:.9f}\n')
                    boxes.append(dict(x1=x1,y1=y1,x2=x2,y2=y2,score=1))
            dest=args.out/'images'/folder.name/src.name
            label=args.out/'labels'/folder.name/(src.stem+'.txt')
            for p in (dest,label): p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dest)
            label.write_text(''.join(yolo))
            preview.append((dest,boxes))
    if not preview: raise ValueError('No sequence folders containing gt.mat and images/ found.')
    sample=args.out/'label-review'; sample.mkdir(exist_ok=True)
    for path,boxes in rng.sample(preview,min(20,len(preview))):
        with Image.open(path) as im: draw(im,boxes).save(sample/(path.parent.name+'_'+path.stem+'.jpg'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--records',help='MAT variable or dotted path containing one struct per frame')
    p.add_argument('--coordinates',choices=['matlab-inclusive','zero-half-open'])
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('data/converted'))
    args=p.parse_args()
    if args.stride<1 or (not args.inspect and (not args.records or not args.coordinates)):
        p.error('Use --inspect first, then provide the verified record path and coordinate convention.')
    convert(args)
