"""Train both models from the same initialization and export the sequence-held-out model."""
from pathlib import Path
from shutil import copyfile
import argparse
from ultralytics import YOLO

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--weights', default='yolo11n.pt')
    args = parser.parse_args()
    for split in ('A', 'B'):
        model = YOLO(args.weights)
        model.train(data=f'splits/{split}/data.yaml', epochs=25, imgsz=480, batch=8,
                    device=args.device, seed=41, deterministic=True, workers=0,
                    project='runs/train', name=split, patience=6)
        best = YOLO(str(model.trainer.best))
        if split == 'B':
            exported = best.export(format='onnx', imgsz=480, dynamic=False, simplify=False, opset=17, nms=False)
            copyfile(exported, Path('models/obstacle.onnx'))
