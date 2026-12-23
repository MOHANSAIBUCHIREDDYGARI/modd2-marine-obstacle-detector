from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

SIZE = 480


def overlap(box, others):
    upper = np.maximum(box[:2], others[:, :2])
    lower = np.minimum(box[2:], others[:, 2:])
    inter = np.prod(np.maximum(lower - upper, 0), axis=1)
    area = np.prod(box[2:] - box[:2])
    areas = np.prod(others[:, 2:] - others[:, :2], axis=1)
    return inter / np.maximum(area + areas - inter, 1e-9)


class Detector:
    def __init__(self, path, class_id=0):
        self.class_id = class_id
        if Path(path).suffix == '.onnx':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
            self.forward = lambda x: session.run(None, {session.get_inputs()[0].name: x})[0]
        else:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(1)
            model = YOLO(str(path)).model.cpu().eval()
            @torch.inference_mode()
            def forward(x):
                return model(torch.from_numpy(x))[0].numpy()
            self.forward = forward

    def detect(self, image, threshold):
        w, h = image.size
        ratio = SIZE / max(w, h)
        nw, nh = max(1, round(w*ratio)), max(1, round(h*ratio))
        dx, dy = (SIZE-nw)//2, (SIZE-nh)//2
        canvas = Image.new('RGB', (SIZE, SIZE), (114, 114, 114))
        canvas.paste(image.convert('RGB').resize((nw, nh), Image.Resampling.BILINEAR), (dx, dy))
        tensor = np.ascontiguousarray(np.asarray(canvas).transpose(2,0,1)[None], dtype=np.float32) / 255
        rows = self.forward(tensor)[0].T
        scores = rows[:, 4+self.class_id]
        keep = np.flatnonzero((scores >= threshold) & (rows[:,4:].argmax(axis=1) == self.class_id))
        corners = np.column_stack((rows[:,:2]-rows[:,2:4]/2, rows[:,:2]+rows[:,2:4]/2))
        corners[:,[0,2]] = np.clip((corners[:,[0,2]]-dx)*w/nw, 0, w)
        corners[:,[1,3]] = np.clip((corners[:,[1,3]]-dy)*h/nh, 0, h)
        keep = keep[np.all(corners[keep,2:] > corners[keep,:2], axis=1)]
        order = keep[np.argsort(-scores[keep], kind='stable')]
        boxes = []
        while len(order) and len(boxes) < 100:
            idx, rest = order[0], order[1:]
            boxes.append(dict(zip(('x1','y1','x2','y2','score'), map(float, [*corners[idx],scores[idx]]))))
            order = rest[overlap(corners[idx], corners[rest]) <= .45]
        return boxes


def draw(image, boxes):
    copy = image.convert('RGB').copy()
    painter = ImageDraw.Draw(copy)
    for b in boxes:
        painter.rectangle(tuple(b[k] for k in ('x1','y1','x2','y2')), outline='#fba811', width=2)
        painter.text((b['x1'], b['y1']), f"{b['score']:.2f}", fill='white', stroke_width=1, stroke_fill='black')
    return copy
