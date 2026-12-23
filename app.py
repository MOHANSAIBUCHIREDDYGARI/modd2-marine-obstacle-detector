import base64
import io
import json
import math
import subprocess
import tempfile
import threading
from pathlib import Path
from fractions import Fraction
from fastapi import FastAPI, HTTPException, UploadFile, Query
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from detector import Detector, draw

app = FastAPI()
artifact = Path('models/obstacle.onnx')
engine = Detector(artifact) if artifact.is_file() else None
capacity = threading.BoundedSemaphore(1)
limit = 32*1024*1024


@app.get('/health')
def health():
    return JSONResponse({'model':'obstacle','version':'1','ready':engine is not None},
                        status_code=200 if engine else 503)


def read_upload(file):
    if engine is None:
        raise HTTPException(503,'Split B model is unavailable.')
    data = file.file.read(limit+1)
    if len(data)>limit: raise HTTPException(413,'Upload exceeds 32 MiB.')
    return data


def encode(data):
    return base64.b64encode(data).decode('ascii')


@app.post('/detect')
def detect(file: UploadFile, confidence: float = Query(.25,gt=0,le=1), annotated: bool=False):
    data = read_upload(file)
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width*source.height > 12_000_000: raise HTTPException(413,'Image exceeds 12 megapixels.')
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
        raise HTTPException(400,'Upload a valid image.')
    boxes = engine.detect(image,confidence)
    if not annotated: return boxes
    out = io.BytesIO()
    draw(image,boxes).save(out,'JPEG',quality=90)
    return {'boxes':boxes,'image_jpeg_base64':encode(out.getvalue())}


def run(args):
    return subprocess.run(args, capture_output=True, check=True, timeout=120).stdout


@app.post('/detect/video')
def video(file: UploadFile, confidence: float=Query(.25,gt=0,le=1)):
    data = read_upload(file)
    if not capacity.acquire(blocking=False): raise HTTPException(429,'A clip is processing. Try again shortly.')
    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, dest = root/'input',root/'result.mp4'
            source.write_bytes(data)
            probe = json.loads(run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','v:0',
                                    '-show_streams','-show_format','-of','json',str(source)]))
            stream = probe['streams'][0]
            duration = float(stream.get('duration',probe['format'].get('duration','nan')))
            if not math.isfinite(duration) or not 0 < duration <= 20:
                raise HTTPException(400,'Upload a clip of at most 20 seconds with a readable duration.')
            fps = Fraction(stream['avg_frame_rate'])
            if not 0 < fps <= 60 or stream['width']*stream['height']>2_100_000:
                raise HTTPException(400,'Maximum supported size is 2.1 megapixels at 60 fps.')
            # Decode sequentially in presentation order and encode at the mean input rate.
            import cv2
            capture = cv2.VideoCapture(str(source))
            frames = []
            proc = None
            try:
                while True:
                    ok, bgr = capture.read()
                    if not ok: break
                    if len(frames)>=min(1200,math.ceil(20*fps)):
                        raise HTTPException(400,'Decoded clip exceeds the frame limit.')
                    frame = Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                    if proc is None:
                        proc = subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                            '-s',f'{frame.width}x{frame.height}','-r',str(fps),'-i','pipe:0','-an',
                            '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-threads','1',
                            '-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
                    boxes = engine.detect(frame,confidence)
                    proc.stdin.write(draw(frame,boxes).tobytes())
                    frames.append({'frame':len(frames),'boxes':boxes})
                if not proc: raise HTTPException(400,'No readable video frames.')
                proc.stdin.close()
                if proc.wait(timeout=60): raise HTTPException(400,'Video encoding failed.')
            finally:
                capture.release()
                if proc and proc.poll() is None:
                    proc.kill()
                    proc.wait()
            return {'frames':frames,'video_mp4_base64':encode(dest.read_bytes())}
    except (ValueError,IndexError,KeyError,ZeroDivisionError,subprocess.SubprocessError,BrokenPipeError):
        raise HTTPException(400,'Unsupported or damaged video.')
    finally:
        capacity.release()
