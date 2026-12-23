# CV-1 · Marine obstacle detector

**Development checkpoint, 23 December 2026.** The official MODD v1 archive returned HTTP 503. No real footage or model scores are included. The Split B model, results, failure review and candidate walkthrough remain outstanding. The sample image and four-frame clip are self-generated FFmpeg test patterns for format checks.

## Run the product

After training, place the exported Split B weights at `models/obstacle.onnx`. From the repository root run `docker compose up --build` and open http://localhost:8080. A fresh clone of this checkpoint serves the page and returns HTTP 503 from health until the checkpoint has been added. Before final submission, commit the trained ONNX or configure a pinned release download, then run `docker compose up` from a new clone on a CPU laptop. Docker was unavailable in the development environment.

    curl http://localhost:8080/health
    curl -F file=@samples/format-check.png 'http://localhost:8080/detect?confidence=0.25'
    curl -F file=@samples/format-check.mp4 http://localhost:8080/detect/video

The page calls the gateway, which forwards uploads to FastAPI. Image JSON uses original-image pixel coordinates. Request `annotated=true` for boxes plus a base64 JPEG. Video JSON contains frame-indexed boxes and a base64 H.264 MP4. Output video uses mean source frame rate and omits audio. Both evaluation and API use the letterbox, score filter and NMS in detector.py.

## Reproduce the experiment

1. Use the [ViCoS MODD v1 page](https://www.vicos.si/resources/modd/) and extract the twelve annotated sequences outside Git. Install requirements.txt plus scipy, ultralytics (YOLO11), onnx and a compatible PyTorch build in a dedicated Python environment. Record resolved versions and the CPU model in the final report. The service image uses ONNX Runtime.
2. Run `python prepare.py RAW --inspect`. Inspect the actual frame ordering, box representation and coordinate origin against the data author's annotation visualization. The converter currently accepts one struct per frame and numeric N-by-4 box matrices (also MATLAB cells of such matrices). Run `python prepare.py RAW --records VERIFIED_FIELD --coordinates VERIFIED_CONVENTION` once verified. If the real MAT layout differs, adapt the reader against actual samples. Review all 20 JPEGs in data/converted/label-review, including negatives. Record any mismatch before training.
3. Run `python splits.py data/converted`. The same every-fourth-frame pool feeds both splits. A shuffles frames. B assigns eight whole sequences to training, two to validation and two to test. Inspect object counts across partitions. Freeze the relative manifests before training. Regenerate absolute text paths on each machine. Keep relative manifests in Git.
4. Run `python train.py --device cpu` or use `--device 0` on a GPU. Both runs start from yolo11n.pt, seed 41, 480-pixel input, batch eight, up to 25 epochs. Validation selects the checkpoint. The smaller input reduces CPU cost but can lose small buoys. Commit resolved settings and training logs.
5. Use the commands below and archive the JSON summaries. Warm-up precedes timing. AP50 uses one-to-one matching and 101 recall levels. Mean single-thread wall time includes resize, model, score filtering and NMS, excluding file decode, drawing and HTTP. Use identical hardware for all four runs. The COCO baseline keeps predicted boat class 8, so its label vocabulary excludes buoys.

       python evaluate.py yolo11n.pt splits/B/test.txt --coco --output baseline.json
       python evaluate.py runs/train/A/weights/best.pt splits/A/test.txt --output a.json
       python evaluate.py runs/train/B/weights/best.pt splits/B/test.txt --output b.json
       python evaluate.py models/obstacle.onnx splits/B/test.txt --output onnx.json

Report the Split B result first to a customer. Compare A's adjacent-frame overlap with the held-out sequences in B. Quantify the observed gap and consider differences in obstacle size, count and conditions before attributing all of it to leakage.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| Your model | B (whole sequences) | Pending | Pending |
| COCO baseline, no training | B | Pending | Pending |
| Your model | A (random frames) | Pending | Pending |
| Your model, ONNX | B (whole sequences) | Pending | Pending |

## Verification and authorship

Run `python -m unittest discover -s tests -v` with FastAPI, httpx, Pillow and NumPy installed. Three tests passed covering partition integrity, AP50, duplicate suppression, original-coordinate mapping, health and malformed image handling. Separately, image and video requests passed using a temporary constant-output ONNX fixture. The fixture was discarded. These checks establish plumbing only.

AI disclosure for this checkpoint: OpenAI Codex researched the dataset link, wrote the project code, tests and notes, and executed the documented synthetic checks. Candidate review, decisions and experiments must be recorded separately. Third-party components include Ultralytics YOLO, ONNX Runtime, NumPy, SciPy, Pillow, FFmpeg, OpenCV, FastAPI and nginx. Cite Kristan et al., “Fast Image-Based Obstacle Detection From Unmanned Surface Vehicles,” IEEE Transactions on Cybernetics, DOI 10.1109/TCYB.2015.2412251.

See REVIEW.md for evidence still needed before publication.
