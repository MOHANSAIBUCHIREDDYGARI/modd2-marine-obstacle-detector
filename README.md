# CV-1 marine obstacle detector

**Split B scored 25.62% mAP50 on held-out MODD2 source kope81-00.** The COCO boat baseline did better by 2.55 percentage points. This is an experimental detector. The brief specifies MODD v1. The original download failed with HTTP 503 during development. These experiments use MODD2 and acceptance of that substitution is unconfirmed.

## Run

From this directory run **docker compose up** and open http://localhost:8080. The CPU model is included. Wait for readiness, then try the self-generated format checks.

    curl.exe http://localhost:8080/health
    curl.exe -F file=@samples/format-check.png "http://localhost:8080/detect?confidence=0.25"
    curl.exe -F file=@samples/format-check.mp4 http://localhost:8080/detect/video

On Linux use curl. The page sends images and clips up to 20 seconds through nginx to FastAPI. Image boxes use original pixel coordinates. Add annotated=true for a base64 JPEG alongside boxes. Video JSON includes frame-indexed boxes and a silent base64 MP4. The slider sets the confidence cutoff.

## CPU results on Intel Core i5-1335U

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| Your model | B (whole sequences) | 0.2562 | 149.01 |
| COCO baseline, no training | B | 0.2817 | 93.58 |
| Your model | A (random frames) | 0.6934 | 95.92 |
| Your model, ONNX | B (whole sequences) | 0.2562 | 111.24 |

[Local results](evidence/local.json) use one inference thread, five warmups, 480-square letterboxing, scores from 0.001, NMS at 0.45 and up to 100 boxes. Timing includes preprocessing and postprocessing, excluding file decode and HTTP. Runs were sequential under variable laptop load. ONNX took 25% less time than PyTorch B in these runs with equal AP50. The original Xeon Colab run used Ultralytics prediction and COCO evaluation (B 0.2622, A 0.6820, baseline 0.2811). Local runs use the shared Pillow decoder pipeline and evaluate.py with one-to-one matching at IoU 0.50 and 101 recall levels. The two pipelines differ in preprocessing and scoring implementation.

Both tests have 720 frames. A shares all five source recordings across partitions, so nearby frames can show nearly identical backgrounds and obstacles. B trains on kope67-00, kope71-01 and kope75-00, validates on kope82-00 and tests on kope81-00. A has 1,589 labeled obstacles versus 824 in B. The 43.72-point gap mixes scene familiarity and different test composition. Use B for a customer estimate, with the caveat that one held-out recording cannot establish reliability across harbours. COCO class 8 lacks a dedicated buoy category.

The annotation audit found two repeated boundary frame IDs. The manifests use 2,938 sampled frames per split (1,894 train, 324 validation, 720 test). See the 20 review notes, training arguments and epoch logs in evidence. YOLO11n used 480-pixel inputs, batch 8, seed 41 and patience 6 over at most 25 epochs. A ran 25 epochs and B ran 16. Smaller inputs reduce compute but can erase small targets.

## Failure analysis and verification

At the default 0.25 cutoff, 190 of 351 predictions matched 824 labels on B (54.1% precision, 23.1% recall). In frame 00021904L the model finds the marker but misses the cruise ship. [Five annotated failures](evidence/failures/README.md) show the evidence and proposed tests. For each original frame, the live API returned exactly the same default boxes as the evaluator. A synthetic video frame also triggered a false alarm.

Run python -m unittest discover -s tests -v. See [reproduction instructions](EXPERIMENT.md) and [scaling answers and walkthrough outline](REVIEW.md).

AI disclosure - Codex assisted with code, tests, documentation, experiment recovery, local evaluation and failure analysis. The notebooks preserve the supplied Colab code with outputs and session metadata removed. Epoch logs and summaries are in evidence. Dependencies include Ultralytics YOLO, ONNX Runtime, FastAPI, nginx, Pillow, NumPy, SciPy, OpenCV and FFmpeg. The annotated excerpts use ViCoS MODD2, Bovcon et al., Stereo obstacle detection for unmanned surface vehicles by IMU-assisted semantic segmentation.
