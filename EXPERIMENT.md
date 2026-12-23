# Reproduce the MODD2 experiment

The service needs only Docker and the tracked ONNX model. Training and evaluation use separate environments.

1. Zip evidence/audit.py as audit.py at the root of an archive. Open train.ipynb in Colab, upload that ZIP when prompted and execute in order. The notebook fetches ViCoS labels and footage, audits frame IDs and provides an interactive 20-frame annotation review. Complete the review before freezing the manifests. Compare them with evidence/split_A_stride4_seed41.csv and evidence/split_B_stride4_seed41.csv. Both use the left view, one obstacle class and stride four. Use a GPU for training. Preserve the generated training backup.
2. Run evaluate_export.ipynb in Colab with the backup in Drive or uploaded when prompted. It restores the best checkpoints, evaluates both splits and exports B at opset 17. The archived Colab summaries and epoch logs are under evidence. The historical v1 utilities prepare.py, splits.py and train.py are separate from these runs.
3. For the local comparison, extract the video_data directory from the MODD2 footage archive. Place MODD2_trained_test_results.zip from the evaluation notebook in the working directory under data. Copy the two best.pt files from training/split_A_seed41/weights and training/split_B_seed41/weights in the backup to data/A.pt and data/B.pt. Use Python 3.10, CPU PyTorch 2.14.0, torchvision 0.29.0, Ultralytics 8.4.254, Pillow, NumPy and ONNX Runtime. The COCO model downloads on first use. Run from the repository root.

    python prepare_test.py data/MODD2_trained_test_results.zip data/video_data
    python prepare_test.py data/MODD2_trained_test_results.zip data/video_data --split A
    python evaluate.py models/obstacle.onnx data/B/test.txt --output data/onnx.json
    python evaluate.py data/B.pt data/B/test.txt --output data/b.json
    python evaluate.py data/A.pt data/A/test.txt --output data/a.json
    python evaluate.py data/yolo11n.pt data/B/test.txt --coco --output data/coco.json

For the walkthrough, use the left images 00007008L.jpg and 00021904L.jpg from the Split B test set. At 0.25, compare POST /detect with the corresponding frame in data/onnx.json after filtering predictions by score. The application runs inference on the original input. Annotated illustrations already contain overlays and should never serve as test inputs.
