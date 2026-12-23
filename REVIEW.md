# [Five reviewed failures](evidence/failures/README.md)

## Scaling answers using the local ONNX timing

1. **Twenty cameras.** On an i5-1335U, one ONNX worker took 50.30 ms per 640 x 480 frame over 50 timed runs of the resized sample after five warmups at confidence 0.25. At 20 x 10 = 200 frames/s, assume linear scaling and one busy core per worker. That gives 200 x 0.0503 = 10.06 core equivalents or 15 cores at 70% utilization, plus decode, network and encoding. At the more expensive evaluation setting (111.24 ms on larger frames at confidence 0.001), the same calculation gives 32 cores. Verify under concurrent load because memory contention and core speeds vary. Sampling at 5 fps halves inference demand but can miss brief appearances. A smaller model input could erase distant buoys. Measure small-object recall for both changes.
2. **Sharper cameras.** Test four overlapping 1024 × 576 crops to cover 1920 × 1080, each using the same 480 input. An object spans about 1.875 times as many model pixels horizontally as with the whole frame resized. Serial inference costs about 4 x 50.30 = 201.2 ms plus cropping and cross-tile NMS. Measure full-resolution decode separately. Include edge-straddling buoys in evaluation.
3. **New waters.** Partition by trip and day before sampling. Spend 200 labels on representative untouched test frames, 100 on validation and 700 on training. Among the 700, select 350 for diverse conditions, 200 for model disagreement and 150 by random sampling, with spacing to reduce near duplicates. Compare old and new models on frozen old-water and new-harbour tests. Report AP50, small-object recall and false positives per frame, with paired uncertainty by sequence. Split B holds out just one source, so uncertainty across new trips remains high.
4. **Quiet degradation.** Track per-camera sharpness, contrast, brightness, scene type, confidence and detection count per hour on a fixed software version. Stratify by daylight and weather. Calibrate limits on clean harbour footage. As an initial rule, alert after three consecutive comparable daylight windows in which sharpness and detection count both fall below their clean baseline's fifth percentile. Separately alarm on freezes or dropped frames. Retain example frames around alerts for inspection and compare before and after cleaning.
5. **Air-gapped delivery.** Build and test CPU images on the connected staging host. Deliver image archives, pinned wheels for reinstall, ONNX weights, Compose file, sample inputs, expected outputs and version manifest on approved removable media. Sign the manifest and verify its signature on site with a previously trusted public key; check hashes before importing. Load images locally and start with pulling disabled. Stage updates alongside the known-good release, compare predictions and latency on fixed local samples, then switch versions. Retain and test the previous complete release for rollback.

## Walkthrough in the candidate's own voice

- 0:00–1:00 Show the final commit, fresh clone, one-command start and ready health response.
- 1:00–2:10 Upload 00007008L.jpg (one match above 0.80), then 00021904L.jpg (marker found, ship missed), move the slider, show coordinates and annotated output.
- 2:10–3:20 Trace the browser request through the gateway, API, preprocessing, ONNX and NMS.
- 3:20–5:10 Show the green and orange overlays in evidence/failures, split manifests, baseline and A/B results. Explain the chosen settings and AI use.
- 5:10–6:30 Show a held-out failure, explain why it matters and describe the next experiment.

Record actual results, a shareable walkthrough link, repository URL and final commit before using the private submission form. The email deadline is 11:59 PM IST on Saturday, 26 December 2026.
