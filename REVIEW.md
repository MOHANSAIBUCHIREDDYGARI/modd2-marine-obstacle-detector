# Completing the evidence

For five distinct held-out Split B frames, use the exported model at a threshold fixed on validation. Overlay truth and predictions in different colors and label each with sequence, frame ID and confidence. For each image, identify a miss, false positive or localization error, cite a visible cue, distinguish the likely cause from an observation and propose a concrete follow-up test. Obtain permission before redistributing dataset frames, or supply a reproducible local rendering script and clarify the submission requirement with RSKD. Never treat an unlabeled image as evidence of an empty scene without checking the annotations.

## Draft scaling answers — replace variables with actual measurements

1. **Twenty cameras.** At 20 × 10 = 200 frames/s, with one inference thread per worker and measured t ms/frame, the inference budget is 200t/1000 = 0.2t busy cores. At 70% target utilization, provision ceil(0.2t/0.7) inference cores plus measured decode, network and encoding overhead. Validate with concurrent streams. Sampling at 5 fps halves inference demand but can miss brief appearances. Shrinking input saves compute but can erase distant buoys. Measure small-object recall for both changes.
2. **Sharper cameras.** Test four overlapping 1024 × 576 crops to cover 1920 × 1080, each using the same 480 input. An object spans about 1.875 times as many model pixels horizontally as with the whole frame resized. Serial inference costs about 4t plus cropping and cross-tile NMS. Measure full-resolution decode separately. Include edge-straddling buoys in evaluation.
3. **New waters.** Partition by trip and day before sampling. Spend 200 labels on representative untouched test frames, 100 on validation and 700 on training. Among the 700, select 350 for diverse conditions, 200 for model disagreement and 150 by random sampling, with spacing to reduce near duplicates. Compare old and new models on frozen old-water and new-harbour tests. Report AP50, small-object recall and false positives per frame, with paired uncertainty by sequence. With only two old test sequences, report each sequence separately and acknowledge limited precision.
4. **Quiet degradation.** Track per-camera sharpness, contrast, brightness, scene type, confidence and detection count per hour on a fixed software version. Stratify by daylight and weather. Calibrate limits on clean harbour footage. As an initial rule, alert after three consecutive comparable daylight windows in which sharpness and detection count both fall below their clean baseline's fifth percentile. Separately alarm on freezes or dropped frames. Retain example frames around alerts for inspection and compare before and after cleaning.
5. **Air-gapped delivery.** Build and test CPU images on the connected staging host. Deliver image archives, pinned wheels for reinstall, ONNX weights, Compose file, sample inputs, expected outputs and version manifest on approved removable media. Sign the manifest and verify its signature on site with a previously trusted public key; check hashes before importing. Load images locally and start with pulling disabled. Stage updates alongside the known-good release, compare predictions and latency on fixed local samples, then switch versions. Retain and test the previous complete release for rollback.

## Walkthrough in the candidate's own voice

- 0:00–1:00 Show the final commit, fresh clone, one-command start and ready health response.
- 1:00–2:10 Upload a real example and a failure, move the slider, show coordinates and annotated output.
- 2:10–3:20 Trace the browser request through the gateway, API, preprocessing, ONNX and NMS.
- 3:20–5:10 Show one real label overlay, split manifests, baseline and A/B results. Explain the chosen settings and AI use.
- 5:10–6:30 Show a held-out failure, explain why it matters and describe the next experiment.

Record actual results, a shareable walkthrough link, repository URL and final commit before using the private submission form. The email deadline is 11:59 PM IST on Saturday, 26 December 2026.
