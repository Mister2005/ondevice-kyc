# Model Card: On-Device KYC Monolithic Pipeline

## Model Details
- **Architecture:** Monolithic pipeline: document detector (single-box regressor) → document classifier (EfficientNetB0, 3 classes) → tamper detector (EfficientNetB0 dual-head) → face detector (BlazeFace/MediaPipe with fallbacks) → liveness (MobileNetV3Small) → face match (MobileNetV2 ArcFace embedder, 512-d) → transparent in-graph risk rule (not a learned MLP; see `scripts/build_pipeline.py`).
- **Framework:** TensorFlow Lite, full INT8 quantization calibrated on real document/selfie images (no Flex ops; no SELECT_TF_OPS dependency required).
- **Model Size:** ~50 MB (see build log for current figure — check `models/kyc_monolithic_pipeline.tflite`). This exceeds the PRD's 38MB target; the increase is the pretrained VGGFace2 face-match embedder (89.6MB float32 before weight quantization), which is substantially larger than the previous (non-functional) custom embedder. Worth revisiting with float16 quantization or a smaller pretrained face-recognition model if the budget is a hard constraint.
- **Authors:** Custom build; last updated 2026-07 remediation pass.

## Intended Use
This model is intended to be used on edge devices (Android) for end-to-end KYC verification. It takes a document capture and a selfie capture, and outputs component scores plus an aggregated PASS/REVIEW/FAIL risk decision.

## Training Data
- **Document Images:** MIDV-500 (document detection/classification/tamper training).
- **Liveness:** Real CelebA-Spoof live/spoof images (intra-dataset AUC ~0.987 on held-out test images, verified 2026-07). Not yet evaluated cross-dataset (e.g. Replay-Attack, CASIA-FASD) — treat the 0.987 figure as optimistic for generalization.
- **Face Match:** Uses a **pretrained** VGGFace2 InceptionResnetV1 (`facenet-pytorch`, MIT license), not a custom-trained model. Two independent from-scratch ArcFace training attempts (CPU, then GPU with a pretrained backbone) both collapsed to a non-discriminative embedding (same-person and different-person cosine similarity both ~0.9998–1.0000 on real held-out faces) — see `training/action_8_face_match/train.py` and `configs/preprocessing.md` for the full writeup. The pretrained embedder gives a real, verified same-vs-different-person similarity gap (~0.25 in isolation, ~0.07 through the full pipeline's face-detector-crop + match_score compression) but has not been benchmarked against a standard verification protocol (LFW/AgeDB TAR@FAR) — treat as a working discriminator, not a calibrated one.
- **Tamper Detection:** Synthetic forgeries generated via simple image edits (`scripts/generate_forgeries.py`) — not validated against real-world forged documents; treat the tamper score as advisory only.

## Known Limitations (be honest about these)
- **Liveness is single-frame, passive only.** No challenge-response, no depth/motion cues, no injection-attack mitigation. It will not reliably catch high-quality replay attacks or AI-generated/deepfake imagery — see the project remediation plan (Phase 2) for the planned active challenge-response layer.
- **Document classifier covers only 3 generic classes** (ID_CARD/PASSPORT/UNKNOWN), not the full set of Indian document types described in the PRD.
- **Document detector output drives cropping** but its own accuracy (mAP) has never been properly measured — see `training/action_2_doc_detector/train.py`, which reports mean IoU as an approximation, not real mAP.
- **No server-side deepfake detection** is implemented; state-of-the-art AI-video detection is not achievable purely on-device at this model budget.

## Ethical Considerations
- **Bias:** Face matching and liveness have not been evaluated for demographic fairness; do so before any real deployment.
- **Security:** This model is a frontline defense only. Pair with hardware-backed attestation (see `server/attestation_verifier.py`) and, ideally, server-side deepfake detection for higher assurance.
