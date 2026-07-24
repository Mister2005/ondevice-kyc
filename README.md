# On-Device KYC Pipeline

An end-to-end Know Your Customer (KYC) verification pipeline that runs entirely on-device via TensorFlow Lite. A document photo and a live-captured selfie are checked for face match, liveness, document validity, and tamper signals — no image or biometric data ever leaves the phone.

**Status:** the core pipeline (face match, document validity gate, liveness signal) is implemented, wired correctly, and verified end-to-end on a real device with a real ID document and a real live selfie. See [Known Limitations](#known-limitations) for what's still rough around the edges.

## System Architecture

A single composed `tf.Module` graph (`scripts/build_pipeline.py`) wraps four component models. Face detection is **not** part of the TFLite graph — it runs natively via MediaPipe FaceLandmarker in Kotlin (`FaceBoxDetector.kt`) and the resulting boxes are passed into the graph as plain float tensors.

```mermaid
graph TD
    Doc[Document Image] -->|full frame, 224x224| DC[Document Classifier]
    Doc -->|face box from MediaPipe| DF[Face Crop 160x160]
    Selfie[Selfie Image 224x224] --> LV[Liveness Detector]
    Selfie -->|face box from MediaPipe| SF[Face Crop 160x160]
    DF --> FM[Face Embedder]
    SF --> FM
    DC -->|softmax| DocProbs[doc_class_probs]
    LV -->|sigmoid| Liveness[liveness_score]
    FM -->|cosine similarity| Match[match_score]
    DocProbs --> Risk[Risk Gate]
    Match --> Risk
    Risk --> Final[final_risk_score: PASS / REVIEW / FAIL]
```

### Component models

| Stage | Model | Architecture | Notes |
|---|---|---|---|
| Document classifier | `action_3` | MobileNetV3-Small (PyTorch) | 3 classes: `ID_CARD`, `PASSPORT`, `NOT_DOCUMENT`. Trained with a real negative class (CelebA-Spoof faces, synthetic garbage, procedurally-generated app-screenshot mockups) so a random photo can't pass as a document. |
| Tamper detector | `action_5` | EfficientNet-B0, dual head (classifier + U-Net mask) | Trained on synthetic forgeries (copy-move/splice/inpaint) over real document scans, with phone-recapture augmentation applied **common-mode** to both genuine and tampered classes (so "this was photographed with a phone" isn't itself a tamper signal). |
| Liveness detector | `action_7` | MobileNetV3-Small (PyTorch) | Trained on CelebA-Spoof with heavy real-world augmentation (lighting/white-balance jitter, JPEG recompression, blur, sensor noise, glare, rotation) so it generalizes past CelebA-Spoof's studio-style capture conditions. |
| Face embedder | `action_8` | Pretrained VGGFace2 InceptionResnetV1 (`facenet-pytorch`) | 512-d embeddings, compared via cosine similarity. Not trained in this repo — used as-is; a from-scratch ArcFace embedder was tried and found to collapse (same-person and different-person similarity both ~0.9999) and was discarded in favor of this pretrained model. |

There is **no in-graph document/face detector**. An earlier `action_2` document detector and `action_6` face detector both turned out to be non-functional (see [Known Limitations](#known-limitations)) and were removed from the graph entirely; real face localization now happens via MediaPipe in the Android app.

## Pipeline Signature

The compiled `models/kyc_monolithic_pipeline.tflite` exposes one signature (`serving_default`) with:

**Inputs**
| Name | Shape | Notes |
|---|---|---|
| `document_image` | `[1, H, W, 3]` float32, `[0, 255]` | Full document photo, any resolution |
| `selfie_image` | `[1, 224, 224, 3]` float32, `[0, 255]` | |
| `document_face_box` | `[1, 4]` float32 | Normalized `[y1, x1, y2, x2]`, from MediaPipe on the document photo |
| `document_face_found` | `[1]` float32 | `1.0` if MediaPipe found a face, else `0.0` |
| `selfie_face_box` | `[1, 4]` float32 | Same, for the selfie |
| `selfie_face_found` | `[1]` float32 | |

**Outputs**
| Name | Shape | Notes |
|---|---|---|
| `final_risk_score` | `[1, 3]` | One-hot `[PASS, REVIEW, FAIL]` |
| `doc_class_probs` | `[1, 3]` | Softmax over `[ID_CARD, PASSPORT, NOT_DOCUMENT]` |
| `doc_confidence` | `[1]` | Max of the above |
| `tamper_score` | `[1]` | 0=genuine, 1=tampered — **advisory, does not gate the decision** (see below) |
| `liveness_score` | `[1]` | 0=spoof, 1=live — **advisory, does not gate the decision** |
| `match_score` | `[1]` | Face cosine similarity, rescaled to `[0, 1]`, zeroed if either face wasn't found |
| `face_found` | `[1]` | `1.0` only if both document and selfie faces were found |

### Why liveness and tamper don't gate the decision

`final_risk_score` is currently computed only from `match_score` and `doc_class_probs`:
- **Hard-fail** if `match_score < 0.4`, or the document classifies as `NOT_DOCUMENT` (`p > 0.75`), or no face was found.
- Otherwise **PASS** if a weighted penalty on `(1 - match_score)` and `NOT_DOCUMENT` probability is low, else **REVIEW**.

This is intentional, not an oversight: both the liveness and tamper CNNs were found to have real generalization gaps between their training distribution and actual phone captures (a genuinely live selfie scored `liveness≈0`, and a genuine phone photo of a real ID scored `tamper≈0.98`). Gating on unreliable signals would false-reject genuine users. Real liveness assurance instead comes from the **active challenge-response flow** on Android (see below) — a live blink/head-turn interaction with a planar-homography anti-replay check — which is a prerequisite for the selfie to exist at all. `liveness_score` and `tamper_score` are still computed and returned for transparency, and both were substantially improved this session (see below), but the risk gate doesn't depend on them yet.

## Android App

- `FaceBoxDetector.kt` — MediaPipe FaceLandmarker (`IMAGE` mode), with a tiled 2×2 fallback for faces that are a small fraction of a large document photo.
- `MonolithicKYCPipeline.kt` — loads the TFLite model, resolves input/output tensors **by exact name** (not index or loose substring match — a real bug here once caused the wrong tensor to get resized), runs both face detections, and invokes the signature.
- `LivenessCaptureScreen.kt` / `ChallengeController.kt` — CameraX + MediaPipe live capture with a randomized blink/head-turn challenge and a planar-homography check that rejects flat photo/screen replay motion. Selfies can only come from this flow — gallery picks and stills are not accepted for the selfie.
- Cached KYC images are deleted immediately after each run; `allowBackup=false`; `FLAG_SECURE` is set on non-debuggable builds.

## Building the Pipeline

```bash
python scripts/build_pipeline.py
```

This loads the four component SavedModels from `models/saved_model/`, composes the `tf.Module`, calibrates against real images from `data/`, and writes `models/kyc_monolithic_pipeline.tflite`. Quantization is **dynamic-range (weights-only)**, not full INT8 — full INT8 was tried and rejected twice: once because it collapsed liveness discrimination under naive PTQ, and once because it emits a `SQRT` op version that no published Android TFLite runtime (`org.tensorflow:tensorflow-lite`, currently pinned to `2.17.0`) supports yet.

To deploy: copy the compiled model to `android_app/app/src/main/assets/kyc_monolithic_pipeline.tflite` and rebuild.

## Fine-tuning on real hard examples

Three of the four component models have a `finetune_real_hard_examples.py` script under their `training/action_*` directory (`action_3_doc_classifier`, `action_5_tamper`, `action_7_liveness`). These continue training from the existing checkpoint at a very low learning rate on a mix of (a) a large sample of the original training data, so the model doesn't forget what it already knew, and (b) real captured images that were found to fail, heavily oversampled with augmentation. This is the mechanism used to close specific real-world generalization gaps discovered via device testing — see `data/real_hard_examples/` for the images used. After fine-tuning, re-export to a SavedModel (PyTorch → ONNX → `onnx2tf`) and rerun `build_pipeline.py`.

**Important preprocessing gotcha found while doing this:** the graph resizes document images with `tf.image.resize`, not PIL. At the ~12x downsampling ratio a full-resolution document photo goes through, PIL's resize and `tf.image.resize` produce meaningfully different results — enough to swing the document classifier's output by 25+ points of probability. Any offline verification of a real capture must resize the same way the graph does, or the numbers won't match what the device actually sees.

## Known Limitations

- **Document detector (`action_2`) and the original face detector (`action_6`) were both non-functional** and have been removed from the graph. `action_2` returned the same full-frame box at ~100% confidence for any input (a real document, a selfie, random noise, solid black) — a training-data artifact (MIDV-500 clips mostly have the document filling the frame) rather than a hardcoded stub, but equally useless. `action_6` was a literal leftover placeholder that always returned an identical hardcoded box. Real face localization now happens in Kotlin via MediaPipe; there is currently no in-graph document localization at all (the classifier/tamper models see the full frame).
- **Liveness and tamper scores are not fully robust across all real-world conditions.** This session's fine-tuning fixed the specific real failures found (see below) without regressing held-out validation, but it is few-shot fine-tuning on a handful of real images, not a large real-world dataset. Treat both as "meaningfully improved, not proven robust" until validated against a broader set of real captures.
- **Tamper detection is trained on synthetic forgeries** (copy-move, splice, inpainting) over real document scans — it has not been validated against real-world forged documents.
- **The document classifier only recognizes single-page, upright, front-facing captures.** A photo containing both sides of a card in one rotated frame is out of scope and will be misclassified — this is a capture-flow expectation, not a bug.
- **Risk gating currently ignores liveness and tamper signals entirely** (see above) — real assurance relies on the Android challenge-response flow, not the on-device liveness CNN.

### What was fixed this session (with verification, not just claims)

1. **Face-match was comparing garbage, not faces.** The in-graph face detector (`action_6`) always returned the same hardcoded box regardless of input — confirmed by reproducing the identical output against a real document and a real selfie, and matching it to a hardcoded constant in the training script. Face-match was silently comparing a blank ID background to a sliver of ceiling. Fixed by moving face detection to MediaPipe in Kotlin.
2. **`liveness_score` reporting exactly 0 on a genuinely live selfie** turned out to be a chain of three separate bugs, not a model issue: (a) full-INT8 quantization emitted a `SQRT` op version incompatible with the on-device TFLite runtime, crashing model load; (b) after forcing dynamic-range quantization, an Android-side tensor lookup that matched input names by loose substring (`"document"`/`"selfie"`) grabbed the wrong tensor once face-box inputs were added, corrupting shapes; (c) once both were fixed, the liveness model itself still scored some real selfies near 0 — a genuine cross-domain generalization gap, closed via hard-example fine-tuning (verified: two previously-failing real selfies now score 0.97–1.00, held-out CelebA-Spoof AUC unchanged at 0.985).
3. **The document detector (`action_2`) was discovered to be a no-op** (see above) and removed, simplifying the graph.
4. **The document classifier confidently rejected a genuine, cleanly-photographed Aadhaar card as `NOT_DOCUMENT`** (77–83% depending on exact capture). Root-caused to a real train/inference preprocessing mismatch (PIL resize used during fine-tuning verification vs. `tf.image.resize` used in the actual graph, which differ substantially at the ~12x downsampling a full-resolution document photo goes through) plus insufficient exposure to this exact capture profile. Fixed via hard-example fine-tuning with resize-matched preprocessing (verified: `NOT_DOCUMENT` probability dropped from 0.77 to 0.10 on the failing image, held-out validation accuracy unchanged at 100%).
5. **Tamper score saturated near 1.0 on genuine real documents**, despite an earlier fix already making phone-recapture common-mode between genuine/tampered classes. Fixed via the same hard-example fine-tuning approach (verified: the same real document's tamper score dropped from 0.88 to 0.58, held-out real/tampered separation unchanged: real mean 0.049 vs. tampered mean 0.958).
6. **End-to-end, on a real device, with a real Aadhaar card and a real live-challenge selfie:** `Document Type: ID_CARD`, `Risk Category: PASS`, `Liveness: 0.581`, `Face match: 0.744`, `Tamper: 0.263`, `Doc confidence: 0.904`.

## Repository Structure

```text
ondevice-kyc/
├── android_app/                        # Kotlin app: capture flow, MediaPipe face detection, TFLite inference
├── data/
│   ├── real_hard_examples/             # Real captures used for hard-example fine-tuning
│   └── ...                             # MIDV-500, CelebA-Spoof, tamper/forgery datasets
├── models/
│   ├── saved_model/                    # Component TF SavedModels (action_3, action_5, action_7, action_8)
│   └── kyc_monolithic_pipeline.tflite   # Compiled, composed pipeline
├── scripts/
│   └── build_pipeline.py               # Composes the SavedModels into one tf.Module and converts to TFLite
├── training/
│   ├── action_3_doc_classifier/
│   ├── action_5_tamper/
│   ├── action_7_liveness/
│   └── action_8_face_match/
├── server/                             # Attestation verification (nonce replay store, fail-closed)
└── configs/preprocessing.md            # Preprocessing contract enforced across build/Android/benchmark
```
