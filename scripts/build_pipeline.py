import glob
import os

import numpy as np
import tensorflow as tf

print("TensorFlow Version:", tf.__version__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MATCH_FAIL_THRESHOLD = 0.4
# Calibrated empirically (2026-07-25) against the FULL composed pipeline
# (matters: standalone-classifier scores don't match the real preprocessing
# path). After adding high-resolution document positives (the real Aadhaar
# is much sharper than the low-res MIDV video-frame positives) and diverse
# UI-mockup negatives (real rendered text + embedded doc/face thumbnails,
# because a screenshot of THIS APP'S result screen literally contains a doc
# photo): real Aadhaar = 0.622; real MIDV documents ~ 0.0; 8 of 9 held-out
# real app-screenshot attacks scored 0.79-0.97 (robust margin above 0.622).
# 0.75 sits cleanly between the Aadhaar and that main screenshot cluster.
#
# KNOWN RESIDUAL GAP: one screenshot type -- a near-full-bleed LIVE CAMERA
# PREVIEW screenshot (mostly photo content, only a thin status bar + one
# caption line of UI chrome) -- scored 0.636, close to the Aadhaar's 0.622.
# This is a structurally different, narrower attack than a typical UI/result
# screenshot: it is nearly an actual photo. Catching it reliably would need
# a working document detector (action_2 is currently a no-op full-frame
# passthrough) so the classifier only ever sees a tight document crop,
# never any surrounding photo/background/chrome -- that is the proper fix,
# not further threshold tuning. Documented and deferred; re-address if this
# specific attack surface (screenshotting a live camera view) matters more
# than typical result/UI screenshots for your threat model.
NOT_DOCUMENT_THRESHOLD = 0.75
PASS_PENALTY_THRESHOLD = 0.25


def crop_resize_builtin(image, box, size):
    """crop_and_resize for batch 1 using only TFLite-builtin ops.

    box: [1, 4] normalized [y1, x1, y2, x2]. Avoids FlexCropAndResize so the
    monolith stays free of SELECT_TF_OPS (enables INT8 calibration + NNAPI).
    """
    shape = tf.shape(image)
    h = tf.cast(shape[1], tf.float32)
    w = tf.cast(shape[2], tf.float32)
    y1 = tf.cast(box[0, 0] * h, tf.int32)
    x1 = tf.cast(box[0, 1] * w, tf.int32)
    y2 = tf.cast(box[0, 2] * h, tf.int32)
    x2 = tf.cast(box[0, 3] * w, tf.int32)
    y1 = tf.clip_by_value(y1, 0, shape[1] - 1)
    x1 = tf.clip_by_value(x1, 0, shape[2] - 1)
    ch = tf.maximum(y2 - y1, 1)
    cw = tf.maximum(x2 - x1, 1)
    crop = tf.slice(image, [0, y1, x1, 0], [1, ch, cw, 3])
    return tf.image.resize(crop, size)


class KYCPipeline(tf.Module):
    def __init__(self, m3, m5, m7, m8):
        super().__init__()
        self.doc_classifier = m3
        self.tamper_detector = m5
        self.liveness = m7
        self.face_match = m8

    # document_image: [1, H, W, 3] float32 in range [0, 255]
    # selfie_image: [1, 224, 224, 3] float32 in range [0, 255]
    # *_face_box: [1, 4] normalized [y1, x1, y2, x2] in the FULL corresponding
    #   image's coordinates, computed OUTSIDE this graph by real MediaPipe
    #   FaceLandmarker detection on Android (see MonolithicKYCPipeline.kt /
    #   FaceBoxDetector.kt). There is no in-graph face detector anymore: the
    #   model previously used here (action_6, "SimpleFaceDetector") was
    #   confirmed on 2026-07-25 to be a leftover placeholder stub that always
    #   returned the identical hardcoded box [0.1, 0.6, 0.4, 0.9] regardless
    #   of input -- face-match was silently comparing near-garbage regions
    #   (a blank card background vs a sliver of ceiling) the entire time this
    #   session, despite the embedder itself being verified to discriminate
    #   real faces correctly (0.80 same-person vs 0.56 mismatch mean once fed
    #   REAL crops). MediaPipe can't run inside a TF graph, so real detection
    #   happens in Kotlin and the resulting box is passed in as data.
    # *_face_found: [1] float32, 1.0 if MediaPipe found a face, else 0.0.
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[1, None, None, 3], dtype=tf.float32, name='document_image'),
        tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32, name='selfie_image'),
        tf.TensorSpec(shape=[1, 4], dtype=tf.float32, name='document_face_box'),
        tf.TensorSpec(shape=[1], dtype=tf.float32, name='document_face_found'),
        tf.TensorSpec(shape=[1, 4], dtype=tf.float32, name='selfie_face_box'),
        tf.TensorSpec(shape=[1], dtype=tf.float32, name='selfie_face_found'),
    ])
    def __call__(self, document_image, selfie_image, document_face_box, document_face_found,
                 selfie_face_box, selfie_face_found):
        # ImageNet normalization for the PyTorch-derived models (actions 3, 7)
        mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
        std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
        full_box = tf.constant([[0.0, 0.0, 1.0, 1.0]], dtype=tf.float32)

        # 1. Document Detection: REMOVED (action 2). Confirmed 2026-07-24 to be
        #    non-functional -- it returned the identical full-frame box at
        #    ~100% confidence for a real document photo, a selfie, random
        #    noise, and solid black. Almost certainly a degenerate optimum
        #    from its MIDV-500 training data (documents usually fill most of
        #    the frame there), not a hardcoded stub like action_6, but
        #    equally useless: it provided no real localization signal, so
        #    doc_crop was always the full frame in practice anyway. Removed
        #    rather than kept as false confidence; always use the full frame.
        doc_crop = crop_resize_builtin(document_image, full_box, [224, 224])

        # 2. Document Classifier (action 3: PyTorch MobileNetV3-Small, 224x224,
        #    ImageNet mean/std, 3 classes [ID_CARD, PASSPORT, NOT_DOCUMENT]).
        #    Retrained with a REAL NOT_DOCUMENT negative class (CelebA faces +
        #    synthetic garbage) so a random photo passed as a "document" is
        #    rejected -- the original classifier had no real negatives and
        #    accepted a selfie as ID_CARD at 96%. Positives get phone-capture
        #    augmentation so it generalizes to a real phone photo of a card.
        #    Verified on the real Aadhaar (-> ID_CARD, P(NOT_DOCUMENT)=0.01)
        #    and a real selfie (-> NOT_DOCUMENT, P=0.998). Model outputs raw
        #    logits, so softmax in-graph.
        doc_class_norm = (doc_crop / 255.0 - mean) / std
        doc_logits = self.doc_classifier.signatures['serving_default'](input=doc_class_norm)['output_0']
        doc_class_probs = tf.nn.softmax(doc_logits, axis=1)
        doc_conf = tf.reshape(tf.reduce_max(doc_class_probs), [1])
        not_document_prob = tf.reshape(doc_class_probs[:, 2], [1])

        # 3. Tamper Detector (action 5: output_0 = classifier score [1,1], output_1 = seg mask).
        #    Raw /255 only -- NOT ImageNet mean/std. The training script
        #    (training/action_5_tamper/train.py) never applies mean/std
        #    normalization despite using a pretrained EfficientNetB0 backbone;
        #    the model adapted to this raw-[0,1] input during fine-tuning.
        #    Feeding it ImageNet-normalized input (as this code previously
        #    did) was a real train/inference mismatch that caused the model
        #    to saturate near 1.0 for nearly everything, including its own
        #    genuine training images -- confirmed empirically (AUC 1.0 with
        #    correct /255 preprocessing vs AUC ~0.65 with the wrong
        #    normalization, on the SAME model). See project memory 2026-07-25.
        doc_crop_norm = doc_crop / 255.0
        tamper_out = self.tamper_detector.signatures['serving_default'](input=doc_crop_norm)
        tamper_score = tf.reshape(tamper_out['output_0'], [1])

        # 4. Face crops: use the REAL boxes supplied by Android's MediaPipe
        #    detection (see class docstring above), falling back to the full
        #    frame only when MediaPipe genuinely found no face -- in which
        #    case face_found=0 zeroes out match_score below regardless of
        #    what the crop looks like.
        doc_box_clipped = tf.clip_by_value(document_face_box, 0.0, 1.0)
        selfie_box_clipped = tf.clip_by_value(selfie_face_box, 0.0, 1.0)
        doc_face_box = tf.where(document_face_found[0] >= 0.5, doc_box_clipped, full_box)
        selfie_face_box = tf.where(selfie_face_found[0] >= 0.5, selfie_box_clipped, full_box)
        doc_face_crop = crop_resize_builtin(document_image, doc_face_box, [160, 160])
        selfie_face_crop = crop_resize_builtin(selfie_image, selfie_face_box, [160, 160])
        face_found = tf.reshape(document_face_found * selfie_face_found, [1])

        # 5. Liveness (action 7: MobileNetV3Small, pretrained-ImageNet
        #    backbone, retrained on real CelebA-Spoof WITH heavy real-world
        #    augmentation -- color/white-balance jitter, JPEG recompression,
        #    blur, sensor noise, handheld rotation, simulated glasses glare --
        #    after the un-augmented version was confirmed on a real device to
        #    give liveness=0.000/0.001 on a genuinely live phone selfie
        #    (studio-distribution overfit). 224x224, ImageNet mean/std
        #    normalized. Outputs a raw logit with label convention 1=live
        #    fixed at training time, so sigmoid(logit) = P(live) directly --
        #    no inversion needed here (unlike the prior model).
        selfie_norm = (selfie_image / 255.0 - mean) / std
        liveness_logit = self.liveness.signatures['serving_default'](input=selfie_norm)['output_0']
        liveness_score = tf.reshape(tf.sigmoid(liveness_logit), [1])

        # 6. Face Match (action 8: pretrained VGGFace2 InceptionResnetV1,
        #    160x160, range [-1, 1] via (x - 127.5) / 128, 512-d embedding.
        #    The custom from-scratch ArcFace embedder was confirmed collapsed
        #    (same-person and different-person cosine similarity both ~0.9999
        #    on real data -- see memory notes 2026-07-24/25); this pretrained
        #    model gives a real ~0.27 same-vs-different similarity gap.
        doc_face_norm = (doc_face_crop - 127.5) / 128.0
        selfie_face_norm = (selfie_face_crop - 127.5) / 128.0
        emb1 = self.face_match.signatures['serving_default'](input=doc_face_norm)['output_0']
        emb2 = self.face_match.signatures['serving_default'](input=selfie_face_norm)['output_0']
        emb1_norm = tf.nn.l2_normalize(emb1, axis=1)
        emb2_norm = tf.nn.l2_normalize(emb2, axis=1)
        cosine = tf.reduce_sum(emb1_norm * emb2_norm, axis=1)
        # Cosine similarity in [-1, 1] -> [0, 1]; zeroed when no face was found
        match_score = tf.reshape((cosine + 1.0) / 2.0, [1]) * face_found

        # 7. Transparent risk rule -> [PASS, REVIEW, FAIL] scores.
        #    The decision is driven ONLY by the signals that have been
        #    validated to work on REAL captures (not just training datasets):
        #      * document validity  (is this actually an ID document?)
        #      * face match         (does the live selfie match the ID photo?)
        #      * a face being found on both images
        #    Together with the Android challenge-response capture
        #    (LivenessCaptureScreen/ChallengeController: live blink/head-turn +
        #    planar-homography anti-replay, which must be completed before a
        #    selfie can even be produced), these form a legitimate KYC core:
        #    a real ID document + a live person whose face matches the ID.
        #
        #    liveness_score (CNN) and tamper_score are returned for
        #    transparency but DO NOT gate the decision: both were empirically
        #    confirmed to have real-world generalization gaps on actual device
        #    captures (2026-07-25) -- the liveness CNN scores a genuine live
        #    phone selfie near 0, and the tamper CNN scores the genuine real
        #    Aadhaar near 1 (it only separates genuine vs forged within the
        #    synthetic MIDV training domain, AUC ~0.96, not on real-world
        #    documents). Gating on demonstrably-unreliable signals would just
        #    false-reject genuine users. Re-introduce them into the decision
        #    once their real-world accuracy is established (e.g. a working
        #    document crop so tamper sees only the card, or a real phone-selfie
        #    liveness fine-tuning set).
        not_a_document = not_document_prob > NOT_DOCUMENT_THRESHOLD
        hard_fail = tf.logical_or(
            match_score < MATCH_FAIL_THRESHOLD,
            tf.logical_or(not_a_document, face_found < 0.5)
        )
        # Penalty (PASS vs REVIEW) uses only the validated-reliable signals.
        penalty = 0.6 * (1.0 - match_score) + 0.4 * not_document_prob
        can_pass = tf.logical_and(tf.logical_not(hard_fail), penalty < PASS_PENALTY_THRESHOLD)
        final_risk = tf.where(
            hard_fail, tf.constant([[0.0, 0.0, 1.0]]),
            tf.where(can_pass, tf.constant([[1.0, 0.0, 0.0]]), tf.constant([[0.0, 1.0, 0.0]]))
        )

        return {
            'final_risk_score': final_risk,       # [1, 3] = [PASS, REVIEW, FAIL]
            'doc_class_probs': doc_class_probs,   # [1, 3]
            'doc_confidence': doc_conf,
            'tamper_score': tamper_score,
            'liveness_score': liveness_score,
            'match_score': match_score,
            'face_found': face_found,
        }


def load_calibration_images():
    """Real document/selfie images for INT8 calibration (never random noise)."""
    doc_patterns = [
        os.path.join(PROJECT_ROOT, 'android_app', 'app', 'src', 'main', 'assets', 'sample_document.jpg'),
        os.path.join(PROJECT_ROOT, 'data', 'midv500', '**', '*.tif'),
        os.path.join(PROJECT_ROOT, 'data', 'midv500', '**', '*.jpg'),
        os.path.join(PROJECT_ROOT, 'data', 'midv500', '**', '*.png'),
    ]
    selfie_patterns = [
        os.path.join(PROJECT_ROOT, 'android_app', 'app', 'src', 'main', 'assets', 'sample_selfie.jpg'),
        os.path.join(PROJECT_ROOT, 'data', 'Celeba Spoof', '**', '*.jpg'),
        os.path.join(PROJECT_ROOT, 'data', 'Celeba Spoof', '**', '*.png'),
    ]

    def collect(patterns, limit):
        paths = []
        for p in patterns:
            paths.extend(sorted(glob.glob(p, recursive=True)))
            if len(paths) >= limit:
                break
        return paths[:limit]

    doc_paths = collect(doc_patterns, 50)
    selfie_paths = collect(selfie_patterns, 50)
    if not doc_paths or not selfie_paths:
        raise RuntimeError(
            "No real calibration images found under data/ or android_app assets. "
            "INT8 calibration on random noise is not acceptable; add real images first."
        )
    return doc_paths, selfie_paths


def make_representative_dataset(doc_paths, selfie_paths, num_samples=32):
    from PIL import Image

    def load(path, h, w):
        img = Image.open(path).convert('RGB').resize((w, h), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)[np.newaxis, ...]

    # A generic centered box for calibration purposes only -- this just needs
    # to feed the face-match branch plausible, in-range activations for INT8
    # range calibration; it is NOT used for real detection (that happens on
    # Android via MediaPipe and is passed in as real data at inference time).
    generic_box = np.array([[0.2, 0.3, 0.8, 0.7]], dtype=np.float32)
    found = np.array([1.0], dtype=np.float32)

    def representative_dataset():
        yielded = 0
        n = min(num_samples, max(len(doc_paths), len(selfie_paths)))
        for i in range(n):
            try:
                doc = load(doc_paths[i % len(doc_paths)], 1080, 1920)
                selfie = load(selfie_paths[i % len(selfie_paths)], 224, 224)
            except Exception as e:
                print(f"Skipping unreadable calibration image: {e}")
                continue
            yielded += 1
            # NOTE: the calibrator feeds inputs in the compiled interpreter's
            # actual input order, NOT the input_signature declaration order
            # above. Confirmed deterministically via a float (unquantized)
            # conversion + `interpreter.get_input_details()`, which showed:
            # 0 selfie_image, 1 selfie_face_box, 2 document_face_found,
            # 3 document_image, 4 selfie_face_found, 5 document_face_box.
            # Re-check this the same way if the signature changes.
            yield [selfie, generic_box, found, doc, found, generic_box]
        if yielded == 0:
            raise RuntimeError("No calibration images could be decoded")

    return representative_dataset


def verify_liveness_discriminates(tflite_model_bytes, doc_paths, min_gap=0.15):
    """Sanity check: liveness_score must actually separate real live faces
    from real spoof faces post-quantization, not just vary incidentally among
    same-class images (a same-class-only std check was fooled by INT8
    collapsing live/spoof to near-identical quantized buckets -- see project
    memory 2026-07-25). Pulls real CelebA-Spoof live AND spoof test images.
    """
    from PIL import Image

    tmp_path = "models/_quant_check.tflite"
    with open(tmp_path, "wb") as f:
        f.write(tflite_model_bytes)
    interpreter = tf.lite.Interpreter(
        model_path=tmp_path,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    runner = interpreter.get_signature_runner('serving_default')

    def load(path, h, w):
        img = Image.open(path).convert('RGB').resize((w, h), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)[np.newaxis, ...]

    spoof_base = os.path.join(PROJECT_ROOT, 'data', 'Celeba Spoof', 'CelebA_Spoof', 'Data', 'test')
    live_paths = sorted(glob.glob(os.path.join(spoof_base, '*', 'live', '*.png')))[:8]
    spoof_paths = sorted(glob.glob(os.path.join(spoof_base, '*', 'spoof', '*.png')))[:8]
    if not live_paths or not spoof_paths:
        raise RuntimeError("No CelebA-Spoof test images found for the liveness discrimination check")

    doc = load(doc_paths[0], 1080, 1920)
    generic_box = np.array([[0.2, 0.3, 0.8, 0.7]], dtype=np.float32)
    found = np.array([1.0], dtype=np.float32)

    def score(p):
        out = runner(document_image=doc, selfie_image=load(p, 224, 224),
                      document_face_box=generic_box, document_face_found=found,
                      selfie_face_box=generic_box, selfie_face_found=found)
        return float(out['liveness_score'][0])

    live_scores = [score(p) for p in live_paths]
    spoof_scores = [score(p) for p in spoof_paths]
    os.remove(tmp_path)
    gap = float(np.mean(live_scores) - np.mean(spoof_scores))
    print(f"Liveness discrimination check: live={[round(s, 3) for s in live_scores]} "
          f"spoof={[round(s, 3) for s in spoof_scores]} gap={gap:.4f}")
    return gap >= min_gap


def main():
    print("Loading component SavedModels...")
    try:
        m3 = tf.saved_model.load("models/saved_model/action_3_pt")
        m5 = tf.saved_model.load("models/saved_model/action_5_kyc")
        m7 = tf.saved_model.load("models/saved_model/action_7_augmented")
        m8 = tf.saved_model.load("models/saved_model/action_8_facenet")
        print("All models loaded successfully!")
    except Exception as e:
        print("Error loading models:", e)
        return

    print("Building Unified Pipeline...")
    pipeline = KYCPipeline(m3, m5, m7, m8)

    out_dir = "models/unified_pipeline_savedmodel"
    os.makedirs(out_dir, exist_ok=True)

    print("Saving monolithic graph...")
    tf.saved_model.save(pipeline, out_dir, signatures={'serving_default': pipeline.__call__})
    print(f"Monolithic pipeline saved to {out_dir}")

    print("Converting to TFLite (INT8, real-image calibration)...")
    doc_paths, selfie_paths = load_calibration_images()
    print(f"Calibrating with {len(doc_paths)} document and {len(selfie_paths)} selfie images")
    converter = tf.lite.TFLiteConverter.from_saved_model(out_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = make_representative_dataset(doc_paths, selfie_paths)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]

    # Full-integer PTQ is disabled: on a real device (Pixel/Nothing phone,
    # tensorflow-lite Android runtime 2.17.0 -- the newest published version)
    # a full-INT8 build of this graph failed to load with
    # "Didn't find op for builtin opcode 'SQRT' version '2'". That op comes
    # from tf.nn.l2_normalize() in the face-match cosine-similarity step and
    # gets a newer op version under full-INT8 quantization than any published
    # TFLite Android runtime currently supports -- a real forward-compat gap,
    # not something the liveness-discrimination check below would catch
    # (desktop verification uses the matching, newer TF-bundled interpreter).
    use_full_int8 = False
    if use_full_int8:
        try:
            tflite_model = converter.convert()
        except RuntimeError as e:
            if 'Flex' not in str(e):
                raise
            # The INT8 calibrator cannot execute Flex ops (tf.image.crop_and_resize),
            # so full-integer calibration is impossible while the graph contains them.
            print(f"INT8 calibration unavailable (Flex ops in graph): {e}")
            use_full_int8 = False

    if use_full_int8 and not verify_liveness_discriminates(tflite_model, doc_paths):
        # Full-integer activation quantization collapsed the liveness head's
        # output to near-constant values across visibly different real faces
        # (observed: MobileNetV3Small's hard-swish activations are notoriously
        # quantization-sensitive under naive full-INT8 PTQ). A liveness model
        # that can't tell faces apart is worse than a bigger model that can,
        # so fall back to dynamic-range (weights-only INT8, float activations).
        print("Full INT8 quantization degrades liveness discrimination — "
              "falling back to dynamic-range quantization (weights-only).")
        use_full_int8 = False

    if not use_full_int8:
        converter = tf.lite.TFLiteConverter.from_saved_model(out_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        tflite_model = converter.convert()
        print("Quantization: dynamic-range (weights-only)")
    else:
        print("Quantization: full INT8 with real-image calibration (liveness discrimination verified)")
    with open("models/kyc_monolithic_pipeline.tflite", "wb") as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / 1e6
    print(f"Success! Pipeline converted to TFLite: {size_mb:.2f}MB")

if __name__ == "__main__":
    main()
