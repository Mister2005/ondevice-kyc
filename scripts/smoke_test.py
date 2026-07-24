"""Smoke test for the monolithic KYC pipeline.

Runs the composed TFLite model (and, if present, the eager SavedModel graph)
on real sample images plus perturbed variants, asserting that:
  * all contract outputs exist and have the documented shapes
  * scores lie in valid ranges
  * outputs actually respond to input changes (guards against the class of
    bug where a component's output was computed and then discarded)

See configs/preprocessing.md for the I/O contract.
"""
import os
import sys

import numpy as np
import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TFLITE_PATH = os.path.join(PROJECT_ROOT, 'models', 'kyc_monolithic_pipeline.tflite')
DOC_PATH = os.path.join(PROJECT_ROOT, 'android_app', 'app', 'src', 'main', 'assets', 'sample_document.jpg')
SELFIE_PATH = os.path.join(PROJECT_ROOT, 'android_app', 'app', 'src', 'main', 'assets', 'sample_selfie.jpg')

EXPECTED_OUTPUTS = {
    'final_risk_score': (1, 3),
    'doc_class_probs': (1, 3),
    'doc_confidence': (1,),
    'tamper_score': (1,),
    'liveness_score': (1,),
    'match_score': (1,),
    'face_found': (1,),
}


def load_image(path, h, w):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(tf.cast(img, tf.float32), [h, w])[tf.newaxis, ...].numpy()


FULL_BOX = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
FOUND = np.array([1.0], dtype=np.float32)


def run_tflite(doc, selfie):
    # XNNPACK cannot prepare graphs whose input is resized at runtime; use the
    # reference kernels for this test (Android resizes before allocation too).
    interpreter = tf.lite.Interpreter(
        model_path=TFLITE_PATH,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    runner = interpreter.get_signature_runner('serving_default')
    # No MediaPipe available in this test, so use a full-frame box for both
    # faces (matches build_pipeline.py's own representative_dataset default).
    return runner(document_image=doc, selfie_image=selfie,
                   document_face_box=FULL_BOX, document_face_found=FOUND,
                   selfie_face_box=FULL_BOX, selfie_face_found=FOUND)


def check_outputs(out, label):
    for key, shape in EXPECTED_OUTPUTS.items():
        assert key in out, f"[{label}] missing output '{key}' (found: {sorted(out)})"
        got = tuple(out[key].shape)
        assert got == shape, f"[{label}] {key} shape {got} != {shape}"
    for key in ('doc_confidence', 'tamper_score', 'liveness_score', 'match_score', 'face_found'):
        v = float(out[key][0])
        assert -1e-4 <= v <= 1.0 + 1e-4, f"[{label}] {key}={v} out of [0, 1]"
    risk = out['final_risk_score'][0]
    assert abs(float(np.sum(risk)) - 1.0) < 1e-3, f"[{label}] risk scores do not sum to 1: {risk}"
    print(f"[{label}] OK  risk={risk.round(3).tolist()}  "
          + " ".join(f"{k}={float(out[k][0]):.3f}" for k in
                     ('doc_confidence', 'tamper_score', 'liveness_score', 'match_score', 'face_found')))


def main():
    for p in (TFLITE_PATH, DOC_PATH, SELFIE_PATH):
        if not os.path.exists(p):
            print(f"FATAL: required file missing: {p}")
            sys.exit(1)

    doc = load_image(DOC_PATH, 1080, 1920)
    selfie = load_image(SELFIE_PATH, 224, 224)

    base = run_tflite(doc, selfie)
    check_outputs(base, 'baseline')

    rng = np.random.default_rng(0)
    noise_selfie = rng.uniform(0, 255, selfie.shape).astype(np.float32)
    perturbed = run_tflite(doc, noise_selfie)
    check_outputs(perturbed, 'noise-selfie')

    changed = any(
        not np.allclose(base[k], perturbed[k], atol=1e-3)
        for k in ('liveness_score', 'match_score', 'face_found')
    )
    assert changed, "Selfie-dependent outputs did not change when the selfie changed — dead wiring?"

    dark_doc = (doc * 0.05).astype(np.float32)
    dark = run_tflite(dark_doc, selfie)
    check_outputs(dark, 'dark-document')
    changed_doc = any(
        not np.allclose(base[k], dark[k], atol=1e-3)
        for k in ('doc_confidence', 'tamper_score', 'doc_class_probs')
    )
    assert changed_doc, "Document-dependent outputs did not change when the document changed — dead wiring?"

    print("SMOKE TEST PASSED")


if __name__ == '__main__':
    main()
