"""Converts the notebook-trained Keras liveness + face-match weights into
SavedModels consumable by build_pipeline.py.

Replaces two components that were previously either non-functional or fake:
  - action_7 (liveness): the PyTorch model was trained on trivially-separable
    blur/noise "spoofs" (see scripts/generate_liveness.py) and was meaningless.
    This model was trained on real CelebA-Spoof and measures AUC ~0.987
    (verified against held-out real test images), but its raw sigmoid output
    is P(spoof) due to a label-orientation bug in the training notebook (now
    fixed in generate_notebooks.py for future retrains). build_pipeline.py
    inverts the score at graph-build time; this script exports the raw model
    unchanged.
  - action_8 (face match): the PyTorch model shipped with random weights.
    This is a real ArcFace-trained 512-d embedder.

Architectures are reconstructed exactly as in generate_notebooks.py's
notebook-4 export cell so the loaded weights line up.
"""
import os

import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, 'training_notebooks', 'saved_models')


def build_liveness_model():
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3), include_top=False, weights=None
    )
    inputs = tf.keras.Input(shape=(224, 224, 3), name='selfie_input')
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid', dtype='float32', name='spoof_prob')(x)
    return tf.keras.Model(inputs, outputs)


def build_embedder():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(112, 112, 3), include_top=False, weights=None
    )
    inputs = tf.keras.Input(shape=(112, 112, 3), name='image_input')
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(512, name='embedding')(x)
    return tf.keras.Model(inputs, x)


def main():
    print("Loading liveness model (MobileNetV3Small, CelebA-Spoof-trained)...")
    liveness = build_liveness_model()
    liveness.load_weights(os.path.join(WEIGHTS_DIR, 'liveness_model_weights.h5'))
    out_dir = os.path.join(PROJECT_ROOT, 'models', 'saved_model', 'action_7_keras')
    tf.saved_model.save(liveness, out_dir)
    print(f"Saved liveness SavedModel to {out_dir}")

    print("Loading face-match embedder (MobileNetV2, ArcFace-trained)...")
    embedder = build_embedder()
    embedder.load_weights(os.path.join(WEIGHTS_DIR, 'face_match_weights.h5'))
    out_dir = os.path.join(PROJECT_ROOT, 'models', 'saved_model', 'action_8_keras')
    tf.saved_model.save(embedder, out_dir)
    print(f"Saved face-match SavedModel to {out_dir}")


if __name__ == '__main__':
    main()
