"""
Action 3 — Document Classifier: Model + Training
==================================================
EfficientNet-Lite0 with custom classification head.
7-class: AADHAAR_FRONT, AADHAAR_BACK, PAN, PASSPORT, DL, VOTER_ID, UNKNOWN

Training: 2-phase (frozen backbone → fine-tune top layers)
Target: Top-1 accuracy > 95%, <2MB TFLite, <20ms inference

Reference: TRD Section 3 (Action 3), Feature Ticket TICKET-009
"""

import os
import sys
import argparse
import json
import random
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Document type classes
DOC_CLASSES = ['ID_CARD', 'PASSPORT', 'UNKNOWN']
NUM_CLASSES = len(DOC_CLASSES)


def set_seed(seed: int = 42):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model() -> keras.Model:
    """
    Build EfficientNet-Lite0 document classifier.
    
    Architecture:
        EfficientNetB0 (ImageNet pretrained, frozen) →
        GlobalAvgPool → Dropout(0.3) → Dense(128, relu) → Dense(7, softmax)
    """
    base_model = keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet',
    )
    base_model.trainable = False  # Freeze for Phase 1
    
    x = keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(128, activation='relu', name='classifier_fc1')(x)
    x = keras.layers.Dropout(0.2)(x)
    output = keras.layers.Dense(NUM_CLASSES, activation='softmax', name='doc_class_output')(x)
    
    model = keras.Model(inputs=base_model.input, outputs=output)
    return model


def create_dataset(data_dir: str, split: str, batch_size: int = 32) -> tf.data.Dataset:
    """
    Create TF dataset from directory structure.
    
    Expected:
        data_dir/
            split/
                AADHAAR_FRONT/
                    img_001.jpg
                PAN/
                    img_002.jpg
                ...
    
    Expected:
        data_dir/
            split/
                AADHAAR_FRONT/
                    img_001.jpg
                PAN/
                    img_002.jpg
                ...
    """
    split_dir = os.path.join(data_dir, split)
    
    if os.path.exists(split_dir):
        dataset = keras.utils.image_dataset_from_directory(
            split_dir,
            labels='inferred',
            label_mode='categorical',
            class_names=DOC_CLASSES,
            batch_size=batch_size,
            image_size=(224, 224),
            seed=42,
        )
        return dataset
    else:
        raise FileNotFoundError(f"[ERROR] {split_dir} not found. Please ensure actual dataset is downloaded and reorganized.")





def augment_train(image, label):
    """Data augmentation for training."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    return image, label


def train(args):
    """Two-phase training: frozen backbone → fine-tune."""
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f" Action 3: Document Classifier Training")
    print(f" Classes: {DOC_CLASSES}")
    print(f" Phase 1: {args.phase1_epochs} epochs (frozen backbone)")
    print(f" Phase 2: {args.phase2_epochs} epochs (fine-tune top layers)")
    print(f"{'='*60}\n")
    
    # Build model
    model = build_model()
    
    # Data
    train_ds = create_dataset(args.data_dir, 'train', args.batch_size)
    val_ds = create_dataset(args.data_dir, 'val', args.batch_size)
    
    # ===== PHASE 1: Frozen backbone =====
    print("\n[PHASE 1] Training with frozen backbone...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.phase1_epochs,
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        ],
    )
    
    # ===== PHASE 2: Fine-tune top layers =====
    print("\n[PHASE 2] Fine-tuning top 20 backbone layers...")
    for layer in model.layers[-20:]:
        if not isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = True
    
    # Freeze all but top 20 layers - already frozen in phase 1, just unfroze the top ones
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.phase2_epochs,
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
        ],
    )
    
    # ===== Save Model =====
    # Keras SavedModel
    saved_model_path = os.path.join(args.output_dir, 'saved_model')
    try:
        model.export(saved_model_path)
    except AttributeError:
        model.save(saved_model_path)
    print(f"\n[SAVE] Keras model saved to: {saved_model_path}")
    
    # TFLite conversion (INT8 dynamic range)
    tflite_path = os.path.join(args.output_dir, 'action_3_doc_classifier.tflite')
    convert_to_tflite(model, tflite_path)
    
    # Plot training curves
    plot_curves(history1, history2, args.output_dir)
    
    # Save training log
    save_log(history1, history2, args)
    
    print(f"\n[DONE] Action 3 training complete.")
    return model


def convert_to_tflite(model: keras.Model, output_path: str):
    """Convert to TFLite with INT8 dynamic range quantization."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # INT8 dynamic
    
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / 1e6
    print(f"[TFLITE] Saved: {output_path} — {size_mb:.2f}MB (target: <2MB)")
    
    # Quick validation
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    print(f"[TFLITE] Input: {inp['shape']} {inp['dtype']}")
    print(f"[TFLITE] Output: {out['shape']} {out['dtype']}")


def plot_curves(h1, h2, output_dir: str):
    """Plot training curves from both phases."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    all_loss = h1.history['loss'] + h2.history['loss']
    all_val_loss = h1.history['val_loss'] + h2.history['val_loss']
    ax1.plot(all_loss, label='Train Loss', linewidth=2)
    ax1.plot(all_val_loss, label='Val Loss', linewidth=2)
    ax1.axvline(x=len(h1.history['loss']), color='gray', linestyle='--', label='Phase 2 Start')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Action 3: Document Classifier — Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    all_acc = h1.history['accuracy'] + h2.history['accuracy']
    all_val_acc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    ax2.plot(all_acc, label='Train Acc', linewidth=2)
    ax2.plot(all_val_acc, label='Val Acc', linewidth=2)
    ax2.axvline(x=len(h1.history['accuracy']), color='gray', linestyle='--', label='Phase 2 Start')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Action 3: Document Classifier — Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved to: {path}")


def save_log(h1, h2, args):
    """Save training log as JSON."""
    log = {
        'action': 'Action 3 — Document Classifier',
        'model': 'EfficientNet-Lite0 + custom head',
        'classes': DOC_CLASSES,
        'num_classes': NUM_CLASSES,
        'phase1_epochs': len(h1.history['loss']),
        'phase2_epochs': len(h2.history['loss']),
        'final_train_acc': float(h2.history['accuracy'][-1]),
        'final_val_acc': float(h2.history['val_accuracy'][-1]),
        'config': vars(args),
    }
    path = os.path.join(args.output_dir, 'training_log.json')
    with open(path, 'w') as f:
        json.dump(log, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Action 3: Document Classifier Training")
    parser.add_argument('--data_dir', type=str, default='data/midv500')
    parser.add_argument('--output_dir', type=str, default='models/action_3')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--phase1_epochs', type=int, default=20)
    parser.add_argument('--phase2_epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true', help='Quick test mode')
    args = parser.parse_args()
    
    if args.test:
        args.phase1_epochs = 2
        args.phase2_epochs = 1
        print("[TEST MODE] Running with 2+1 epochs")
    
    train(args)


if __name__ == "__main__":
    main()
