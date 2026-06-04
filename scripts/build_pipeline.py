import os
import tensorflow as tf
import numpy as np

print("TensorFlow Version:", tf.__version__)

class KYCPipeline(tf.Module):
    def __init__(self, m2, m3, m5, m6, m7, m8, m9):
        super().__init__()
        self.doc_detector = m2
        self.doc_classifier = m3
        self.tamper_detector = m5
        self.face_detector = m6
        self.liveness = m7
        self.face_match = m8
        self.risk_scorer = m9

    # document_image: [1, H, W, 3] float32 in range [0, 255]
    # selfie_image: [1, 224, 224, 3] float32 in range [0, 255]
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[1, None, None, 3], dtype=tf.float32, name='document_image'),
        tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32, name='selfie_image')
    ])
    def __call__(self, document_image, selfie_image):
        # Preprocessing factors for PyTorch models
        mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
        std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

        # 1. Document Detection (Action 2 expects NHWC 1x480x640x3, normalized)
        doc_det_input = tf.image.resize(document_image, [480, 640])
        doc_det_norm = (doc_det_input / 255.0 - mean) / std
        det_out = self.doc_detector.signatures['serving_default'](input=doc_det_norm)
        
        # 2. Mock Crop (using full document as crop for stability)
        boxes = tf.constant([[0.1, 0.1, 0.9, 0.9]], dtype=tf.float32)
        box_indices = tf.constant([0], dtype=tf.int32)
        doc_crop = tf.image.crop_and_resize(document_image, boxes, box_indices, [224, 224])
        
        # 3. Document Classifier (Action 3 expects NHWC 1x224x224x3, range [0, 255])
        doc_class_out = self.doc_classifier.signatures['serving_default'](keras_tensor=doc_crop)
        doc_class_tensor = list(doc_class_out.values())[0]
        doc_conf = tf.reshape(tf.reduce_max(doc_class_tensor), [1])

        # 4. Tamper Detector (Action 5 expects NHWC 1x224x224x3, normalized)
        doc_crop_norm = (doc_crop / 255.0 - mean) / std
        tamper_out = self.tamper_detector.signatures['serving_default'](input=doc_crop_norm)
        tamper_score = tf.reshape(tf.reduce_max(list(tamper_out.values())[0]), [1])

        # 5. Face Detector (Action 6 expects NHWC, usually [0, 255] float32)
        face_det_out = self.face_detector.signatures['serving_default'](image=document_image)
        face_boxes = face_det_out['detection_boxes']
        doc_face_crop = tf.image.crop_and_resize(document_image, face_boxes[0], box_indices, [112, 112])
        
        selfie_det_out = self.face_detector.signatures['serving_default'](image=selfie_image)
        selfie_face_boxes = selfie_det_out['detection_boxes']
        selfie_face_crop = tf.image.crop_and_resize(selfie_image, selfie_face_boxes[0], box_indices, [112, 112])

        # 6. Liveness Check (Action 7 expects NHWC 1x224x224x3, normalized)
        selfie_norm = (selfie_image / 255.0 - mean) / std
        liveness_out = self.liveness.signatures['serving_default'](input=selfie_norm)
        liveness_score = tf.reshape(tf.reduce_max(list(liveness_out.values())[0]), [1])

        # 7. Face Match (Action 8 expects NHWC 1x112x112x3, [-1, 1])
        doc_face_norm = (doc_face_crop / 255.0 - 0.5) / 0.5
        selfie_face_norm = (selfie_face_crop / 255.0 - 0.5) / 0.5
        emb1 = self.face_match.signatures['serving_default'](face_input=doc_face_norm)
        emb2 = self.face_match.signatures['serving_default'](face_input=selfie_face_norm)
        emb1_tensor = list(emb1.values())[0]
        emb2_tensor = list(emb2.values())[0]
        
        emb1_norm = tf.nn.l2_normalize(emb1_tensor, axis=1)
        emb2_norm = tf.nn.l2_normalize(emb2_tensor, axis=1)
        match_score = tf.reshape(tf.reduce_sum(emb1_norm * emb2_norm, axis=1), [1])

        # 8. Risk Scorer (Action 9 expects [1, 6])
        dummy = tf.constant([0.9], dtype=tf.float32)
        risk_input = tf.stack([doc_conf[0], tamper_score[0], liveness_score[0], match_score[0], dummy[0], dummy[0]], axis=0)
        risk_input = tf.expand_dims(risk_input, 0)
        risk_out = self.risk_scorer.signatures['serving_default'](scores=risk_input)
        final_risk = list(risk_out.values())[0]

        return {
            'final_risk_score': final_risk,
            'doc_class_probs': doc_class_tensor
        }

def main():
    print("Loading component SavedModels...")
    try:
        m2 = tf.saved_model.load("models/saved_model/action_2")
        m3 = tf.saved_model.load("models/action_3/saved_model")
        m5 = tf.saved_model.load("models/saved_model/action_5")
        m6 = tf.saved_model.load("models/saved_model/action_6")
        m7 = tf.saved_model.load("models/saved_model/action_7")
        m8 = tf.saved_model.load("models/saved_model/action_8")
        m9 = tf.saved_model.load("models/saved_model/action_9")
        print("All models loaded successfully!")
    except Exception as e:
        print("Error loading models:", e)
        return

    print("Building Unified Pipeline...")
    pipeline = KYCPipeline(m2, m3, m5, m6, m7, m8, m9)
    
    out_dir = "models/unified_pipeline_savedmodel"
    os.makedirs(out_dir, exist_ok=True)
    
    print("Saving monolithic graph...")
    tf.saved_model.save(pipeline, out_dir, signatures={'serving_default': pipeline.__call__})
    print(f"Monolithic pipeline saved to {out_dir}")

    print("Converting to TFLite (INT8)...")
    converter = tf.lite.TFLiteConverter.from_saved_model(out_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Use dummy representative dataset for quantization (scale to 0-255 since we now expect [0, 255])
    def representative_dataset():
        for _ in range(5):
            yield [
                (np.random.rand(1, 1080, 1920, 3) * 255).astype(np.float32), 
                (np.random.rand(1, 224, 224, 3) * 255).astype(np.float32)
            ]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    
    tflite_model = converter.convert()
    with open("models/kyc_monolithic_pipeline.tflite", "wb") as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / 1e6
    print(f"Success! Pipeline converted to TFLite: {size_mb:.2f}MB")

if __name__ == "__main__":
    main()
