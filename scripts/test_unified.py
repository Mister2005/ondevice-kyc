import tensorflow as tf

print("TensorFlow version:", tf.__version__)

try:
    print("Loading action 2...")
    model2 = tf.saved_model.load("models/tflite/lite/action_2_doc_detector.tflite_savedmodel")
    print("Loading action 3...")
    model3 = tf.saved_model.load("models/tflite/lite/action_3_doc_classifier.tflite_savedmodel")
    
    class UnifiedModel(tf.Module):
        def __init__(self, m2, m3):
            super().__init__()
            self.m2 = m2
            self.m3 = m3
            
        @tf.function(input_signature=[tf.TensorSpec([1, 3, 320, 320], tf.float32)])
        def detect(self, x):
            return self.m2(x)
            
        @tf.function(input_signature=[tf.TensorSpec([1, 3, 224, 224], tf.float32)])
        def classify(self, x):
            return self.m3(x)
            
    print("Saving unified model...")
    unified = UnifiedModel(model2, model3)
    tf.saved_model.save(
        unified, 
        "models/unified_test", 
        signatures={
            'detect': unified.detect,
            'classify': unified.classify
        }
    )
    
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_saved_model("models/unified_test")
    tflite_model = converter.convert()
    with open("models/unified_test.tflite", "wb") as f:
        f.write(tflite_model)
    print("Success! TFLite saved.")
except Exception as e:
    print("Error:", e)
