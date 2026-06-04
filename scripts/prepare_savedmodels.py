import os
import sys
import subprocess
import tensorflow as tf

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def generate_savedmodel_from_onnx(onnx_path, out_dir):
    print(f"Generating SavedModel from {onnx_path} to {out_dir}...")
    if not os.path.exists(onnx_path):
        print(f"Error: {onnx_path} not found.")
        return False
    # Use onnx2tf to convert to SavedModel
    cmd = ['python', '-m', 'onnx2tf', '-i', onnx_path, '-o', out_dir, '-b', '1']
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Failed to convert {onnx_path}:\n{res.stderr}")
        return False
    return True

def convert_keras_to_savedmodel(keras_path, out_dir):
    print(f"Converting Keras model {keras_path} to SavedModel...")
    # It's already a saved model actually, we can just return the path
    return True

def main():
    print("Building Monolithic Pipeline SavedModels...")
    
    # 1. Ensure ONNX for Action 2 (PyTorch -> ONNX)
    print("Exporting Action 2 to ONNX...")
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from training.action_2_doc_detector.model import SimplifiedDocDetector
    import torch
    model2 = SimplifiedDocDetector()
    checkpoint2 = torch.load("models/action_2/best_model.pt", map_location='cpu', weights_only=False)
    model2.load_state_dict(checkpoint2['model_state_dict'] if 'model_state_dict' in checkpoint2 else checkpoint2)
    model2.eval()
    torch.onnx.export(model2, torch.randn(1, 3, 480, 640), "models/onnx/action_2.onnx", opset_version=13)
    generate_savedmodel_from_onnx("models/onnx/action_2.onnx", "models/saved_model/action_2")

    # Action 3 (Keras SavedModel) - already at models/action_3/saved_model
    
    # Action 5
    print("Exporting Action 5 to ONNX...")
    from training.action_5_tamper.train import TamperDetector
    model5 = TamperDetector()
    checkpoint5 = torch.load("models/action_5/best_model.pt", map_location='cpu', weights_only=False)
    model5.load_state_dict(checkpoint5['model_state_dict'] if 'model_state_dict' in checkpoint5 else checkpoint5)
    model5.eval()
    torch.onnx.export(model5, torch.randn(1, 3, 224, 224), "models/onnx/action_5.onnx", opset_version=13)
    generate_savedmodel_from_onnx("models/onnx/action_5.onnx", "models/saved_model/action_5")

    # Action 7
    print("Exporting Action 7 to ONNX...")
    from training.action_7_liveness.train import LivenessClassifier
    model7 = LivenessClassifier()
    checkpoint7 = torch.load("models/action_7/best_model.pt", map_location='cpu', weights_only=False)
    model7.load_state_dict(checkpoint7['model_state_dict'] if 'model_state_dict' in checkpoint7 else checkpoint7)
    model7.eval()
    torch.onnx.export(model7, torch.randn(1, 3, 224, 224), "models/onnx/action_7.onnx", opset_version=13)
    generate_savedmodel_from_onnx("models/onnx/action_7.onnx", "models/saved_model/action_7")
    
    # Action 8
    generate_savedmodel_from_onnx("models/action_8/mobilefacenet.onnx", "models/saved_model/action_8")
    
    # Action 9
    generate_savedmodel_from_onnx("models/action_9/risk_scorer.onnx", "models/saved_model/action_9")

    print("All component SavedModels generated!")

if __name__ == "__main__":
    main()
