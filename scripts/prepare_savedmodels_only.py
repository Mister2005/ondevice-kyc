import os
import subprocess

def main():
    print("Generating SavedModels from existing ONNX files...")
    
    models = {
        'action_2': 'models/onnx/action_2_doc_detector.onnx',
        'action_5': 'models/onnx/action_5_tamper_detector.onnx',
        'action_7': 'models/onnx/action_7_liveness.onnx',
        'action_8': 'models/action_8/mobilefacenet.onnx',
        'action_9': 'models/action_9/risk_scorer.onnx',
    }
    
    for name, onnx_path in models.items():
        out_dir = f"models/saved_model/{name}"
        if os.path.exists(out_dir):
            import shutil
            shutil.rmtree(out_dir)
            
        print(f"Converting {onnx_path} to {out_dir}...")
        cmd = ['python', '-m', 'onnx2tf', '-i', onnx_path, '-o', out_dir, '-b', '1']
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Failed for {name}: {res.stderr}")
        else:
            print(f"Success for {name}!")

if __name__ == "__main__":
    main()
