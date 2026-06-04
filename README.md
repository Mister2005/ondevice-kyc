# Monolithic On-Device KYC Pipeline

An enterprise-grade, end-to-end Know Your Customer (KYC) pipeline engineered for deployment on mobile edge devices. By executing all machine learning workloads locally via TensorFlow Lite, this architecture guarantees zero network latency, absolute data privacy (biometric data never leaves the device), and elimination of recurring cloud inference costs.

## System Architecture

The pipeline consolidates three distinct convolutional neural networks into a singular, cohesive `tf.Module` computational graph. 

```mermaid
graph TD
    A[Document Image Input] -->|Float32 Tensor 224x224| D[Document Classifier]
    A -->|Float32 Tensor| C[tf.image.crop_and_resize]
    B[Document Face Bounding Box] --> C
    C -->|Cropped Face 112x112| F[MobileFaceNet Embedder]
    
    E[Selfie Image Input] -->|Float32 Tensor 224x224| G[Liveness Detector]
    E -->|Resize 112x112| F
    
    D -->|Softmax Probabilities| H[Document Class ID]
    G -->|Sigmoid Score| I[Liveness Score]
    F -->|Cosine Similarity| J[Facial Match Score]
```

### Component Specifications

1. **Document Classifier**
   - **Architecture:** `EfficientNetB0`
   - **Function:** Classifies the presented identity document (e.g., Aadhaar, PAN, Passport).
   - **Optimization:** Utilizes a lightweight baseline with aggressive global average pooling to minimize parameter count.

2. **Passive Liveness Detector**
   - **Architecture:** `MobileNetV3-Small`
   - **Objective Function:** Binary Focal Loss (gamma = 2.0, alpha = 0.25).
   - **Function:** Mitigates presentation attacks (e.g., printed photographs, screen replays) by detecting texture artifacts and Moiré patterns. The Focal Loss mechanism prevents the model from being overwhelmed by easily classified legitimate samples during training on highly imbalanced datasets like CelebA-Spoof.

3. **Facial Verification Engine**
   - **Architecture:** `MobileFaceNet` (Optimized MobileNetV2 variant).
   - **Objective Function:** Additive Angular Margin Loss (ArcFace).
   - **Function:** Generates 512-dimensional facial embeddings. ArcFace enforces strict intra-class compactness and inter-class discrepancy, yielding robust 1:1 matching capabilities via Cosine Similarity.

## Pipeline Optimization and Quantization

To meet the strict latency and memory constraints of mobile Application Processors (APs) and Neural Processing Units (NPUs):

* **Internal Graph Cropping:** The computational graph natively handles the localization of the ID face via `tf.image.crop_and_resize`. This eliminates the need for expensive host-level image manipulation in Java or Swift.
* **Full INT8 Quantization:** The compiled graph undergoes post-training quantization. A representative dataset of strictly formatted images calibrates the activation ranges, downcasting internal FP32 computations to 8-bit integers. This reduces the binary footprint by approximately 75% and accelerates execution on ARM architectures while maintaining sub-1% accuracy degradation.
* **Float32 I/O Wrappers:** The input and output tensors are preserved as Float32 to simplify integration for frontend mobile developers, obscuring the internal INT8 quantization scale/zero-point logic.

## Repository Structure

```text
ondevice-kyc/
├── android_app/                      # Native Android App (Kotlin) for TFLite execution
├── data/                             # Data mount point for training corpora
├── training_notebooks/               # Sequential Jupyter notebooks
│   ├── 1_train_doc_pipeline.ipynb    # Document Classifier Training
│   ├── 2_train_liveness_celeba.ipynb # Liveness Detection Training
│   ├── 3_train_face_match_arcface.ipynb # Facial Embedding Training
│   └── 4_export_monolithic_kyc.ipynb # TFLite Assembly and Quantization
├── generate_notebooks.py             # Script to regenerate notebook structure
└── README.md
```

## Setup and Training Guidelines

### Environment Dependencies
- Python 3.10+
- `tensorflow==2.10.1` (Required for native Windows GPU support)
- CUDA Toolkit 11.2 & cuDNN 8.1.0

### Environment Initialization
```bash
conda create -n tf_gpu python=3.10
conda activate tf_gpu

# Install CUDA libraries (Windows)
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0

# Install standard dependencies
pip install tensorflow==2.10.1 jupyter nbformat numpy==1.26.4 opencv-python==4.9.0.80
```

### Execution Flow
1. Stage your datasets within the `data/` directory.
2. Execute notebooks `1` through `3` to train the base weights. The models will dump checkpoint files to `training_notebooks/saved_models/`.
3. Execute notebook `4` to initialize the `tf.Module`, load the `.h5` weights, perform representative dataset calibration, and compile `final_production_kyc.tflite`.

## Android Deployment Interface

The compiled `.tflite` model relies on three input tensors:
1. `document_image`: Float32 `[1, 224, 224, 3]`
2. `selfie_image`: Float32 `[1, 224, 224, 3]`
3. `document_face_bounding_box`: Float32 `[1, 4]` (Normalized coordinates: `[ymin, xmin, ymax, xmax]`)

The client application must utilize a lightweight bounding box detector (e.g., Google MLKit) to localize the face on the document frame and pass these coordinates to the inference engine.

## Path to Enterprise Production

While the architecture and pipeline defined herein are structurally production-ready, the provided training notebooks serve as a baseline implementation. 

For deployment in high-stakes financial environments, organizations must:
1. **Curate Proprietary Datasets:** Replace academic datasets with extensive, demographically diverse data to minimize algorithmic bias and enhance generalization.
2. **Implement Active Liveness:** Augment the passive MobileNetV3 liveness network with active challenge-response tasks (e.g., randomized lip movement) and/or hardware-based 3D depth verification.
3. **Scale Compute Infrastructure:** Train the ArcFace embeddings across distributed GPU clusters for extended epochs to achieve industry-standard True Acceptance Rates (TAR) at low False Acceptance Rates (FAR).
