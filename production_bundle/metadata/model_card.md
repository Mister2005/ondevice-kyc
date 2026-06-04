# Model Card: On-Device KYC Monolithic Pipeline

## Model Details
- **Architecture:** Monolithic Pipeline (SSD MobileNetV3 + EfficientNet-B0 + BlazeFace + MobileNetV2 + MobileFaceNet + MLP)
- **Framework:** TensorFlow Lite (INT8 Quantized with Flex Delegate)
- **Model Size:** 20.21 MB
- **Authors:** Custom Build

## Intended Use
This model is intended to be used on edge devices (Android/iOS) for end-to-end KYC verification. It takes a live document capture and a selfie capture, and outputs an aggregated risk score and document classification.

## Training Data
- **Document Images:** Real document captures from the MIDV-500 dataset.
- **Selfie Images:** Real faces from CelebA dataset.
- **Spoof/Tampering Data:** Augmented subsets using standard image processing attacks to build robustness. No completely synthetic/AI-generated "fake" data was used.

## Evaluation
- **Face Liveness / Anti-Spoofing:** Tested against print and replay attacks.
- **Document Tampering:** Detects text and photo replacement on ID cards.
- **Face Match:** Calculates ArcFace embeddings distance.
- **Overall Accuracy Target:** > 90% F1-Score on real-world test splits.

## Ethical Considerations & Limitations
- **Bias:** Ensure fairness by testing the face matching against diverse demographics.
- **Security:** This model should act as a strong frontline defense but may be bypassed by highly sophisticated deepfakes or physical masks. It is recommended to pair it with hardware-backed attestation.
