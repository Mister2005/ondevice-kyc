# On-Device KYC Production Bundle

This folder contains the production-ready monolithic TensorFlow Lite model for On-Device KYC, complete with metadata, labels, and example files.

## Directory Structure
- `model/`: Contains the optimized, INT8 quantized `kyc_monolithic_pipeline.tflite` model.
- `metadata/`: Contains `config.json` (input/output signatures) and `model_card.md`.
- `labels/`: Contains the text map of document classes.
- `examples/`: Contains sample images used to test the model.

## Loading into Google Edge Gallery (Step-by-Step)

The Google Edge Gallery app allows you to rapidly test and benchmark `.tflite` models directly on your device without writing custom Android apps.

### Step 1: Transfer the Bundle to your Device
1. Connect your Android device to your computer via USB (ensure USB Debugging / File Transfer is enabled).
2. Copy the `kyc_monolithic_pipeline.tflite` file from the `model/` directory to your phone's `Downloads` folder.
3. (Optional) Copy the images from the `examples/` directory to the phone.

### Step 2: Open Google Edge Gallery
1. Open the **Google Edge Gallery** app on your Android device.
2. Navigate to the **"Custom Model"** or **"Playground"** tab at the bottom.

### Step 3: Load the Model
1. Tap on the **"+"** or **"Import Model"** button.
2. Select **"From Device Storage"**.
3. Use the file picker to navigate to your `Downloads` folder and select `kyc_monolithic_pipeline.tflite`.

### Step 4: Configure the Inputs
*Because this is a multi-input monolithic model, the standard image classifier template might not work perfectly out of the box without defining the inputs.*
1. When prompted for Model Type, look for an option like **"Custom Pipeline"** or **"Multi-Input"**.
2. If asked to map inputs:
   - Map Input 0 (`document_image`) to: **Image Picker / Camera (1080x1920)**
   - Map Input 1 (`selfie_image`) to: **Image Picker / Camera (224x224)**
3. (Optional) If it asks for a labels file, browse and attach `labels/doc_classes.txt`.

### Step 5: Enable Select TF Ops (Crucial!)
1. In the model settings inside Edge Gallery, look for **Advanced Settings** or **Delegates**.
2. **CRITICAL:** Ensure that **"Enable Select TF Ops"** (or Flex Delegate) is turned **ON**. This is required because our monolithic model uses `tf.image.crop_and_resize` internally.
3. Set Threads to 4 for optimal performance.

### Step 6: Test and Benchmark
1. Tap **Run** or **Benchmark**.
2. You can upload the `sample_selfie.jpg` (from the examples folder) and a sample document image.
3. View the latency, RAM usage, and output arrays:
   - Output 0: `final_risk_score` (PASS, REVIEW, FAIL)
   - Output 1: `doc_class_probs` (AADHAAR, PASSPORT, etc.)
