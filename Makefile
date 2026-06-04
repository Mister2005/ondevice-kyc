# ============================================================================
# On-Device KYC Action Model — Makefile
# ============================================================================
# Usage: make help
# ============================================================================

PYTHON = python
DATA_DIR = data
MODEL_DIR = models
EVAL_DIR = evaluation/results

.PHONY: help setup download-data generate-forgeries train-all convert-all evaluate benchmark clean

help:  ## Show all available targets
	@echo "============================================================================"
	@echo " On-Device KYC Action Model — Build Targets"
	@echo "============================================================================"
	@echo ""
	@echo "  setup              Create venv and install dependencies"
	@echo "  download-data      Download all training datasets"
	@echo "  generate-forgeries Generate synthetic tamper training data"
	@echo "  train-all          Train all 9 action models"
	@echo "  train-action-N     Train a specific action (e.g., train-action-2)"
	@echo "  convert-all        Convert all models to TFLite"
	@echo "  evaluate           Run evaluation and produce report"
	@echo "  benchmark          Benchmark per-action latency"
	@echo "  test               Run all Python tests"
	@echo "  clean              Remove generated models and caches"
	@echo ""

setup:  ## Create venv and install dependencies
	@echo "[SETUP] Creating virtual environment..."
	$(PYTHON) -m venv venv
	@echo "[SETUP] Installing dependencies..."
	venv/Scripts/pip install -r requirements.txt
	@echo "[SETUP] Done."

download-data:  ## Download all training datasets
	@echo "[DATA] Downloading datasets..."
	$(PYTHON) scripts/download_data.py
	@echo "[DATA] Done."

generate-forgeries:  ## Generate synthetic tamper data
	@echo "[FORGERY] Generating synthetic forgeries..."
	$(PYTHON) scripts/generate_forgeries.py --src $(DATA_DIR)/midv500 --out $(DATA_DIR)/tamper/synthetic --count 1000
	@echo "[FORGERY] Done."

# ===== Individual Action Training =====

train-action-1:  ## Action 1: Quality Gate (heuristics — no ML training)
	@echo "[TRAIN] Action 1: Quality Gate — no ML training needed (heuristics only)"

train-action-2:  ## Action 2: Document Detector
	@echo "[TRAIN] Action 2: Document Detector — SSD+MobileNetV3..."
	$(PYTHON) training/action_2_doc_detector/train.py --data_dir $(DATA_DIR)/midv500 --output_dir $(MODEL_DIR)/action_2 --epochs 50 --batch_size 32

train-action-3:  ## Action 3: Document Classifier
	@echo "[TRAIN] Action 3: Document Classifier — EfficientNet-Lite0..."
	$(PYTHON) training/action_3_doc_classifier/train.py --data_dir $(DATA_DIR)/midv500 --output_dir $(MODEL_DIR)/action_3 --phase1_epochs 15 --phase2_epochs 15

train-action-4:  ## Action 4: OCR Engine (export PaddleOCR)
	@echo "[TRAIN] Action 4: OCR Engine — Exporting PaddleOCR..."
	$(PYTHON) training/action_4_ocr/export_paddleocr.py --output_dir $(MODEL_DIR)/action_4

train-action-5:  ## Action 5: Tamper Detector
	@echo "[TRAIN] Action 5: Tamper Detector — EfficientNet dual-head..."
	$(PYTHON) training/action_5_tamper/train.py --data_dir $(DATA_DIR)/tamper --output_dir $(MODEL_DIR)/action_5 --epochs 40

train-action-6:  ## Action 6: Face Detector (pre-trained — download only)
	@echo "[TRAIN] Action 6: Face Detector — downloading BlazeFace..."
	$(PYTHON) training/action_6_face_detector/download_blazeface.py --output_dir $(MODEL_DIR)/action_6

train-action-7:  ## Action 7: Liveness Check
	@echo "[TRAIN] Action 7: Liveness Check — MobileNetV2..."
	$(PYTHON) training/action_7_liveness/train.py --data_dir $(DATA_DIR)/lcc_fasd --output_dir $(MODEL_DIR)/action_7 --epochs 30

train-action-8:  ## Action 8: Face Match (pre-trained — download + convert only)
	@echo "[TRAIN] Action 8: Face Match — downloading MobileFaceNet..."
	$(PYTHON) training/action_8_face_match/download_and_convert.py --output_dir $(MODEL_DIR)/action_8

train-action-9:  ## Action 9: Risk Scorer
	@echo "[TRAIN] Action 9: Risk Scorer — MLP..."
	$(PYTHON) training/action_9_risk_scorer/train.py --output_dir $(MODEL_DIR)/action_9

train-all: train-action-1 train-action-2 train-action-3 train-action-4 train-action-5 train-action-6 train-action-7 train-action-8 train-action-9  ## Train all models
	@echo "[TRAIN] All actions trained."

# ===== Conversion & Evaluation =====

convert-all:  ## Convert all models to TFLite
	@echo "[CONVERT] Converting all models to TFLite..."
	$(PYTHON) scripts/convert_all.py
	@echo "[CONVERT] Done."

evaluate:  ## Run evaluation and produce evaluation_report.md
	@echo "[EVAL] Running evaluation..."
	$(PYTHON) scripts/evaluate.py --output $(EVAL_DIR)/evaluation_report.md
	@echo "[EVAL] Report saved to $(EVAL_DIR)/evaluation_report.md"

benchmark:  ## Benchmark per-action latency
	@echo "[BENCH] Running benchmark..."
	$(PYTHON) scripts/benchmark.py --output $(EVAL_DIR)/benchmark_report.md
	@echo "[BENCH] Report saved to $(EVAL_DIR)/benchmark_report.md"

test:  ## Run all Python tests
	@echo "[TEST] Running tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short
	@echo "[TEST] Done."

clean:  ## Remove generated models and caches
	@echo "[CLEAN] Removing generated files..."
	rm -rf $(MODEL_DIR)/onnx/*
	rm -rf $(MODEL_DIR)/saved_model/*
	rm -rf __pycache__ **/__pycache__
	rm -rf .pytest_cache
	@echo "[CLEAN] Done."
