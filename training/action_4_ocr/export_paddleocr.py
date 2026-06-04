"""
Action 4 — OCR Engine: PaddleOCR Export Script
================================================
Downloads and prepares PaddleOCR PP-OCRv4 mobile models.

Usage:
    python export_paddleocr.py --output_dir models/action_4
"""

import os
import argparse
import json
from ocr_engine import export_paddleocr


def main():
    parser = argparse.ArgumentParser(description="Export PaddleOCR for mobile")
    parser.add_argument('--output_dir', type=str, default='models/action_4')
    args = parser.parse_args()
    
    export_paddleocr(args.output_dir)
    print("[DONE] OCR export config created. See ocr_engine.py for details.")


if __name__ == "__main__":
    main()
