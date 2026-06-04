"""
Action 6 — Face Detector: BlazeFace Download Script
=====================================================
Usage: python download_blazeface.py --output_dir models/action_6
"""

import argparse
from face_detector import download_blazeface

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='models/action_6')
    args = parser.parse_args()
    download_blazeface(args.output_dir)

if __name__ == "__main__":
    main()
