"""Action 8 download wrapper — usage: python download_and_convert.py --output_dir models/action_8"""
import argparse
from face_match import download_and_convert

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='models/action_8')
    args = parser.parse_args()
    download_and_convert(args.output_dir)

if __name__ == "__main__":
    main()
