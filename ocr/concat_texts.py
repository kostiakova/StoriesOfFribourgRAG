#!/usr/bin/env python3
"""
Concatenate OCR text files with '---' separators.
Reads from data/raw_text/, writes to data/combined.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from shared.config import RAW_TEXT_DIR

def main():
    output_file = Path(__file__).parent.parent / 'data' / 'combined.txt'

    txt_files = sorted(RAW_TEXT_DIR.glob('*.txt'),
                       key=lambda x: int(x.stem.split('_')[1]) if '_' in x.stem else 0)

    if not txt_files:
        print(f"No .txt files found in {RAW_TEXT_DIR}")
        sys.exit(1)

    with open(output_file, 'w', encoding='utf-8') as outfile:
        for i, file in enumerate(txt_files):
            with open(file, 'r', encoding='utf-8') as infile:
                content = infile.read().strip()
                if content:
                    outfile.write(content)
                    if i < len(txt_files) - 1:
                        outfile.write('\n---\n')

    print(f"Combined {len(txt_files)} files into {output_file}")

if __name__ == '__main__':
    main()