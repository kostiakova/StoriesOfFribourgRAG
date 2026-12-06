#!/usr/bin/env python3
"""
Split combined.txt by '---' separators into chapter files.
Reads from data/combined.txt, writes to data/chapters/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.config import COMBINED_TEXT, CHAPTERS_DIR

def main():
    input_file = COMBINED_TEXT
    output_dir = CHAPTERS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        print(f"Input file not found: {input_file}")
        sys.exit(1)

    lines = input_file.read_text(encoding="utf-8").splitlines()

    sections: list[str] = []
    cur_file = 1

    for line in lines:
        if "---" not in line:
            sections.append(line + "\n")
        if "---" in line:
            out_file = output_dir / f"Text_{cur_file}.txt"
            out_file.write_text("".join(sections), encoding="utf-8")
            print(f"Created {out_file}")
            sections = []
            cur_file += 1

    # Write last section if any
    if sections:
        out_file = output_dir / f"Text_{cur_file}.txt"
        out_file.write_text("".join(sections), encoding="utf-8")
        print(f"Created {out_file}")

    print(f"Split into {cur_file - 1} chapters in {output_dir}")

if __name__ == '__main__':
    main()