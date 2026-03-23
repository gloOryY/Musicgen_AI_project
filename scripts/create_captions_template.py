"""
create_captions_template.py
───────────────────────────
Scans dataset/raw/ and writes an empty captions.csv template.
Open the CSV in any spreadsheet editor and fill the 'description' column.

Usage:
    python scripts/create_captions_template.py
"""

import csv
from pathlib import Path

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}


def main() -> None:
    raw_dir = Path("dataset/raw")
    output_csv = Path("dataset/captions.csv")

    if not raw_dir.exists():
        print(f"ERROR: {raw_dir} does not exist. Create it and add audio files first.")
        return

    rows = []
    for audio_file in sorted(raw_dir.glob("*")):
        if audio_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rows.append({"filename": audio_file.name, "description": ""})

    if not rows:
        print(f"No audio files found in {raw_dir}. Add .wav/.mp3/.flac/.ogg files and rerun.")
        return

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "description"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✓ Template written to {output_csv} ({len(rows)} rows)")
    print("  Open the file and fill in the 'description' column for each track.")
    print("  Example descriptions:")
    print('    "lo-fi hip hop, vinyl crackle, mellow piano, 70 bpm, relaxing"')
    print('    "dark techno, 140 bpm, acid bassline, industrial drums, no vocals"')
    print('    "cinematic orchestral, epic strings, choir, trailer music"')


if __name__ == "__main__":
    main()
