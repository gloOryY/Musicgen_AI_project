"""
prepare_dataset.py
──────────────────
Converts raw audio files + captions.csv into a clean manifest.jsonl
suitable for MusicGen fine-tuning.

Usage:
    python scripts/prepare_dataset.py

Input layout:
    dataset/raw/        ← your original audio files (.wav/.mp3/.flac/.ogg)
    dataset/captions.csv ← filename,description pairs (see create_captions_template.py)

Output:
    dataset/prepared/   ← normalised 32 kHz mono WAV files
    dataset/manifest.jsonl ← {"audio": "...", "description": "..."} per line
"""

import csv
import json
from pathlib import Path

import torch
import torchaudio

TARGET_SR = 32_000
MAX_SECONDS = 30
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}


def load_captions(captions_csv: Path) -> dict[str, str]:
    captions: dict[str, str] = {}
    with captions_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            desc = row.get("description", "").strip()
            if desc:  # skip rows without a caption
                captions[row["filename"]] = desc
    return captions


def normalize_audio(waveform: torch.Tensor) -> torch.Tensor:
    """Downmix to mono and peak-normalise to 0.95."""
    if waveform.ndim == 2 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    peak = waveform.abs().max().item()
    if peak > 1e-8:
        waveform = waveform / peak * 0.95
    return waveform


def trim_or_pad(waveform: torch.Tensor, sample_rate: int, max_seconds: int) -> torch.Tensor:
    target_samples = sample_rate * max_seconds
    length = waveform.shape[-1]
    if length > target_samples:
        waveform = waveform[..., :target_samples]
    elif length < target_samples:
        waveform = torch.nn.functional.pad(waveform, (0, target_samples - length))
    return waveform


def main() -> None:
    raw_dir = Path("dataset/raw")
    prepared_dir = Path("dataset/prepared")
    captions_csv = Path("dataset/captions.csv")
    manifest_path = Path("dataset/manifest.jsonl")

    if not raw_dir.exists():
        print(f"ERROR: {raw_dir} does not exist. Create it and add audio files.")
        return

    if not captions_csv.exists():
        print(f"ERROR: {captions_csv} not found. Run scripts/create_captions_template.py first.")
        return

    prepared_dir.mkdir(parents=True, exist_ok=True)
    captions = load_captions(captions_csv)

    if not captions:
        print("WARNING: captions.csv has no filled descriptions. Please fill in the 'description' column.")
        return

    manifest_rows = []
    skipped = []

    for audio_file in sorted(raw_dir.glob("*")):
        if audio_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if audio_file.name not in captions:
            skipped.append(audio_file.name)
            continue

        try:
            waveform, sample_rate = torchaudio.load(str(audio_file))
        except Exception as e:
            print(f"  SKIP {audio_file.name}: could not load — {e}")
            continue

        if sample_rate != TARGET_SR:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=TARGET_SR)
            waveform = resampler(waveform)

        waveform = normalize_audio(waveform)
        waveform = trim_or_pad(waveform, TARGET_SR, MAX_SECONDS)

        out_path = prepared_dir / f"{audio_file.stem}.wav"
        torchaudio.save(str(out_path), waveform, TARGET_SR)

        manifest_rows.append({
            "audio": str(out_path.resolve()),
            "description": captions[audio_file.name],
        })
        print(f"  OK  {audio_file.name} → {out_path.name}")

    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n✓ Prepared {len(manifest_rows)} files → {manifest_path}")
    if skipped:
        print(f"  Skipped (no caption): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
