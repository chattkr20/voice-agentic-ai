from __future__ import annotations

import argparse
import json
from pathlib import Path

import whisper
from tqdm import tqdm


def find_audio_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.flac"))


def load_ground_truth_map(root: Path) -> dict[str, str]:
    gt: dict[str, str] = {}
    for trans_file in root.rglob("*.trans.txt"):
        for line in trans_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            utt_id, text = line.split(" ", 1)
            gt[utt_id] = text
    return gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--model", type=str, default="base")
    ap.add_argument("--language", type=str, default="en")
    ap.add_argument("--out_jsonl", type=str, default="whisper_out.jsonl")
    ap.add_argument("--compare_gt", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    audio_files = find_audio_files(data_root)

    print(f"Found {len(audio_files)} audio files")

    gt_map = load_ground_truth_map(data_root) if args.compare_gt else {}

    model = whisper.load_model(args.model)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for audio_path in tqdm(audio_files):
            utt_id = audio_path.stem

            result = model.transcribe(
                str(audio_path),
                language=args.language,
                task="transcribe",
                fp16=False,
                verbose=False,
            )

            record = {
                "utt_id": utt_id,
                "audio_path": str(audio_path),
                "whisper_text": result["text"].strip(),
            }

            if args.compare_gt:
                record["ground_truth"] = gt_map.get(utt_id)

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("Finished transcription!")


if __name__ == "__main__":
    main()