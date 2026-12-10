#!/usr/bin/env python3
"""Segment WAV recordings via Whisper word timestamps, run MFA alignment, and summarize realized phones."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from audio_processing_utils import inspect_textgrid
from audit_audio import normalize_words


PHONE_INVENTORY = [
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
    "OW", "OY", "UH", "UW",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N",
    "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
]

EXTRA_DICT_ENTRIES = [
    "overemphasizes\tOW2 V ER0 EH1 M F AH0 S AY2 Z AH0 Z",
    "overemphasizes\tOW2 V ER0 EH1 M F AH0 S AY2 Z IH0 Z",
    "auditorium's\tAA2 D AH0 T AO1 R IY0 AH0 M Z",
    "auditorium's\tAO2 D AH0 T AO1 R IY0 AH0 M Z",
    "beeps\tB IY1 P S",
    "annunciates\tAH0 N AH1 N S IY0 EY2 T S",
    "perillous\tP EH1 R AH0 L AH0 S",
    "improv\tIH1 M P R AA2 V",
    "sheeks\tSH IY1 K S",
    "shikes\tSH AY1 K S",
    "shicks\tSH IH1 K S",
    "pipper\tP IH1 P ER0",
    "companiable\tK AH0 M P AE1 N Y AH0 B AH0 L",
    "compassionable\tK AH0 M P AE1 SH AH0 N AH0 B AH0 L",
    "companyable\tK AH1 M P AH0 N IY0 AH0 B AH0 L",
    "metronomy\tM AH0 T R AA1 N AH0 M IY0",
]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_textgrid_phones(tg_path: Path) -> tuple[list[str], float]:
    result = inspect_textgrid(tg_path)
    return result["phones"], result["duration"]


def collect_alignments(directory: Path, expected: dict, filename: str):
    statuses, results = [], []
    for chunk_id, duration in expected.items():
        result = inspect_textgrid(directory / f"{chunk_id}.TextGrid", duration)
        statuses.append({"filename": filename, "chunk_id": chunk_id, "status": result["status"]})
        if result["status"] == "aligned":
            results.append(result)
    return statuses, results


def main() -> None:
    import numpy as np
    import soundfile as sf
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcripts", default="outputs/audio_audit/asr_transcripts.jsonl")
    parser.add_argument("--wav-dir", default="tmp/audio_wav")
    parser.add_argument("--mfa-in", default="tmp/mfa_corpus_in")
    parser.add_argument("--mfa-out", default="tmp/mfa_corpus_out")
    parser.add_argument("--mfa-bin", default="/home/lab2208/anaconda3/envs/mfa_env/bin/mfa")
    parser.add_argument("--dict-path", default="/home/lab2208/Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict")
    parser.add_argument("--acoustic-path", default="/home/lab2208/Documents/MFA/pretrained_models/acoustic/english_us_arpa.zip")
    parser.add_argument("--phone-counts", default="outputs/data/phone_counts_and_contexts.csv")
    parser.add_argument("--output-dir", default="outputs/audio_audit")
    parser.add_argument("--jobs", type=int, default=20)
    args = parser.parse_args()

    wav_dir = Path(args.wav_dir)
    mfa_in = Path(args.mfa_in)
    mfa_out = Path(args.mfa_out)
    out_dir = Path(args.output_dir)
    shutil.rmtree(mfa_in, ignore_errors=True)
    shutil.rmtree(mfa_out, ignore_errors=True)
    mfa_in.mkdir(parents=True, exist_ok=True)
    mfa_out.mkdir(parents=True, exist_ok=True)

    aug_dict = Path("tmp/english_us_arpa_spead.dict")
    base_dict_text = Path(args.dict_path).read_text(encoding="utf-8")
    aug_dict.write_text(base_dict_text.rstrip() + "\n" + "\n".join(EXTRA_DICT_ENTRIES) + "\n", encoding="utf-8")

    records = [json.loads(line) for line in Path(args.transcripts).open(encoding="utf-8")]
    file_meta = {}
    total_chunks = 0
    expected_chunks = {}
    for rec in records:
        stem = Path(rec["filename"]).stem
        words = rec.get("words", [])
        if not words:
            file_meta[stem] = {
                "filename": rec["filename"],
                "subject_id": rec["subject_id"],
                "script_type": rec["script_type"],
                "variant_tag": rec["variant_tag"],
                "chunks_submitted": 0,
            }
            continue
        wav_path = wav_dir / f"{stem}.wav"
        audio, sr = sf.read(wav_path)
        chunks = []
        cur = []
        for w in words:
            if cur and ((w["start"] - cur[-1]["end"] > 0.6) or (w["end"] - cur[0]["start"] > 15.0)):
                chunks.append(cur)
                cur = []
            cur.append(w)
        if cur:
            chunks.append(cur)

        spk_dir = mfa_in / stem
        spk_dir.mkdir(parents=True, exist_ok=True)
        kept = 0
        for idx, ch in enumerate(chunks):
            txt = " ".join(normalize_words(" ".join(x["word"] for x in ch)))
            if not txt:
                continue
            s_idx = max(0, int((ch[0]["start"] - 0.15) * sr))
            e_idx = min(len(audio), int((ch[-1]["end"] + 0.15) * sr))
            if e_idx - s_idx < int(0.1 * sr):
                continue
            sf.write(spk_dir / f"utt_{idx:04d}.wav", audio[s_idx:e_idx], sr, subtype="PCM_16")
            (spk_dir / f"utt_{idx:04d}.lab").write_text(txt + "\n", encoding="utf-8")
            expected_chunks.setdefault(stem, {})[f"utt_{idx:04d}"] = (e_idx - s_idx) / sr
            kept += 1
            total_chunks += 1

        file_meta[stem] = {
            "filename": rec["filename"],
            "subject_id": rec["subject_id"],
            "script_type": rec["script_type"],
            "variant_tag": rec["variant_tag"],
            "chunks_submitted": kept,
        }

    print(f"Prepared {total_chunks} utterance chunks across {sum(1 for m in file_meta.values() if m['chunks_submitted'] > 0)} files", flush=True)

    cmd = [
        args.mfa_bin,
        "align",
        str(mfa_in),
        str(aug_dict),
        args.acoustic_path,
        str(mfa_out),
        "-j",
        str(args.jobs),
        "--clean",
        "--output_format",
        "long_textgrid",
    ]
    subprocess.run(cmd, check=True)

    per_file_rows = []
    df_file_counters = []
    lp_file_counters = []
    total_aligned_chunks = 0
    total_spn = 0
    total_realized_phones = 0
    chunk_statuses = []

    for stem, meta in sorted(file_meta.items()):
        spk_out = mfa_out / stem
        statuses, results = collect_alignments(spk_out, expected_chunks.get(stem, {}), meta["filename"])
        chunk_statuses.extend(statuses)
        counts = Counter()
        aligned_dur = 0.0
        for result in results:
            ph_list, dur = result["phones"], result["duration"]
            aligned_dur += dur
            for ph in ph_list:
                counts[ph] += 1

        total_aligned_chunks += len(results)
        spn_cnt = counts.get("spn", 0)
        arpabet_total = sum(counts.get(p, 0) for p in PHONE_INVENTORY)
        total_spn += spn_cnt
        total_realized_phones += arpabet_total

        row = {
            **meta,
            "chunks_aligned": len(results),
            "alignment_rate_pct": round(100.0 * len(results) / max(meta["chunks_submitted"], 1), 2) if meta["chunks_submitted"] else 0.0,
            "aligned_phone_dur_sec": round(aligned_dur, 2),
            "total_arpabet_phones": arpabet_total,
            "spn_oov_phones": spn_cnt,
            "observed_inventory_39": sum(1 for p in PHONE_INVENTORY if counts.get(p, 0) > 0),
        }
        for p in PHONE_INVENTORY:
            row[p] = counts.get(p, 0)
        per_file_rows.append(row)

        # Single-file full readings (exclude split fragments and silent files) for distribution comparison.
        if meta["chunks_submitted"] > 0 and len(results) > 0:
            if meta["script_type"] == "df_script" and "_1" not in stem and "_2" not in stem and "_extra" not in stem and arpabet_total >= 1500:
                df_file_counters.append(counts)
            elif meta["script_type"] == "LP_script" and "LP1_LP2" not in stem and arpabet_total >= 1000 and arpabet_total <= 3000:
                lp_file_counters.append(counts)

    write_csv(out_dir / "mfa_phone_counts_per_file.csv", list(per_file_rows[0]), per_file_rows)

    with Path(args.phone_counts).open(newline="", encoding="utf-8") as handle:
        intended_by_phone = {r["phone"]: r for r in csv.DictReader(handle)}

    comp_rows = []
    for p in PHONE_INVENTORY:
        df_vals = [c.get(p, 0) for c in df_file_counters]
        lp_vals = [c.get(p, 0) for c in lp_file_counters]
        df_can = int(intended_by_phone[p]["df_count"])
        lp_can = int(intended_by_phone[p]["lp_count"])
        df_mean = float(np.mean(df_vals)) if df_vals else 0.0
        lp_mean = float(np.mean(lp_vals)) if lp_vals else 0.0
        comp_rows.append(
            {
                "phone": p,
                "broad_class": intended_by_phone[p]["broad_class"],
                "df_intended_canonical": df_can,
                "df_mfa_mean_realized": round(df_mean, 2),
                "df_mfa_median_realized": round(float(np.median(df_vals)), 2) if df_vals else 0.0,
                "df_mfa_min_realized": min(df_vals) if df_vals else 0,
                "df_mfa_max_realized": max(df_vals) if df_vals else 0,
                "df_realized_minus_intended": round(df_mean - df_can, 2),
                "df_realized_to_intended_ratio": round(df_mean / df_can, 3) if df_can else 0.0,
                "lp_intended_canonical": lp_can,
                "lp_mfa_mean_realized": round(lp_mean, 2),
                "lp_mfa_median_realized": round(float(np.median(lp_vals)), 2) if lp_vals else 0.0,
                "lp_mfa_min_realized": min(lp_vals) if lp_vals else 0,
                "lp_mfa_max_realized": max(lp_vals) if lp_vals else 0,
                "lp_realized_minus_intended": round(lp_mean - lp_can, 2),
            }
        )
    write_csv(out_dir / "mfa_vs_intended_phone_comparison.csv", list(comp_rows[0]), comp_rows)

    write_csv(out_dir / "mfa_chunk_status.csv", ["filename", "chunk_id", "status"], chunk_statuses)

    summary = {
        "chunk_status_counts": dict(Counter(row["status"] for row in chunk_statuses)),
        "aligner": "Montreal Forced Aligner 3.3.9 (english_us_arpa acoustic + augmented english_us_arpa.dict)",
        "total_chunks_submitted": total_chunks,
        "total_chunks_aligned": total_aligned_chunks,
        "chunk_alignment_rate_pct": round(100.0 * total_aligned_chunks / max(total_chunks, 1), 2),
        "total_arpabet_phones_aligned": total_realized_phones,
        "total_spn_oov_intervals": total_spn,
        "spn_rate_pct": round(100.0 * total_spn / max(total_realized_phones + total_spn, 1), 3),
        "df_complete_readings_in_mfa_mean": len(df_file_counters),
        "lp_single_readings_in_mfa_mean": len(lp_file_counters),
    }
    (out_dir / "mfa_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
