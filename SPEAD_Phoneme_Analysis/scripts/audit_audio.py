#!/usr/bin/env python3
"""Run VAD, speech-onset verification, Whisper ASR, and missed-word alignment on SPEAD audio."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from audio_processing_utils import expand_numbers, word_opcodes, df_reading_groups


ASR_EQUIVALENTS = {
    "alright": ["all", "right"],
    "allright": ["all", "right"],
    "sheikh's": ["sheik's"],
    "sheikh": ["sheik"],
    "sheikhs": ["sheik's"],
    "shiek's": ["sheik's"],
    "shiek": ["sheik"],
    "lukewarm": ["luke", "warm"],
    "warmups": ["warm", "ups"],
    "warmup": ["warm", "up"],
    "tock": ["tock"],
    "peterpiperpickedapeckofpickledpeppers": [
        "peter", "piper", "picked", "a", "peck", "of", "pickled", "peppers",
    ],
}

# Canonical word-level normalization matching analyze_phonemes.mjs (excluding stutter fragments).
def normalize_words(text: str, strip_stutters: bool = False) -> list[str]:
    t = expand_numbers(text).replace("\u00ad", "").replace("‘", "'").replace("’", "'")
    if strip_stutters:
        t = re.sub(r"\bshi(?:…|\.{3})", " ", t, flags=re.I)
        t = re.sub(r"\bs-(?=\s|[”\"']|$)", " ", t, flags=re.I)
    t = re.sub(r"[–—−-]", " ", t)
    t = re.sub(
        r"PeterPiperpickedapeckofpickledpeppers",
        "Peter Piper picked a peck of pickled peppers",
        t,
        flags=re.I,
    )
    raw = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t)
    out: list[str] = []
    for tok in raw:
        w = tok.lower()
        if w in ASR_EQUIVALENTS:
            out.extend(ASR_EQUIVALENTS[w])
        else:
            out.append(w)
    return out


def parse_filename(name: str) -> dict[str, str]:
    stem = Path(name).stem
    m = re.match(r"^df_sub(\d+)(?:_(.*))?$", stem, flags=re.I)
    if not m:
        return {"subject_id": "", "script_type": "unknown", "variant_tag": stem}
    sub_num = int(m.group(1))
    suffix = m.group(2) or ""
    if "LP" in suffix.upper():
        script_type = "LP_script"
    else:
        script_type = "df_script"
    return {
        "subject_id": str(sub_num),
        "script_type": script_type,
        "variant_tag": suffix or "main",
    }


def probe_audio(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ],
        text=True,
    )
    info = json.loads(raw)
    fmt = info.get("format", {})
    st = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {
        "duration_sec": float(fmt.get("duration", 0.0)),
        "sample_rate": int(st.get("sample_rate", 0)),
        "channels": int(st.get("channels", 0)),
        "codec": st.get("codec_name", ""),
        "bytes": int(fmt.get("size", 0)),
    }


def webrtc_vad_stats(audio_16k: np.ndarray, aggressiveness: int = 2) -> dict:
    import numpy as np
    import webrtcvad
    vad = webrtcvad.Vad(aggressiveness)
    pcm16 = np.clip(audio_16k * 32767.0, -32768, 32767).astype(np.int16)
    frame_len = 480  # 30 ms at 16 kHz
    n_frames = len(pcm16) // frame_len
    speech_frames = []
    for idx in range(n_frames):
        chunk = pcm16[idx * frame_len : (idx + 1) * frame_len].tobytes()
        if vad.is_speech(chunk, 16000):
            speech_frames.append(idx)
    if not speech_frames:
        return {"webrtc_start_sec": math.nan, "webrtc_end_sec": math.nan, "webrtc_speech_ratio": 0.0}
    # Require 3 consecutive speech frames (90 ms) to avoid single-click triggers.
    onset_idx = speech_frames[0]
    for i in range(len(speech_frames) - 2):
        if speech_frames[i + 1] == speech_frames[i] + 1 and speech_frames[i + 2] == speech_frames[i] + 2:
            onset_idx = speech_frames[i]
            break
    return {
        "webrtc_start_sec": onset_idx * 0.030,
        "webrtc_end_sec": (speech_frames[-1] + 1) * 0.030,
        "webrtc_speech_ratio": len(speech_frames) / max(n_frames, 1),
    }


def align_words(ref: list[str], hyp: list[str]) -> dict:
    hits = 0
    subs = 0
    dels = 0
    ins = 0
    deleted_indices: list[int] = []
    substituted_indices: list[tuple[int, str]] = []
    inserted_words: list[str] = []
    matched_indices: set[int] = set()

    for tag, i1, i2, j1, j2 in word_opcodes(ref, hyp):
        if tag == "equal":
            hits += i2 - i1
            matched_indices.update(range(i1, i2))
        elif tag == "delete":
            dels += i2 - i1
            deleted_indices.extend(range(i1, i2))
        elif tag == "insert":
            ins += j2 - j1
            inserted_words.extend(hyp[j1:j2])
        elif tag == "replace":
            r_len = i2 - i1
            h_len = j2 - j1
            n_sub = min(r_len, h_len)
            subs += n_sub
            for k in range(n_sub):
                substituted_indices.append((i1 + k, hyp[j1 + k]))
            if r_len > h_len:
                dels += r_len - h_len
                deleted_indices.extend(range(i1 + n_sub, i2))
            elif h_len > r_len:
                ins += h_len - r_len
                inserted_words.extend(hyp[j1 + n_sub : j2])

    wer = 100.0 * (subs + dels + ins) / max(len(ref), 1)
    ref_bag = Counter(ref)
    hyp_bag = Counter(hyp)
    bag_hits = sum(min(ref_bag[w], hyp_bag[w]) for w in ref_bag)
    bag_recall = 100.0 * bag_hits / max(len(ref), 1)
    return {
        "ref_words": len(ref),
        "hyp_words": len(hyp),
        "hits": hits,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "wer_pct": wer,
        "coverage_pct": 100.0 * hits / max(len(ref), 1),
        "bag_recall_pct": bag_recall,
        "deleted_indices": deleted_indices,
        "substituted_indices": substituted_indices,
        "inserted_words": inserted_words,
        "matched_indices": matched_indices,
    }


def classify_script_match(
    aln: dict,
    silero_speech: float,
    variant_tag: str,
    is_merged_subject: bool = False,
) -> tuple[str, str, str]:
    cov = aln["coverage_pct"]
    bag = aln["bag_recall_pct"]
    wer = aln["wer_pct"]
    ratio = aln["hyp_words"] / max(aln["ref_words"], 1)

    if silero_speech < 1.0 or aln["hyp_words"] == 0:
        return ("NO", "MISMATCH_SILENT_NO_SPEECH", "Silent or near-silent audio (<1s speech / 0 words)")
    if not is_merged_subject and variant_tag in {"1", "2", "extra"} and cov < 75.0:
        return ("NO", "MISMATCH_SPLIT_PART", f"Partial split recording (coverage {cov:.1f}%, len ratio {ratio:.2f}x)")
    if cov < 80.0 and bag >= 80.0 and 0.80 <= ratio <= 1.25:
        return ("NO", "MISMATCH_OUT_OF_ORDER", f"Script words present (bag recall {bag:.1f}%) but read out of order (linear cov {cov:.1f}%)")
    if cov >= 80.0 and ratio >= 1.75:
        return ("NO", "MISMATCH_DOUBLE_READING_2X", f"Script read twice in one file (len ratio {ratio:.2f}x, cov {cov:.1f}%)")
    if cov < 75.0 or bag < 75.0:
        return ("NO", "MISMATCH_PARTIAL_INCOMPLETE", f"Incomplete script coverage (linear cov {cov:.1f}%, bag recall {bag:.1f}%)")
    if wer > 25.0:
        return ("NO", "MISMATCH_HIGH_DIVERGENCE", f"High word error / divergence (WER {wer:.1f}%, cov {cov:.1f}%)")
    if wer <= 10.0 and cov >= 90.0:
        return ("YES", "MATCHED_CLEAN", f"Clean match (WER {wer:.1f}%, cov {cov:.1f}%)")
    return ("YES", "MATCHED_MINOR_DISFLUENCIES", f"Matched script with minor substitutions/omissions (WER {wer:.1f}%, cov {cov:.1f}%)")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_readings(subject_buckets, lp_ref, df_ref, lp_word_stats, df_word_stats):
    subject_rows = []
    for (sub_id, script_type), source_items in sorted(subject_buckets.items(), key=lambda kv: (int(kv[0][0] or 0), kv[0][1])):
        groups = (df_reading_groups(source_items, df_ref) if script_type == "df_script"
                  else [(source_items, "original_lp_best_take", True)])
        for group_index, (items, reading_status, include_in_summary) in enumerate(groups, 1):
            ref_tokens = lp_ref if script_type == "LP_script" else df_ref
            target_stats = lp_word_stats if script_type == "LP_script" else df_word_stats
            if not include_in_summary:
                target_stats = [{"hits": 0, "deletions": 0, "substitutions": 0} for _ in ref_tokens]

            # For LP subjects with LP1 and LP2 (two full readings), score the best/individual runs and avoid penalizing for 2x repetition.
            if script_type == "LP_script" and len(items) > 1:
                # Score each LP run individually for word-miss stats, and also report best coverage.
                best_aln = None
                for it in items:
                    a = align_words(ref_tokens, it["hyp_tokens"])
                    if best_aln is None or a["hits"] > best_aln["hits"]:
                        best_aln = a
                    for i in a["matched_indices"]:
                        target_stats[i]["hits"] += 1
                    for i in a["deleted_indices"]:
                        target_stats[i]["deletions"] += 1
                    for i, _ in a["substituted_indices"]:
                        target_stats[i]["substitutions"] += 1
                aln_sub = best_aln
            else:
                merged_hyp = [tok for it in items for tok in it["hyp_tokens"]]
                aln_sub = align_words(ref_tokens, merged_hyp)
                for i in aln_sub["matched_indices"]:
                    target_stats[i]["hits"] += 1
                for i in aln_sub["deleted_indices"]:
                    target_stats[i]["deletions"] += 1
                for i, _ in aln_sub["substituted_indices"]:
                    target_stats[i]["substitutions"] += 1

            del_words = Counter(ref_tokens[i] for i in aln_sub["deleted_indices"])
            sub_matched, sub_cat, sub_reason = classify_script_match(
                aln_sub, sum(it["speech_sec"] for it in items), "merged", is_merged_subject=include_in_summary
            )
            subject_rows.append(
                {
                    "subject_id": sub_id,
                    "reading_id": f"{sub_id}:{script_type}:{group_index}",
                    "reading_status": reading_status,
                    "include_in_summary": include_in_summary,
                    "script_type": script_type,
                    "file_count": len(items),
                    "files": "; ".join(it["filename"] for it in items),
                    "total_duration_sec": round(sum(it["dur_sec"] for it in items), 2),
                    "ref_words": aln_sub["ref_words"],
                    "hyp_words": aln_sub["hyp_words"],
                    "word_hits": aln_sub["hits"],
                    "word_substitutions": aln_sub["substitutions"],
                    "word_deletions_missed": aln_sub["deletions"],
                    "word_insertions": aln_sub["insertions"],
                    "wer_pct": round(aln_sub["wer_pct"], 2),
                    "script_word_coverage_pct": round(aln_sub["coverage_pct"], 2),
                    "bag_of_words_recall_pct": round(aln_sub["bag_recall_pct"], 2),
                    "matched_script": sub_matched,
                    "script_match_flag": sub_cat,
                    "script_match_reason": sub_reason,
                    "missed_words_summary": "; ".join(f"{w}({c})" for w, c in del_words.most_common(30)),
                }
            )

    return subject_rows


def main() -> None:
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--lp-text", default="working/lp_raw.txt")
    parser.add_argument("--df-text", default="working/df_raw.txt")
    parser.add_argument("--output-dir", default="outputs/audio_audit")
    parser.add_argument("--wav-dir", default="tmp/audio_wav")
    parser.add_argument("--model-id", default="Systran/faster-whisper-large-v3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--export-wav", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)
    out_dir = Path(args.output_dir)
    wav_dir = Path(args.wav_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_wav:
        wav_dir.mkdir(parents=True, exist_ok=True)

    lp_ref = normalize_words(Path(args.lp_text).read_text(encoding="utf-8"), strip_stutters=False)
    df_ref = normalize_words(Path(args.df_text).read_text(encoding="utf-8"), strip_stutters=True)

    model = WhisperModel(
        args.model_id,
        device=args.device,
        compute_type=args.compute_type,
        local_files_only=not args.allow_download,
    )

    files = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in {".m4a", ".wav", ".flac", ".mp3"})
    per_file_rows = []
    transcript_records = []

    df_word_stats = [{"word": w, "hits": 0, "deletions": 0, "substitutions": 0} for w in df_ref]
    lp_word_stats = [{"word": w, "hits": 0, "deletions": 0, "substitutions": 0} for w in lp_ref]
    subject_buckets: dict[tuple[str, str], list[dict]] = {}

    t_all = time.time()
    for idx, path in enumerate(files, start=1):
        meta = parse_filename(path.name)
        info_probe = probe_audio(path)
        wav_path = wav_dir / f"{path.stem}.wav"
        if wav_path.exists():
            audio_16k, wav_sr = sf.read(str(wav_path), dtype="float32")
            if wav_sr != 16000:
                audio_16k = decode_audio(str(path), sampling_rate=16000)
        else:
            audio_16k = decode_audio(str(path), sampling_rate=16000)
            if args.export_wav:
                sf.write(str(wav_path), audio_16k, 16000, subtype="PCM_16")
        dur_sec = len(audio_16k) / 16000.0

        rms = float(np.sqrt(np.mean(audio_16k ** 2))) if len(audio_16k) else 0.0
        peak = float(np.max(np.abs(audio_16k))) if len(audio_16k) else 0.0
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
        peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
        clipped_samples = int(np.sum(np.abs(audio_16k) >= 0.999))

        vad_segs = get_speech_timestamps(
            audio_16k,
            VadOptions(min_silence_duration_ms=500, speech_pad_ms=200),
        )
        if vad_segs:
            silero_start = vad_segs[0]["start"] / 16000.0
            silero_end = vad_segs[-1]["end"] / 16000.0
            silero_speech = sum(s["end"] - s["start"] for s in vad_segs) / 16000.0
            gaps = [
                (vad_segs[k + 1]["start"] - vad_segs[k]["end"]) / 16000.0
                for k in range(len(vad_segs) - 1)
            ]
            max_gap = max(gaps) if gaps else 0.0
        else:
            silero_start = math.nan
            silero_end = math.nan
            silero_speech = 0.0
            max_gap = dur_sec

        w_vad = webrtc_vad_stats(audio_16k)

        segs_iter, trans_info = model.transcribe(
            audio_16k,
            language="en",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            word_timestamps=True,
            condition_on_previous_text=True,
        )
        seg_list = list(segs_iter)
        transcript_text = " ".join(s.text.strip() for s in seg_list if s.text.strip())
        word_items = []
        for s in seg_list:
            if s.words:
                for w in s.words:
                    word_items.append(
                        {"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3), "prob": round(w.probability, 3)}
                    )

        asr_first_word = word_items[0]["start"] if word_items else math.nan
        asr_last_word = word_items[-1]["end"] if word_items else math.nan

        if not vad_segs or silero_speech < 1.0:
            onset_flag = "NO_OR_MINIMAL_SPEECH"
        elif silero_start < 0.05:
            onset_flag = "IMMEDIATE_ONSET_CHECK_CLIPPING"
        elif silero_start > 10.0:
            onset_flag = "DELAYED_ONSET_GT_10S"
        else:
            onset_flag = "OK"

        ref_tokens = lp_ref if meta["script_type"] == "LP_script" else df_ref
        hyp_tokens = normalize_words(transcript_text, strip_stutters=False)
        aln = align_words(ref_tokens, hyp_tokens)

        if args.export_wav:
            lab_path = wav_dir / f"{path.stem}.lab"
            lab_path.write_text(" ".join(hyp_tokens) + "\n", encoding="utf-8")

        deleted_words = [ref_tokens[i] for i in aln["deleted_indices"]]
        del_counts = Counter(deleted_words)
        top_missed = "; ".join(f"{w}({c})" for w, c in del_counts.most_common(25))
        matched_flag, match_category, match_reason = classify_script_match(
            aln, silero_speech, meta["variant_tag"], is_merged_subject=False
        )

        per_file_rows.append(
            {
                "filename": path.name,
                "subject_id": meta["subject_id"],
                "script_type": meta["script_type"],
                "variant_tag": meta["variant_tag"],
                "duration_sec": round(dur_sec, 3),
                "sample_rate": info_probe["sample_rate"],
                "channels": info_probe["channels"],
                "rms_dbfs": round(rms_dbfs, 2),
                "peak_dbfs": round(peak_dbfs, 2),
                "clipped_samples": clipped_samples,
                "silero_vad_start_sec": "" if math.isnan(silero_start) else round(silero_start, 3),
                "silero_vad_end_sec": "" if math.isnan(silero_end) else round(silero_end, 3),
                "trailing_silence_sec": "" if math.isnan(silero_end) else round(max(0.0, dur_sec - silero_end), 3),
                "silero_speech_dur_sec": round(silero_speech, 3),
                "silero_speech_ratio": round(silero_speech / max(dur_sec, 1e-6), 4),
                "silero_segments": len(vad_segs),
                "max_internal_silence_sec": round(max_gap, 3),
                "webrtc_vad_start_sec": "" if math.isnan(w_vad["webrtc_start_sec"]) else round(w_vad["webrtc_start_sec"], 3),
                "webrtc_speech_ratio": round(w_vad["webrtc_speech_ratio"], 4),
                "asr_first_word_sec": "" if math.isnan(asr_first_word) else round(asr_first_word, 3),
                "asr_last_word_sec": "" if math.isnan(asr_last_word) else round(asr_last_word, 3),
                "start_of_speech_status": onset_flag,
                "ref_words": aln["ref_words"],
                "hyp_words": aln["hyp_words"],
                "word_hits": aln["hits"],
                "word_substitutions": aln["substitutions"],
                "word_deletions_missed": aln["deletions"],
                "word_insertions": aln["insertions"],
                "wer_pct": round(aln["wer_pct"], 2),
                "script_word_coverage_pct": round(aln["coverage_pct"], 2),
                "bag_of_words_recall_pct": round(aln["bag_recall_pct"], 2),
                "matched_script": matched_flag,
                "script_match_flag": match_category,
                "script_match_reason": match_reason,
                "top_missed_words": top_missed,
            }
        )

        transcript_records.append(
            {
                "filename": path.name,
                "subject_id": meta["subject_id"],
                "script_type": meta["script_type"],
                "variant_tag": meta["variant_tag"],
                "transcript": transcript_text,
                "hyp_tokens": hyp_tokens,
                "deleted_indices": aln["deleted_indices"],
                "substituted_indices": aln["substituted_indices"],
                "words": word_items,
            }
        )

        # Accumulate per-word miss stats only on full/single readings (and merge split parts below).
        subject_buckets.setdefault((meta["subject_id"], meta["script_type"]), []).append(
            {
                "filename": path.name,
                "variant_tag": meta["variant_tag"],
                "hyp_tokens": hyp_tokens,
                "dur_sec": dur_sec,
                "speech_sec": silero_speech,
            }
        )

        if idx % 20 == 0 or idx == len(files):
            print(f"Processed {idx}/{len(files)} files in {time.time() - t_all:.1f}s", flush=True)

    # Merged per-(subject, script) analysis so split recordings (_1/_2, LP1/LP2) are assessed fairly.
    subject_rows = summarize_readings(subject_buckets, lp_ref, df_ref, lp_word_stats, df_word_stats)

    write_csv(out_dir / "audio_vad_and_asr_per_file.csv", list(per_file_rows[0]), per_file_rows)
    write_csv(out_dir / "subject_script_summary.csv", list(subject_rows[0]), subject_rows)
    flag_cols = [
        "filename", "subject_id", "script_type", "variant_tag",
        "matched_script", "script_match_flag", "script_word_coverage_pct",
        "bag_of_words_recall_pct", "wer_pct", "hyp_words", "ref_words",
        "start_of_speech_status", "script_match_reason",
    ]
    write_csv(
        out_dir / "script_match_flags.csv",
        flag_cols,
        [{k: r[k] for k in flag_cols} for r in per_file_rows],
    )

    for label, stats_list, out_name in [
        ("df_script", df_word_stats, "missed_words_by_word_df.csv"),
        ("LP_script", lp_word_stats, "missed_words_by_word_lp.csv"),
    ]:
        rows_w = []
        for idx, st in enumerate(stats_list):
            total = st["hits"] + st["deletions"] + st["substitutions"]
            rows_w.append(
                {
                    "word_index": idx + 1,
                    "word": st["word"],
                    "readings_evaluated": total,
                    "hits": st["hits"],
                    "deletions_missed": st["deletions"],
                    "substitutions": st["substitutions"],
                    "miss_rate_pct": round(100.0 * st["deletions"] / max(total, 1), 2),
                    "non_hit_rate_pct": round(100.0 * (st["deletions"] + st["substitutions"]) / max(total, 1), 2),
                }
            )
        write_csv(out_dir / out_name, list(rows_w[0]), rows_w)

    with (out_dir / "asr_transcripts.jsonl").open("w", encoding="utf-8") as handle:
        for rec in transcript_records:
            handle.write(json.dumps(rec) + "\n")

    df_subs = sorted({int(r["subject_id"]) for r in per_file_rows if r["script_type"] == "df_script"})
    lp_subs = sorted({int(r["subject_id"]) for r in per_file_rows if r["script_type"] == "LP_script"})
    missing_from_1_100 = sorted(set(range(1, 101)) - set(df_subs))

    summary_payload = {
        "asr_model": args.model_id,
        "vad_methods": ["Silero VAD (faster_whisper.vad)", "WebRTC VAD (aggressiveness=2, 30ms frames)"],
        "total_audio_files": len(per_file_rows),
        "total_duration_hours": round(sum(r["duration_sec"] for r in per_file_rows) / 3600.0, 3),
        "df_subjects_present": len(df_subs),
        "lp_subjects_present": len(lp_subs),
        "df_missing_subject_ids_1_to_100": missing_from_1_100,
        "onset_status_counts": dict(Counter(r["start_of_speech_status"] for r in per_file_rows)),
        "matched_script_counts": dict(Counter(r["matched_script"] for r in per_file_rows)),
        "script_match_flag_counts": dict(Counter(r["script_match_flag"] for r in per_file_rows)),
        "mismatched_files": [
            {
                "filename": r["filename"],
                "script_type": r["script_type"],
                "script_match_flag": r["script_match_flag"],
                "wer_pct": r["wer_pct"],
                "coverage_pct": r["script_word_coverage_pct"],
                "bag_recall_pct": r["bag_of_words_recall_pct"],
                "reason": r["script_match_reason"],
            }
            for r in per_file_rows
            if r["matched_script"] == "NO"
        ],
        "df_subject_mean_wer_pct": round(
            float(np.mean([r["wer_pct"] for r in subject_rows if r["script_type"] == "df_script" and r["include_in_summary"]])), 2
        ),
        "lp_subject_mean_wer_pct": round(
            float(np.mean([r["wer_pct"] for r in subject_rows if r["script_type"] == "LP_script" and r["include_in_summary"]])), 2
        ),
    }
    (out_dir / "audio_audit_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
