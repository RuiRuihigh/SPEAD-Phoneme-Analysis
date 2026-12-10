# Four corrections to the original audio pipeline

Based on upstream commit `c967728`. This branch does not include the later
pipeline rewrite or optional ASR quality/retry, deduplication, or VAD changes.

1. WER and edit locations now use minimum-cost word-level Levenshtein alignment.
2. A shared normalizer expands numbers before scoring and MFA label generation.
3. DF main recordings are scored independently. Numbered parts are merged only
   when consecutive three-word anchors show ordered, non-overlapping reference
   coverage. Extras and ambiguous parts remain visible as diagnostic rows with
   `include_in_summary=False`; they do not affect aggregate WER or word-miss counts.
   LP best-take behavior is deliberately unchanged.
4. Alignment success requires a valid, nonempty phone tier with positive,
   non-overlapping intervals inside the expected chunk duration. Missing, empty,
   and invalid outputs are reported separately in `mfa_chunk_status.csv` and
   `mfa_summary.json`. Unsubmitted/stale TextGrids are ignored.

## Runtime notes

New helper dependencies are included in `requirements.txt`. Existing audio
runtime dependencies (faster-whisper, soundfile, webrtcvad, ffmpeg, MFA and its
models) are still required for fresh audio inference, as in the original workflow.

DF split thresholds are intentionally conservative: at least 20 anchored words
per part, 80% anchor coverage, gaps of at most 10 reference words, and 80% total
reference coverage. Uncertain files are retained rather than guessed or dropped.
Consumers of `subject_script_summary.csv` should respect `include_in_summary`;
diagnostic rows can share a subject ID and are distinguished by `reading_id`.
