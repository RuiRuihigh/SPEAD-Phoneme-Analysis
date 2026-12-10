"""Replay the original repository's ASR outputs through corrected scoring.

No model inference or dataset download is needed: the bugs concern downstream
processing. Unit tests exercise valid, empty, malformed and missing TextGrids.
An optional --textgrid-dir additionally audits actual MFA outputs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys

from audit_audio import align_words, normalize_words, summarize_readings, write_csv
from audio_fixes import inspect_textgrid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='validation_four_fixes')
    parser.add_argument('--textgrid-dir')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tests = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(root / 'tests'), '-v'], text=True, capture_output=True)
    (out / 'tests.log').write_text(tests.stdout + tests.stderr)
    if tests.returncode:
        raise RuntimeError(tests.stdout + tests.stderr)
    refs = {'df_script': normalize_words((root / 'working/df_raw.txt').read_text(), strip_stutters=True),
            'LP_script': normalize_words((root / 'working/lp_raw.txt').read_text())}
    records = [json.loads(line) for line in (root / 'outputs/audio_audit/asr_transcripts.jsonl').read_text().splitlines()]
    original = {r['filename']: r for r in csv.DictReader((root / 'outputs/audio_audit/audio_vad_and_asr_per_file.csv').open())}
    buckets = defaultdict(list)
    rows = []
    for rec in records:
        hyp = normalize_words(rec['transcript'])
        a = align_words(refs[rec['script_type']], hyp)
        old = original[rec['filename']]
        rows.append({'filename':rec['filename'], 'original_wer_pct':old['wer_pct'],
                     'corrected_wer_pct':round(a['wer_pct'], 2),
                     'original_hyp_words':len(rec['hyp_tokens']), 'corrected_hyp_words':len(hyp),
                     'substitutions':a['substitutions'], 'deletions':a['deletions'], 'insertions':a['insertions']})
        buckets[(rec['subject_id'], rec['script_type'])].append({
            'filename':rec['filename'], 'variant_tag':rec['variant_tag'], 'hyp_tokens':hyp,
            'dur_sec':float(old['duration_sec']), 'speech_sec':float(old['silero_speech_dur_sec'])})
    stats = {key:[dict(hits=0, deletions=0, substitutions=0) for _ in ref] for key, ref in refs.items()}
    readings = summarize_readings(buckets, refs['LP_script'], refs['df_script'], stats['LP_script'], stats['df_script'])
    assert sum(r['file_count'] for r in readings) == len(records), 'Lost or duplicated input files'
    assert all('_extra' not in r['files'].lower() for r in readings if r['include_in_summary'] and r['script_type']=='df_script')
    write_csv(out / 'per_file_comparison.csv', list(rows[0]), rows)
    write_csv(out / 'reading_summary.csv', list(readings[0]), readings)
    actual = []
    if args.textgrid_dir:
        for path in sorted(Path(args.textgrid_dir).rglob('*.TextGrid')):
            result = inspect_textgrid(path)
            actual.append({'path':str(path), 'status':result['status']})
        if not actual:
            raise RuntimeError('No real TextGrids found in requested directory')
        write_csv(out / 'actual_textgrid_status.csv', ['path','status'], actual)
    summary = {
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'], cwd=root, text=True).strip(),
        'python':platform.python_version(), 'platform':platform.platform(),
        'unit_tests_passed':True, 'source':'Original GitHub ASR transcripts (no ASR rerun)',
        'files_replayed':len(records), 'files_with_changed_wer':sum(float(r['original_wer_pct']) != r['corrected_wer_pct'] for r in rows),
        'files_with_changed_token_count':sum(r['original_hyp_words'] != r['corrected_hyp_words'] for r in rows),
        'reading_status_counts':dict(Counter(r['reading_status'] for r in readings)),
        'verified_split_files':[r['files'] for r in readings if r['reading_status']=='verified_split_reading'],
        'diagnostic_files':[r['files'] for r in readings if not r['include_in_summary']],
        'actual_textgrids_checked':len(actual), 'actual_textgrid_status_counts':dict(Counter(r['status'] for r in actual)),
        'scope':'Regression tests and real-transcript replay; not a fresh end-to-end ASR/MFA run.'}
    (out / 'verification_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
