import itertools
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_audio import align_words, normalize_words, summarize_readings
from audio_fixes import df_reading_groups, inspect_textgrid
from run_mfa_corpus import parse_textgrid_phones, collect_alignments


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[j-1] + 1, prev[j-1] + (x != y)))
    return row[-1]


def grid(intervals, tier="phones"):
    head = f'File type = "ooTextFile"\nObject class = "TextGrid"\nxmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n    item [1]:\n        class = "IntervalTier"\n        name = "{tier}"\n        xmin = 0\n        xmax = 1\n        intervals: size = {len(intervals)}\n'
    return head + ''.join(f'        intervals [{i}]:\n            xmin = {a}\n            xmax = {b}\n            text = "{label}"\n' for i, (a, b, label) in enumerate(intervals, 1))


class FixTests(unittest.TestCase):
    def test_repeated_words_regression(self):
        a = align_words(['a', 'a'], ['b', 'a'])
        self.assertEqual((a['substitutions'], a['deletions'], a['insertions']), (1, 0, 0))

    def test_exhaustive_minimum_edits_and_accounting(self):
        seqs = [s for n in range(5) for s in itertools.product('ab', repeat=n)]
        for a in seqs:
            for b in seqs:
                r = align_words(a, b)
                self.assertEqual(r['substitutions'] + r['deletions'] + r['insertions'], distance(a, b))
                self.assertEqual(r['hits'] + r['substitutions'] + r['deletions'], len(a))
                self.assertEqual(r['hits'] + r['substitutions'] + r['insertions'], len(b))

    def test_numeric_equivalence(self):
        self.assertEqual(normalize_words('6 21st 3.5 007 -2 10%'),
                         normalize_words('six twenty first three point five zero zero seven minus two ten percent'))
        self.assertEqual(normalize_words('1,200'), normalize_words('one thousand two hundred'))
        self.assertEqual(align_words(normalize_words('six'), normalize_words('6'))['wer_pct'], 0)

    def test_df_split_and_extra(self):
        ref = [f'w{i}' for i in range(100)]
        items = [{'variant_tag': '1', 'hyp_tokens': ref[:50]},
                 {'variant_tag': '2', 'hyp_tokens': ref[50:]},
                 {'variant_tag': 'extra', 'hyp_tokens': ref[:20]}]
        groups = df_reading_groups(items, ref)
        self.assertEqual([(s, ok) for _, s, ok in groups], [('unverified_variant', False), ('verified_split_reading', True)])
        self.assertEqual(len(groups[1][0]), 2)

    def test_df_overlap_and_full_repeats_not_merged(self):
        ref = [f'w{i}' for i in range(100)]
        for left, right in [(ref, ref), (ref[:60], ref[50:])]:
            groups = df_reading_groups([{'variant_tag':'1','hyp_tokens':left}, {'variant_tag':'2','hyp_tokens':right}], ref)
            self.assertTrue(all(not ok for _, _, ok in groups))

    def test_df_main_extra_aggregation(self):
        ref = ['one', 'two', 'three']
        items = [dict(filename=f'{tag}.wav', variant_tag=tag, hyp_tokens=ref, dur_sec=1, speech_sec=1) for tag in ['main', 'extra']]
        stats = [dict(hits=0, deletions=0, substitutions=0) for _ in ref]
        rows = summarize_readings({('1','df_script'):items}, [], ref, [], stats)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['word_insertions'] for r in rows], [0, 0])
        self.assertEqual(sum(r['include_in_summary'] for r in rows), 1)
        self.assertEqual([s['hits'] for s in stats], [1, 1, 1])

    def test_textgrid_statuses(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'test.TextGrid'
            self.assertEqual(inspect_textgrid(p)['status'], 'missing')
            cases = [
                (grid([(0, 1, 'AA1')]), 'aligned'),
                (grid([(0, 1, '')]), 'empty_phone_tier'),
                (grid([]), 'empty_phone_tier'),
                (grid([(0, 1, 'word')], 'words'), 'missing_phone_tier'),
                (grid([(0, 0, 'AA')]), 'invalid_intervals'),
                (grid([(0, 1.1, 'AA')]), 'invalid_intervals'),
                (grid([(0, .8, 'AA'), (.7, 1, 'B')]), 'invalid_intervals'),
                (grid([(0, 'nan', 'AA')]), 'invalid_intervals'),
            ]
            for content, expected in cases:
                p.write_text(content)
                self.assertEqual(inspect_textgrid(p, 1)['status'], expected)
            p.write_text(grid([(0, 1, 'AA1')]))
            self.assertEqual(parse_textgrid_phones(p), (['AA'], 1.0))
            self.assertEqual(inspect_textgrid(p, 2)['status'], 'invalid_intervals')

    def test_alignment_success_counts_not_file_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / 'good.TextGrid').write_text(grid([(0, 1, 'AA1')]))
            (p / 'empty.TextGrid').write_text(grid([]))
            (p / 'bad.TextGrid').write_text(grid([(0, 2, 'AA')]))
            (p / 'stale.TextGrid').write_text(grid([(0, 1, 'AA1')]))
            statuses, results = collect_alignments(p, dict.fromkeys(['good','empty','bad','missing'], 1), 'sample.wav')
            self.assertEqual(len(results), 1)
            self.assertEqual([r['status'] for r in statuses], ['aligned','empty_phone_tier','invalid_intervals','missing'])
            self.assertEqual(len(statuses), 4)


if __name__ == '__main__':
    unittest.main()
