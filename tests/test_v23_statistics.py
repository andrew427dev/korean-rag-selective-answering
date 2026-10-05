from dataclasses import replace
import importlib
import inspect
import math
import unittest
import numpy as np

from test_v23_metrics import evaluated
from test_v23_qa_calibration import row


def paired_rows():
    result = []
    for source in ('doc0', 'doc1', 'doc2'):
        for impossible in (False, True):
            base = evaluated(f'{source}-{impossible}', impossible)
            predictions = {s: replace(base.predictions['A'], strategy=s,
                            status='abstain' if s == 'C' or impossible else 'answer',
                            answer_text='' if s == 'C' or impossible else '서울') for s in 'ABCD'}
            result.append(replace(base, query=replace(base.query, source_doc_id=source), predictions=predictions))
    return result


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        try:
            self.s = importlib.import_module('rag_thesis.evaluation_statistics')
        except ModuleNotFoundError as error:
            self.fail(f'통계 구현 부재: {error.name}')

    def test_cluster_draw_samples_unique_sources_not_questions(self):
        draw = self.s.cluster_draw(['d0', 'd0', 'd1'], np.random.Generator(np.random.PCG64(45)))
        self.assertEqual(set(draw), {'d0', 'd1'})
        self.assertEqual(sum(draw.values()), 2)
        again = self.s.cluster_draw(['d1', 'd0'], np.random.Generator(np.random.PCG64(45)))
        self.assertEqual(draw, again)

    def test_paired_draw_reuses_same_clusters(self):
        rows = paired_rows()
        report = self.s.paired_bootstrap(rows, repetitions=6)
        self.assertEqual(report, self.s.paired_bootstrap(list(reversed(rows)), repetitions=6))
        self.assertEqual(report['primary_comparison'], 'original.char_f1:D-C')
        main = report['metrics']['original.char_f1']
        self.assertEqual(main['delta_d_minus_c'], .5)
        self.assertEqual(main['lower'], .5)
        self.assertEqual(main['upper'], .5)
        self.assertEqual(main['valid_repetitions'], 6)
        for draw in report['resamples']:
            self.assertEqual(draw['shared_by_strategies'], ['A', 'B', 'C', 'D'])
            weights = draw['query_weights']
            for source in ('doc0', 'doc1', 'doc2'):
                self.assertEqual(weights[source + '-False'], weights[source + '-True'])
            self.assertAlmostEqual(sum(w for q, w in weights.items() if q.endswith('-False')), .5)
            self.assertAlmostEqual(sum(w for q, w in weights.items() if q.endswith('-True')), .5)

    def test_invalid_and_degenerate_intervals(self):
        low = self.s.summarize_interval([0.] * 1899, 0., 2000, {'zero_denominator': 101})
        self.assertIn('unstable_valid_repetitions', low['warnings'])
        self.assertIn('degenerate_interval_not_zero_uncertainty', low['warnings'])
        self.assertEqual(low['invalid_reasons'], {'zero_denominator': 101})
        threshold = self.s.summarize_interval([0.] * 1900, 0., 2000, {'zero_denominator': 100})
        self.assertNotIn('unstable_valid_repetitions', threshold['warnings'])
        empty = self.s.summarize_interval([], None, 2, {'zero_denominator': 2})
        self.assertIsNone(empty['lower'])
        self.assertIsNone(empty['upper'])
        self.assertEqual(empty['valid_repetitions'], 0)
        linear = self.s.summarize_interval([0., 1.], .5, 2, {})
        self.assertEqual(linear['lower'], .025)
        self.assertEqual(linear['upper'], .975)

    def test_missing_original_type_and_metric_denominator_are_not_hidden(self):
        rows = paired_rows()[:2]
        rows = [replace(x, query=replace(x.query, source_doc_id=str(x.original.is_impossible))) for x in rows]
        report = self.s.paired_bootstrap(rows, repetitions=12)
        self.assertGreater(report['metrics']['original.char_f1']['invalid_reasons'].get('missing_original_type', 0), 0)
        self.assertEqual(report['metrics']['evidence.abstention_f1']['valid_repetitions'], 0)
        self.assertIsNone(report['metrics']['evidence.abstention_f1']['lower'])

    def test_oob_has_no_inbag_source_and_no_human_labels(self):
        rows = []
        for index in range(5):
            for impossible in (False, True):
                item = row(f'{index}-{impossible}', .1 if impossible else .9, impossible)
                rows.append(replace(item, source_doc_id=f'doc{index}'))
        report = self.s.calibration_oob(rows, repetitions=8)
        self.assertEqual(report['base_selection']['tau'], .5)
        valid = [x for x in report['resamples'] if x['valid']]
        self.assertTrue(valid)
        for draw in valid:
            self.assertFalse(set(draw['inbag_source_ids']) & set(draw['oob_source_ids']))
            self.assertEqual(draw['selected_tau'], .5)
            self.assertEqual(draw['oob']['mean_char_f1'], 1.)
            self.assertEqual(draw['oob']['coverage'], .5)
            self.assertEqual(draw['candidate_taus'], [math.nextafter(.1, -math.inf), .5, math.nextafter(.9, math.inf)])
        self.assertEqual(report, self.s.calibration_oob(list(reversed(rows)), repetitions=8))
        self.assertFalse(report['base_tau_changed'])

    def test_oob_no_eligible_cluster_and_949_warning(self):
        rows = [replace(row('i', .1, True), source_doc_id='same'), replace(row('p', .9, False), source_doc_id='same')]
        report = self.s.calibration_oob(rows, repetitions=3)
        self.assertEqual(report['valid_repetitions'], 0)
        self.assertEqual(report['invalid_reasons'], {'empty_oob': 3})
        self.assertIn('unstable_valid_repetitions', report['warnings'])
        diagnostic = self.s.summarize_interval([.5] * 949, .5, 1000, {'missing_original_type': 51})
        self.assertIn('unstable_valid_repetitions', diagnostic['warnings'])

    def test_default_counts_and_invalid_arguments(self):
        self.assertEqual(inspect.signature(self.s.paired_bootstrap).parameters['repetitions'].default, 2000)
        self.assertEqual(inspect.signature(self.s.calibration_oob).parameters['repetitions'].default, 1000)
        with self.assertRaises(ValueError):
            self.s.cluster_draw([], np.random.default_rng(42))
        for n in [0, -1, True]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                self.s.paired_bootstrap(paired_rows(), repetitions=n)
