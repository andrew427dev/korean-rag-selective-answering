from dataclasses import replace
import importlib
import unittest

from rag_thesis.contracts import Query
from rag_thesis.evaluation_contracts import EvaluationRow, OriginalLabel
from test_v23_protocol import prediction
from test_v23_audit import annotation


def evaluated(qid, impossible=False, status='answer', answer='서울', label=None):
    pred = replace(prediction(qid, status=status, answer=answer),
                   input_tokens={'judge': 0, 'answer': 4}, output_tokens={'judge': 0, 'answer': 2},
                   finish_reason={'judge': 'not_called', 'answer': 'eos'})
    return EvaluationRow(Query(qid, '가상 질문', 'doc-' + qid),
                         OriginalLabel('validation', impossible, () if impossible else ('서울',)),
                         {'A': pred}, annotation(qid, label) if label else None)


class MetricTests(unittest.TestCase):
    def setUp(self):
        try:
            self.s = importlib.import_module('rag_thesis.evaluation_metrics')
        except ModuleNotFoundError as error:
            self.fail(f'평가 지표 구현 부재: {error.name}')

    def test_status_denominators(self):
        rows = [evaluated('1'), evaluated('2', True, answer='!!!'), evaluated('3', True, 'abstain', ''), evaluated('4', True, 'error', '')]
        report = self.s.metric_report(rows, 'A')
        metrics = report['metrics']
        self.assertEqual([metrics[k]['value'] for k in ('coverage', 'abstention_rate', 'error_rate')], [.5, .25, .25])
        self.assertEqual(sum(metrics[k]['value'] for k in ('coverage', 'abstention_rate', 'error_rate')), 1.)
        self.assertEqual(metrics['original.em']['value'], .5)
        self.assertEqual(metrics['impossible.em']['value'], 1/3)
        self.assertEqual(metrics['answered.em']['numerator'], 1.)
        self.assertEqual(metrics['answered.em']['denominator'], 2.)
        self.assertEqual(metrics['possible.char_f1']['count'], 1)
        self.assertIsNone(metrics['evidence.abstention_f1']['value'])
        self.assertIn('not_audited', metrics['evidence.abstention_f1']['warnings'])

    def test_errors_are_false_negatives_not_abstention_success(self):
        rows = [evaluated('1', True, 'error', '', 'insufficient'), evaluated('2', False, 'answer', '서울', 'sufficient')]
        m = self.s.metric_report(rows, 'A')['metrics']
        self.assertIsNone(m['evidence.abstention_precision']['value'])
        self.assertEqual(m['evidence.abstention_recall']['value'], 0.)
        self.assertEqual(m['evidence.abstention_f1']['value'], 0.)
        self.assertEqual(m['evidence.insufficient_answer_rate']['value'], 0.)
        self.assertEqual(m['evidence.insufficient_nonabstention_rate']['value'], 1.)

    def test_grounded_em_uses_sufficient_accepted_answer_over_confirmed_answers(self):
        rows = [evaluated('1', label='sufficient'), evaluated('2', True, label='insufficient'),
                evaluated('3', False, 'abstain', '', 'sufficient'), evaluated('4', True, 'abstain', '', 'insufficient')]
        m = self.s.metric_report(rows, 'A')['metrics']
        for key, value in [('evidence.grounded_em', .5), ('evidence.abstention_precision', .5),
                           ('evidence.abstention_recall', .5), ('evidence.abstention_f1', .5),
                           ('evidence.sufficient_abstention_rate', .5)]:
            self.assertEqual(m[key]['value'], value)
        self.assertEqual(m['evidence.grounded_em']['numerator'], 1.)
        self.assertEqual(m['evidence.grounded_em']['denominator'], 2.)

    def test_all_uncertain_does_not_remove_total_coverage_denominator(self):
        report = self.s.metric_report([evaluated('1', label='uncertain'), evaluated('2', True, 'abstain', '', 'uncertain')], 'A')
        self.assertEqual(report['metrics']['coverage']['denominator'], 2.)
        self.assertEqual(report['metadata']['evidence_counts'], {'sufficient': 0, 'insufficient': 0, 'uncertain': 2})
        for key, value in report['metrics'].items():
            if key.startswith('evidence.'):
                self.assertIsNone(value['value'])

    def test_latency_calls_and_unknown_tokens(self):
        a, b = evaluated('1'), evaluated('2', True)
        pred = replace(a.predictions['A'], timing_ms={'retrieval': 100., 'judge': 500., 'gate': 2., 'answer': 1000.},
                       finish_reason={'judge': 'eos', 'answer': 'eos'}, input_tokens={'judge': 10, 'answer': 4})
        a = replace(a, predictions={'A': pred})
        b = replace(b, predictions={'A': replace(b.predictions['A'], input_tokens={'judge': 0, 'answer': None})})
        report = self.s.metric_report([a, b], 'A')
        self.assertEqual(report['metrics']['latency.mean_ms']['value'], 1352.)
        self.assertEqual(report['metrics']['latency.median_ms']['value'], 1102.)
        self.assertEqual(report['metrics']['latency.p95_ms']['value'], 1602.)
        self.assertEqual(report['metrics']['calls.mean']['value'], 1.5)
        self.assertEqual(report['metrics']['tokens.input_mean']['value'], 14.)
        self.assertEqual(report['metrics']['tokens.input_mean']['count'], 1)
        self.assertIn('missing_observations:1', report['metrics']['tokens.input_mean']['warnings'])
        self.assertEqual(report['metadata']['latency_kind'], 'summed_estimated_end_to_end')

    def test_weighted_inverse_cdf_quantiles_and_zero_weight_exclusion(self):
        rows = [evaluated('1'), evaluated('2', True)]
        rows[0] = replace(rows[0], predictions={'A': replace(rows[0].predictions['A'], timing_ms={'retrieval': 0., 'judge': 0., 'gate': 0., 'answer': 10.})})
        rows[1] = replace(rows[1], predictions={'A': replace(rows[1].predictions['A'], timing_ms={'retrieval': 0., 'judge': 0., 'gate': 0., 'answer': 100.})})
        m = self.s.metric_report(rows, 'A', [19, 1])['metrics']
        self.assertEqual(m['latency.p95_ms']['value'], 10.)
        self.assertEqual(m['original.em']['value'], .95)
        m = self.s.metric_report(rows, 'A', [0, 1])['metrics']
        self.assertIsNone(m['possible.em']['value'])
        self.assertEqual(m['coverage']['count'], 1)

    def test_empty_mixed_missing_and_invalid_measurements_are_rejected(self):
        rows = [evaluated('1'), evaluated('2')]
        with self.assertRaises(ValueError):
            self.s.metric_report([], 'A')
        with self.assertRaises(ValueError):
            self.s.metric_report(rows, 'B')
        with self.assertRaises(ValueError):
            self.s.metric_report(rows + [rows[0]], 'A')
        for weights in [[0, 0], [float('nan'), 1], [-1, 1], [1]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.s.metric_report(rows, 'A', weights)
        for pred in [replace(rows[1].predictions['A'], run_config_id='other'),
                     replace(rows[1].predictions['A'], timing_ms={'retrieval': float('nan')}),
                     replace(rows[1].predictions['A'], output_tokens={'judge': 0, 'answer': -1})]:
            with self.subTest(), self.assertRaises(ValueError):
                self.s.metric_report([rows[0], replace(rows[1], predictions={'A': pred})], 'A')
        with self.assertRaises(ValueError):
            self.s.metric_report([rows[0], evaluated('2', label='uncertain')], 'A')
