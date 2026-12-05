"""Contracts for the 3.16 profiles: multiclass one-vs-rest metrics, persisted classification pipelines and
fresh-process estimator persistence."""
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from test_contracts import ROOT
sys.path.insert(0, str(ROOT / 'Benchmarks/Python'))
from contracts import ContractError, load_profile, load_workload, validate_values
from datasets import load_manifest, prepare, reference, resolve_workload
from numerical_fixtures import validate_input

TOOLS = ROOT / 'Benchmarks/Tools'
FIXTURES = ROOT / 'Benchmarks/Fixtures'
PROFILES = {
    'metric-conformance': ({'ovr-metrics-noncontiguous-absent': 63, 'ovr-metrics-contiguous-default': 84},
                           (1e-12, 1e-12)),
    'persisted-classification': ({'classification-pipeline-fit': 48, 'classification-pipeline-artifact': 68,
                                  'classification-pipeline-coreml': 68}, (1e-10, 1e-10)),
    'persisted-estimators': ({f'persisted-{e}': 5 for e in [
        'linear-svc', 'hist-gradient-boosting-classifier', 'hist-gradient-boosting-regressor',
        'calibrated-classifier', 'mlp-classifier', 'one-vs-rest-classifier', 'naive-bayes-classifier',
        'complement-naive-bayes-classifier']}, (0, 0)),
}


def case_reference(name, workload):
    manifest = load_manifest(ROOT, name)
    resolved = resolve_workload(manifest, load_workload(ROOT, workload))
    prepare(ROOT, manifest)
    return manifest, resolved, reference(ROOT, manifest, resolved)


def payload(name):
    return json.loads((ROOT / load_manifest(ROOT, name)['fixture']).read_text())


def segments(family, name):
    ref = json.loads((FIXTURES / family / 'references' / f'{name}.json').read_text())
    values = ref['exactRationalReference']['rationalValues']
    return {o['name']: [Fraction(v) for v in values[o['offset']:o['offset'] + o['count']]] for o in ref['outputOrder']}


class Profiles316(unittest.TestCase):
    def test_profiles_have_complete_pinned_outputs(self):
        for profile, (lengths, tolerances) in PROFILES.items():
            cases = load_profile(ROOT, profile)['cases']
            self.assertEqual({c['id'] for c in cases}, set(lengths))
            for case in cases:
                _, workload, expected = case_reference(case['dataset'], case['workload'])
                self.assertEqual(len(expected), lengths[case['id']], case['id'])
                self.assertEqual((workload['atol'], workload['rtol']), tolerances)

    def test_generators_reproduce_all_bytes(self):
        for family, tool in [('exact-metrics', 'build_exact_metric_fixtures.py'),
                             ('classification-workflows', 'build_classification_workflow_fixtures.py'),
                             ('estimator-persistence', 'build_estimator_persistence_fixtures.py')]:
            original = FIXTURES / family
            with tempfile.TemporaryDirectory() as d:
                base = Path(d)
                shutil.copyfile(original / 'source-spec.json', base / 'source-spec.json')
                subprocess.run([sys.executable, str(TOOLS / tool), '--base-dir', str(base)], check=True, capture_output=True)
                self.assertEqual((original / 'inventory.json').read_bytes(), (base / 'inventory.json').read_bytes())
                for part in ['inputs', 'references']:
                    paths = sorted((original / part).glob('*.json'))
                    self.assertEqual([p.name for p in paths], sorted(p.name for p in (base / part).glob('*.json')))
                    for path in paths:
                        self.assertEqual(path.read_bytes(), (base / part / path.name).read_bytes(), path.name)

    def test_dataset_manifests_match_fixtures(self):
        completed = subprocess.run([sys.executable, str(TOOLS / 'fixture_manifests.py'), '--check'], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_inputs_carry_no_answers(self):
        for profile in PROFILES:
            for case in load_profile(ROOT, profile)['cases']:
                text = json.dumps(payload(case['dataset']))
                for key in ['reference', 'expected', 'values', 'answer']:
                    self.assertNotIn(f'"{key}', text)


class MulticlassMetrics(unittest.TestCase):
    def test_absent_class_is_undefined_and_skipped(self):
        s = segments('exact-metrics', 'ovr-metrics-noncontiguous-absent')
        self.assertEqual(s['classes'], [3, 7, 11, 20])
        self.assertEqual(s['rocAUCPerClassDefinedThenValue'][:4], [1, 1, 1, 0])
        self.assertEqual(s['averagePrecisionPerClassDefinedThenValue'][:4], [1, 1, 1, 0])
        aucs = s['rocAUCPerClassDefinedThenValue'][4:7]
        self.assertEqual(s['rocAUCMacroWeightedMicro'][0], sum(aucs) / 3)   # skipped, not averaged in as 0
        self.assertEqual(s['rocAUCMacroWeightedMicro'][1], (3*aucs[0] + 4*aucs[1] + 3*aucs[2]) / 10)
        self.assertEqual(s['rocCurve3PointCount'], [0])
        self.assertNotIn('rocCurve3FPR', s)

    def test_curves_start_at_origin_and_end_at_one(self):
        for name in ['ovr-metrics-noncontiguous-absent', 'ovr-metrics-contiguous-default']:
            s = segments('exact-metrics', name)
            for key in [k for k in s if k.endswith('FPR')]:
                tpr = s[key.replace('FPR', 'TPR')]
                self.assertEqual((s[key][0], tpr[0], s[key][-1], tpr[-1]), (0, 0, 1, 1))
                thresholds = s[key.replace('FPR', 'FiniteThresholds')]
                self.assertEqual(thresholds, sorted(set(thresholds), reverse=True))
                self.assertEqual(len(thresholds), len(s[key]) - 1)

    def test_auc_matches_pair_count_and_ap_definition(self):
        p = payload('ovr-metrics-contiguous-default')
        s = segments('exact-metrics', 'ovr-metrics-contiguous-default')
        scores = [[Fraction(str(v)) for v in row] for row in p['probabilities']]
        for j in range(3):
            pos = [r[j] for r, y in zip(scores, p['labels']) if y == j]
            neg = [r[j] for r, y in zip(scores, p['labels']) if y != j]
            pairs = sum(Fraction(1) if a > b else Fraction(1, 2) if a == b else 0 for a in pos for b in neg)
            self.assertEqual(s['rocAUCPerClassDefinedThenValue'][3 + j], pairs / (len(pos) * len(neg)))

    def test_numpy_comparator_matches_reference(self):
        from metric_workloads import execute, prepare as prepare_metric
        for name in PROFILES['metric-conformance'][0]:
            _, workload, expected = case_reference(name, 'multiclass-ovr-metrics-v1')
            actual = execute(prepare_metric(payload(name))).tolist()
            validate_values(actual, expected, workload['atol'], workload['rtol'])
            wrong = list(expected); wrong[4] += 1e-9
            with self.assertRaises(ContractError):
                validate_values(wrong, expected, workload['atol'], workload['rtol'])

    def test_sklearn_agrees_where_it_defines_the_score(self):
        try:
            import numpy as np
            from sklearn.metrics import average_precision_score, roc_auc_score
            from sklearn.preprocessing import label_binarize
        except ImportError:
            self.skipTest('scikit-learn is an optional cross-check, not a CI dependency')
        for name in PROFILES['metric-conformance'][0]:
            p, s = payload(name), segments('exact-metrics', name)
            scores = np.asarray(p['probabilities'])
            y = label_binarize(p['labels'], classes=p['classes'] or list(range(scores.shape[1])))
            defined = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
            per_class = [roc_auc_score(y[:, j], scores[:, j]) for j in defined]
            self.assertAlmostEqual(float(np.mean(per_class)), float(s['rocAUCMacroWeightedMicro'][0]), delta=1e-12)
            self.assertAlmostEqual(roc_auc_score(y, scores, average='micro'), float(s['rocAUCMacroWeightedMicro'][2]), delta=1e-12)
            self.assertAlmostEqual(average_precision_score(y, scores, average='micro'),
                                   float(s['averagePrecisionMacroWeightedMicro'][2]), delta=1e-12)

    def test_invalid_metric_inputs_rejected(self):
        base = payload('ovr-metrics-noncontiguous-absent')
        for key, value in [('labels', [3] * 9), ('labels', [3, 7, 11, 3, 7, 11, 3, 7, 11, 5]),
                           ('classes', [20, 3, 7, 11]), ('classes', [3, 3, 7, 11]), ('curve_classes', [4]),
                           ('curve_classes', []), ('probabilities', [[1.5, 0, 0, 0]] * 10)]:
            with self.assertRaises(ContractError, msg=key):
                validate_input(dict(base, **{key: value}), 'multiclass-ovr-metrics', 10)
        with self.assertRaises(ContractError):
            validate_input(dict(base, expected=[1]), 'multiclass-ovr-metrics', 10)


class PersistedClassification(unittest.TestCase):
    def test_routes_share_answers_and_reload_repeats_heldout_outputs(self):
        _, _, fit = case_reference('classification-pipeline-fit', 'persisted-classification-v1')
        for route in ['artifact', 'coreml']:
            _, _, values = case_reference(f'classification-pipeline-{route}', 'persisted-classification-v1')
            self.assertEqual(values[:len(fit) - 1], fit[:-1])
            self.assertEqual(values[len(fit) - 1:-1], fit[-21:-1])     # 5 labels + 15 probabilities
            self.assertEqual(values[-1], 1)

    def test_leaves_are_impure_and_labels_noncontiguous(self):
        _, _, values = case_reference('classification-pipeline-fit', 'persisted-classification-v1')
        self.assertEqual(values[3 + 9:3 + 9 + 3], [2, 5, 9])
        probabilities = values[-16:-1]
        self.assertTrue(any(0 < v < 1 for v in probabilities))
        for i in range(0, 15, 3):
            self.assertAlmostEqual(sum(probabilities[i:i + 3]), 1)

    def test_reference_refuses_fragile_inputs(self):
        from classification_workflow_fixtures import reference as tree_reference
        p = payload('classification-pipeline-fit')
        near = copy.deepcopy(p); near['heldout_features'][1] = [5.5, 5.5, 5.5]   # a raw split threshold is 11/2
        with self.assertRaisesRegex(ContractError, 'near a split threshold'):
            tree_reference(near)
        twin = copy.deepcopy(p)
        twin['train_features'] = [[i, i, (i * 5) % 12] for i in range(12)]
        twin['train_targets'] = [2] * 6 + [5] * 3 + [9] * 3
        with self.assertRaisesRegex(ContractError, 'Best split is not unique'):
            tree_reference(twin)
        tied = copy.deepcopy(p); tied['max_depth'] = 1
        tied['train_features'] = [[i, (i * 7) % 12, (i * 5) % 12] for i in range(12)]
        tied['train_targets'] = [2, 5] * 3 + [9] * 6
        with self.assertRaisesRegex(ContractError, 'Leaf majority is tied'):
            tree_reference(tied)

    def test_invalid_classification_inputs_rejected(self):
        p = payload('classification-pipeline-artifact')
        for key, value in [('route', 'native'), ('feature_names', ['a', 'a', 'b']), ('max_depth', 0),
                           ('train_targets', [5] * 12), ('heldout_ids', [100, 201, 202, 203, 204]),
                           ('train_features', [[None, None, None]] * 12)]:
            with self.assertRaises(ContractError, msg=key):
                validate_input(dict(p, **{key: value}), 'persisted-classification', 12)

    def test_numpy_comparator_reloads_in_fresh_process(self):
        from persistence_workloads import execute
        for route in ['fit', 'artifact']:
            name = f'classification-pipeline-{route}'
            _, workload, expected = case_reference(name, 'persisted-classification-v1')
            with tempfile.TemporaryDirectory() as d:
                actual = execute(payload(name), Path(d) / 'sample')
                validate_values(actual, expected, workload['atol'], workload['rtol'])
                if route == 'artifact':
                    response = json.loads((Path(d) / 'sample/reload-response.json').read_text())
                    self.assertNotEqual(response['pid'], __import__('os').getpid())


class EstimatorPersistence(unittest.TestCase):
    def test_reference_is_shape_and_zero_mismatches(self):
        for name in PROFILES['persisted-estimators'][0]:
            _, _, values = case_reference(name, 'persisted-estimator-v1')
            width = 1 if 'regressor' in name else (2 if name in ('persisted-linear-svc', 'persisted-calibrated-classifier') else 3)
            self.assertEqual(values, [8, width, 0, 0, 1], name)

    def test_any_mismatch_fails_exact_comparison(self):
        _, workload, expected = case_reference('persisted-mlp-classifier', 'persisted-estimator-v1')
        for index in (2, 3, 4):
            wrong = list(expected); wrong[index] += 1
            with self.assertRaises(ContractError):
                validate_values(wrong, expected, workload['atol'], workload['rtol'])

    def test_invalid_estimator_inputs_rejected(self):
        p = payload('persisted-linear-svc')
        for key, value in [('estimator', 'gaussian-process'), ('targets', [0, 1, 2] * 12),
                           ('query', [p['features'][0]]), ('features', [[-1, 0, 0]] * 36)]:
            with self.assertRaises(ContractError, msg=key):
                validate_input(dict(p, **{key: value}), 'persisted-estimator', 36)

    def test_numpy_comparator_checks_bit_identity(self):
        from persistence_workloads import execute
        for name in ['persisted-linear-svc', 'persisted-hist-gradient-boosting-regressor']:
            _, workload, expected = case_reference(name, 'persisted-estimator-v1')
            with tempfile.TemporaryDirectory() as d:
                validate_values(execute(payload(name), Path(d) / 'sample'), expected, 0, 0)


if __name__ == '__main__':
    unittest.main()
