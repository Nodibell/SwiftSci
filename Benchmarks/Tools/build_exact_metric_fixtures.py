#!/usr/bin/env python3
"""Generate multiclass one-vs-rest ROC/PR contracts using only exact rational arithmetic."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def identity(content):
    return {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}


def roc_points(binary, scores):
    """(fpr, tpr, threshold) at every distinct score, descending, after the (0, 0, +inf) origin."""
    positives = sum(binary)
    negatives = len(binary) - positives
    if positives == 0 or negatives == 0:
        return []
    points = [(F(0), F(0), None)]
    for threshold in sorted(set(scores), reverse=True):
        tp = sum(1 for b, s in zip(binary, scores) if s >= threshold and b)
        fp = sum(1 for b, s in zip(binary, scores) if s >= threshold and not b)
        points.append((F(fp, negatives), F(tp, positives), threshold))
    return points


def roc_auc(binary, scores):
    points = roc_points(binary, scores)
    if not points:
        return None
    area = sum(((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(points, points[1:])), F(0))
    # Independent check: the trapezoid equals the Mann-Whitney pair count with ties worth one half.
    pos = [s for b, s in zip(binary, scores) if b]
    neg = [s for b, s in zip(binary, scores) if not b]
    pairs = sum(F(1) if p > n else F(1, 2) if p == n else F(0) for p in pos for n in neg)
    assert area == pairs / (len(pos) * len(neg))
    return area


def average_precision(binary, scores):
    positives = sum(binary)
    if positives == 0:
        return None
    total, previous = F(0), F(0)
    for threshold in sorted(set(scores), reverse=True):
        selected = [b for b, s in zip(binary, scores) if s >= threshold]
        recall = F(sum(selected), positives)
        total += (recall - previous) * F(sum(selected), len(selected))
        previous = recall
    return total


def average(values, weights):
    defined = [(v, w) for v, w in zip(values, weights) if v is not None]
    weight = sum(w for _, w in defined)
    return sum(v * w for v, w in defined) / weight


def emit(base, name, payload, source, model, segments):
    content = encode(payload)
    input_path = base/'inputs'/f'{name}.json'
    input_path.parent.mkdir(parents=True, exist_ok=True)
    input_path.write_bytes(content)
    values, output_order = [], []
    for label, shape, part in segments:
        count = 1
        for dim in shape:
            count *= dim
        assert len(part) == count
        output_order.append({'name': label, 'shape': shape, 'offset': len(values), 'count': count, 'layout': 'row-major'})
        values += [F(x) for x in part]
    reference = {
        'schema_version': 1, 'name': name, 'operation': payload['operation'],
        'source': source, 'inputIdentity': identity(content), 'model': model,
        'outputOrder': output_order,
        'exactRationalReference': {
            'method': 'Python standard-library Fraction arithmetic over the exact decimal scores; ROC-AUC trapezoids '
                      'are cross-checked against the Mann-Whitney pair count; undefined per-class scores are encoded '
                      'as a zero defined-flag and a zero value',
            'values': [float(v) for v in values],
            'rationalValues': [str(v) for v in values]
        },
        'tolerances': {'atol': 1e-12, 'rtol': 1e-12}
    }
    ref_path = base/'references'/f'{name}.json'
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_bytes(encode(reference))
    return {'name': name, 'operation': payload['operation'], 'input': str(input_path.relative_to(base)),
            'reference': str(ref_path.relative_to(base)), 'rows': model['observations'],
            'output_values': len(values), 'inputIdentity': identity(content), 'referenceIdentity': identity(ref_path.read_bytes())}


def build_case(base, source, case):
    denominator = case['denominator']
    scores = [[F(v, denominator) for v in row] for row in case['numerators']]
    labels = case['labels']
    width = len(scores[0])
    columns = case['classes'] if case['classes'] is not None else list(range(width))
    assert columns == sorted(columns) and len(set(columns)) == width and set(labels) <= set(columns)
    binaries = [[int(y == c) for y in labels] for c in columns]
    column_scores = [[row[j] for row in scores] for j in range(width)]
    support = [sum(b) for b in binaries]
    aucs = [roc_auc(binaries[j], column_scores[j]) for j in range(width)]
    aps = [average_precision(binaries[j], column_scores[j]) for j in range(width)]
    pooled_binary = [b for row in zip(*binaries) for b in row]
    pooled_scores = [s for row in scores for s in row]
    assert all(s.denominator in (1, 2, 4, 5, 10, 20) for s in pooled_scores)  # exact short decimals in the input
    defined = lambda values: [0 if v is None else 1 for v in values] + [F(0) if v is None else v for v in values]
    segments = [
        ('classes', [width], columns),
        ('rocAUCMacroWeightedMicro', [3], [average(aucs, [1]*width), average(aucs, support), roc_auc(pooled_binary, pooled_scores)]),
        ('averagePrecisionMacroWeightedMicro', [3], [average(aps, [1]*width), average(aps, support),
                                                     average_precision(pooled_binary, pooled_scores)]),
        ('rocAUCPerClassDefinedThenValue', [2, width], defined(aucs)),
        ('averagePrecisionPerClassDefinedThenValue', [2, width], defined(aps)),
    ]
    for index in case['curve_classes']:
        points = roc_points(binaries[index], column_scores[index])
        segments.append((f'rocCurve{index}PointCount', [1], [len(points)]))
        if points:
            segments.append((f'rocCurve{index}FPR', [len(points)], [p[0] for p in points]))
            segments.append((f'rocCurve{index}TPR', [len(points)], [p[1] for p in points]))
            segments.append((f'rocCurve{index}FiniteThresholds', [len(points) - 1], [p[2] for p in points[1:]]))
    payload = {'operation': 'multiclass-ovr-metrics', 'labels': labels,
               'probabilities': [[float(v) for v in row] for row in scores],
               'classes': case['classes'], 'curve_classes': case['curve_classes']}
    assert [[F(str(v)) for v in row] for row in payload['probabilities']] == scores
    model = {'observations': len(labels), 'classes': width, 'absentClasses': sum(s == 0 for s in support),
             'curveClasses': case['curve_classes'], 'averaging': ['macro', 'weighted', 'micro'],
             'undefinedEncoding': 'defined flag 0 and value 0', 'precision': 'float64'}
    return emit(base, case['name'], payload, source, model, segments)


def build(base):
    source_path = base/'source-spec.json'
    source_bytes = source_path.read_bytes()
    spec = json.loads(source_bytes)
    source = {'name': spec['name'], 'path': 'source-spec.json', **identity(source_bytes),
              'kind': 'synthetic rational specification', 'generator': 'build_exact_metric_fixtures.py'}
    results = [build_case(base, source, case) for case in spec['cases']]
    (base/'inventory.json').write_bytes(encode({'source': source, 'reference_basis': 'exact-rational-v1', 'fixtures': results}))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'Fixtures' / 'exact-metrics')
    build(parser.parse_args().base_dir.resolve())
