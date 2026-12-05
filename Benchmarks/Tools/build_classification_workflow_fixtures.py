#!/usr/bin/env python3
"""Generate persisted classification pipeline contracts with exact rational references."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classification_workflow_fixtures import reference, validate_input  # noqa: E402


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def identity(content):
    return {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}


def build(base):
    source_bytes = (base/'source-spec.json').read_bytes()
    spec = json.loads(source_bytes)
    source = {'name': spec['name'], 'path': 'source-spec.json', **identity(source_bytes),
              'kind': 'synthetic rational specification', 'generator': 'build_classification_workflow_fixtures.py'}
    results = []
    for route in spec['routes']:
        name = f'classification-pipeline-{route}'
        payload = {'operation': 'persisted-classification', 'route': route,
                   **{k: spec[k] for k in ['feature_names', 'train_ids', 'train_features', 'train_targets',
                                           'heldout_ids', 'heldout_features', 'max_depth', 'min_samples_split']}}
        rows = len(payload['train_features'])
        validate_input(payload, payload['operation'], rows)
        values, model = reference(payload)
        content = encode(payload)
        (base/'inputs').mkdir(parents=True, exist_ok=True)
        (base/'inputs'/f'{name}.json').write_bytes(content)
        record = {'schema_version': 1, 'name': name, 'operation': payload['operation'], 'route': route,
                  'source': source, 'inputIdentity': identity(content),
                  'model': {'observations': rows, 'heldoutObservations': len(payload['heldout_features']),
                            'features': len(payload['feature_names']), 'classes': sorted(set(payload['train_targets'])),
                            'steps': ['Imputer(mean)', 'StandardScaler(population)'],
                            'estimator': 'DecisionTreeClassifier(gini)', **model},
                  'independentReference': {
                      'method': 'Exact Fraction imputation, population variance and Gini tree growth on imputed raw '
                                'values; 60-digit Decimal square roots for scales; unique best splits and query '
                                'threshold margins asserted by the generator',
                      'values': values},
                  'tolerances': {'atol': 1e-10, 'rtol': 1e-10}}
        (base/'references').mkdir(parents=True, exist_ok=True)
        (base/'references'/f'{name}.json').write_bytes(encode(record))
        results.append({'name': name, 'operation': payload['operation'], 'route': route,
                        'input': f'inputs/{name}.json', 'reference': f'references/{name}.json', 'rows': rows,
                        'output_values': len(values), 'inputIdentity': identity(content),
                        'referenceIdentity': identity((base/'references'/f'{name}.json').read_bytes())})
    (base/'inventory.json').write_bytes(encode({'source': source, 'reference_basis': 'classification-workflow-reference-v1',
                                                'fixtures': results}))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'Fixtures' / 'classification-workflows')
    build(parser.parse_args().base_dir.resolve())
