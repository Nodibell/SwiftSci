#!/usr/bin/env python3
"""Generate fresh-process estimator persistence contracts from integer formulas (standard library only)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimator_persistence_fixtures import ESTIMATORS, reference, validate_input  # noqa: E402


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def identity(content):
    return {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}


def data(spec):
    rows = [[(i*7 + 3) % 11, (i*5 + 1) % 13, (i*3 + 2) % 7] for i in range(spec['train_rows'])]
    query = [[(i*4 + 6) % 11 + 0.5, (i*9 + 2) % 13 + 0.25, (i*2 + 5) % 7 + 0.75] for i in range(spec['query_rows'])]
    multiclass = [(a + 2*b + c) % 3 for a, b, c in rows]
    binary = [int(a + b > 2*c + 6) for a, b, c in rows]
    continuous = [a/2 - b/4 + c for a, b, c in rows]
    return rows, query, {'multiclass': multiclass, 'binary': binary, 'continuous': continuous}


def build(base):
    source_bytes = (base/'source-spec.json').read_bytes()
    spec = json.loads(source_bytes)
    source = {'name': spec['name'], 'path': 'source-spec.json', **identity(source_bytes),
              'kind': 'synthetic integer-formula specification', 'generator': 'build_estimator_persistence_fixtures.py'}
    rows, query, targets = data(spec)
    results = []
    for estimator in spec['estimators']:
        name = f'persisted-{estimator}'
        payload = {'operation': 'persisted-estimator', 'estimator': estimator, 'features': rows,
                   'targets': targets[ESTIMATORS[estimator][1]], 'query': query}
        validate_input(payload, payload['operation'], len(rows))
        content = encode(payload)
        (base/'inputs').mkdir(parents=True, exist_ok=True)
        (base/'inputs'/f'{name}.json').write_bytes(content)
        record = {'schema_version': 1, 'name': name, 'operation': payload['operation'], 'estimator': estimator,
                  'source': source, 'inputIdentity': identity(content),
                  'model': {'observations': len(rows), 'queryObservations': len(query), 'features': 3,
                            'task': ESTIMATORS[estimator][0], 'targets': ESTIMATORS[estimator][1]},
                  'outputOrder': ['queryRows', 'outputWidth', 'predictionBitMismatches',
                                  'probabilityBitMismatches', 'success'],
                  'independentReference': {
                      'method': 'Persistence identity: the oracle is the in-process output before save(to:); a new '
                                'process loads the file and must reproduce every Float64 bit pattern',
                      'values': reference(payload)},
                  'tolerances': {'atol': 0, 'rtol': 0}}
        (base/'references').mkdir(parents=True, exist_ok=True)
        (base/'references'/f'{name}.json').write_bytes(encode(record))
        results.append({'name': name, 'operation': payload['operation'], 'estimator': estimator,
                        'input': f'inputs/{name}.json', 'reference': f'references/{name}.json', 'rows': len(rows),
                        'output_values': 5, 'inputIdentity': identity(content),
                        'referenceIdentity': identity((base/'references'/f'{name}.json').read_bytes())})
    (base/'inventory.json').write_bytes(encode({'source': source, 'reference_basis': 'persistence-identity-v1',
                                                'fixtures': results}))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'Fixtures' / 'estimator-persistence')
    build(parser.parse_args().base_dir.resolve())
