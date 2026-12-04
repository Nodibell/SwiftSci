#!/usr/bin/env python3
"""Derive dataset manifests for the 3.16 fixture families from their generated inventories.

`--check` compares instead of writing, so contract tests detect a manifest that no longer matches its fixture.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = {
    'exact-metrics': dict(basis='exact-rational-v1', tolerances={'atol': 1e-12, 'rtol': 1e-12},
                          license='Repository license; original synthetic fixture'),
    'classification-workflows': dict(basis='classification-workflow-reference-v1',
                                     tolerances={'atol': 1e-10, 'rtol': 1e-10},
                                     license='Repository license; original synthetic fixture'),
    'estimator-persistence': dict(basis='persistence-identity-v1', tolerances={'atol': 0, 'rtol': 0},
                                  license='Repository license; original synthetic fixture'),
}


def manifests(family):
    base = Path('Benchmarks/Fixtures') / family
    spec = FAMILIES[family]
    inventory = json.loads((ROOT/base/'inventory.json').read_text())
    source = (ROOT/base/'source-spec.json').read_bytes()
    for fixture in inventory['fixtures']:
        data = (ROOT/base/fixture['input']).read_bytes()
        answer = (ROOT/base/fixture['reference']).read_bytes()
        yield fixture['name'], {
            'schema_version': 1, 'id': fixture['name'], 'kind': 'numerical-fixture-v1', 'rows': fixture['rows'],
            'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data),
            'source': f'repository:{base}/source-spec.json', 'license': spec['license'], 'generator_version': 1,
            'fixture': f'{base}/{fixture["input"]}', 'source_fixture': f'{base}/source-spec.json',
            'source_sha256': hashlib.sha256(source).hexdigest(), 'source_size_bytes': len(source),
            'reference_fixture': f'{base}/{fixture["reference"]}',
            'reference_sha256': hashlib.sha256(answer).hexdigest(), 'reference_size_bytes': len(answer),
            'reference_basis': spec['basis'], 'operation': fixture['operation'], 'tolerances': spec['tolerances']}


def encode(manifest):
    return json.dumps(manifest, indent=2) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    stale = []
    for family in FAMILIES:
        for name, manifest in manifests(family):
            path = ROOT/'Benchmarks/Specs/datasets'/f'{name}.json'
            if args.check:
                if not path.exists() or path.read_text() != encode(manifest):
                    stale.append(name)
            else:
                path.write_text(encode(manifest))
    if stale:
        print('Stale manifests: ' + ', '.join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
