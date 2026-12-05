"""Fresh-process estimator persistence contract. Worker payloads contain no answers.

The oracle is the estimator's own in-process output immediately before save(to:): a new process must load the file
and reproduce every prediction and probability bit for bit. The pinned reference therefore holds the query count,
the output width, two zero mismatch counts and the final success flag; it makes no model-quality claim.
"""
import math
from contracts import fields, require

OPERATIONS = {'persisted-estimator'}
# estimator -> (task, target kind)
ESTIMATORS = {
    'linear-svc': ('classification', 'binary'),
    'hist-gradient-boosting-classifier': ('classification', 'multiclass'),
    'hist-gradient-boosting-regressor': ('regression', 'continuous'),
    'calibrated-classifier': ('classification', 'binary'),
    'mlp-classifier': ('classification', 'multiclass'),
    'one-vs-rest-classifier': ('classification', 'multiclass'),
    'naive-bayes-classifier': ('classification', 'multiclass'),
    'complement-naive-bayes-classifier': ('classification', 'multiclass'),
}


def validate_input(p, operation, rows):
    fields(p, ['operation', 'estimator', 'features', 'targets', 'query'])
    require(operation in OPERATIONS and p['operation'] == operation, 'Estimator persistence operation mismatch')
    require(p['estimator'] in ESTIMATORS, 'Unknown persisted estimator')
    task, kind = ESTIMATORS[p['estimator']]
    x, q, y = p['features'], p['query'], p['targets']
    require(isinstance(x, list) and len(x) == rows and 8 <= rows <= 256, 'Invalid training rows')
    require(isinstance(q, list) and 1 <= len(q) <= 64, 'Invalid query rows')
    require(x and isinstance(x[0], list) and 1 <= len(x[0]) <= 16, 'Invalid feature width')
    width = len(x[0])
    require(all(isinstance(r, list) and len(r) == width and
                all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1000 for v in r) for r in x + q),
            'Features must be finite, nonnegative and rectangular')
    require(isinstance(y, list) and len(y) == rows and all(type(v) in (int, float) and math.isfinite(v) for v in y),
            'Invalid targets')
    if kind == 'binary':
        require(set(y) == {0, 1}, 'Binary estimators need targets 0 and 1')
    elif kind == 'multiclass':
        require(all(type(v) is int for v in y) and sorted(set(y)) == list(range(len(set(y)))) and len(set(y)) >= 3,
                'Multiclass estimators need contiguous integer labels 0..k-1 with k >= 3')
    else:
        require(len(set(y)) > 2, 'Regression targets must vary')
    require(not {tuple(r) for r in x} & {tuple(r) for r in q}, 'Query rows repeat training rows')
    return p


def output_width(p):
    task, _ = ESTIMATORS[p['estimator']]
    return len(set(p['targets'])) if task == 'classification' else 1


def reference(p):
    # query rows, output width, prediction bit mismatches, probability bit mismatches, success flag
    return [len(p['query']), output_width(p), 0, 0, 1]


def output_count(p):
    return 5
