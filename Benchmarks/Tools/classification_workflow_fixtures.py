"""Persisted classification pipeline input contract and exact reference. Worker payloads contain no answers.

The reference imputes training means, scales with the population standard deviation and grows a Gini decision
tree with exact Fraction arithmetic. Scaling is strictly increasing per column, so the tree is grown on imputed raw
values and every threshold is compared in raw coordinates. The generator refuses inputs whose best split is not
unique by a clear margin, whose leaves have tied majorities, or whose query values sit near a threshold, so no
floating-point rounding or tie-breaking rule can change the expected answer.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import math
from contracts import fields, require

OPERATIONS = {'persisted-classification'}
ROUTES = ('fit', 'artifact', 'coreml')
GAIN_MARGIN = F(1, 1000)
THRESHOLD_MARGIN = F(1, 20)


def validate_input(p, operation, rows):
    fields(p, ['operation', 'route', 'feature_names', 'train_ids', 'train_features', 'train_targets',
               'heldout_ids', 'heldout_features', 'max_depth', 'min_samples_split'])
    require(operation in OPERATIONS and p['operation'] == operation, 'Classification workflow operation mismatch')
    require(p['route'] in ROUTES, 'Unknown persistence route')
    names = p['feature_names']
    require(isinstance(names, list) and 2 <= len(names) <= 8 and len(set(names)) == len(names) and
            all(isinstance(n, str) and n.isidentifier() for n in names), 'Invalid feature names')
    width = len(names)
    require(type(rows) is int and 4 <= rows <= 128 and len(p['train_features']) == rows, 'Invalid training rows')

    def matrix(x):
        require(isinstance(x, list) and 1 <= len(x) <= 128, 'Invalid feature matrix')
        for row in x:
            require(isinstance(row, list) and len(row) == width and all(
                v is None or (type(v) in (int, float) and math.isfinite(v) and abs(v) <= 10000) for v in row),
                'Invalid feature row; missing values are null')
    matrix(p['train_features']); matrix(p['heldout_features'])
    for j in range(width):
        require(any(row[j] is not None for row in p['train_features']), 'A training column is entirely missing')
    targets = p['train_targets']
    require(isinstance(targets, list) and len(targets) == rows and
            all(type(v) is int and 0 <= v < 2**31 for v in targets) and len(set(targets)) >= 2, 'Invalid class labels')
    ids = []
    for key, count in [('train_ids', rows), ('heldout_ids', len(p['heldout_features']))]:
        require(isinstance(p[key], list) and len(p[key]) == count and
                all(type(v) is int and 0 <= v < 2**31 for v in p[key]), 'Invalid partition IDs')
        ids += p[key]
    require(len(ids) == len(set(ids)), 'Partitions overlap or IDs repeat')
    require(not {tuple(x) for x in p['train_features']} & {tuple(x) for x in p['heldout_features']},
            'Feature duplicates cross partitions')
    require(type(p['max_depth']) is int and 1 <= p['max_depth'] <= 6, 'Invalid tree depth')
    require(type(p['min_samples_split']) is int and 2 <= p['min_samples_split'] <= rows, 'Invalid split minimum')
    return p


def output_count(p):
    n, m, w = len(p['train_features']), len(p['heldout_features']), len(p['feature_names'])
    c = len(set(p['train_targets']))
    return 3 + 3*w + c + n + m + m*c + (0 if p['route'] == 'fit' else m + m*c) + 1


def gini(labels, classes):
    total = len(labels)
    return 1 - sum(F(labels.count(c), total)**2 for c in classes)


def grow(rows, labels, classes, depth, p, nodes):
    counts = [labels.count(c) for c in classes]
    distribution = [F(k, len(labels)) for k in counts]
    majority = max(counts)
    leaf = dict(leaf=True, distribution=distribution, label=classes[counts.index(majority)])
    if depth >= p['max_depth'] or len(labels) < p['min_samples_split'] or len(set(labels)) == 1:
        require(counts.count(majority) == 1, 'Leaf majority is tied')
        nodes.append(leaf); return len(nodes) - 1
    parent = gini(labels, classes)
    candidates = []
    for j in range(len(rows[0])):
        order = sorted(range(len(rows)), key=lambda i: (rows[i][j], i))
        for k in range(len(order) - 1):
            a, b = rows[order[k]][j], rows[order[k+1]][j]
            if a < b:
                left, right = [labels[i] for i in order[:k+1]], [labels[i] for i in order[k+1:]]
                gain = parent - F(len(left), len(labels))*gini(left, classes) - F(len(right), len(labels))*gini(right, classes)
                candidates.append((gain, j, (a + b) / 2, order[:k+1], order[k+1:]))
    if not candidates:
        require(counts.count(majority) == 1, 'Leaf majority is tied')
        nodes.append(leaf); return len(nodes) - 1
    candidates.sort(key=lambda c: -c[0])
    require(len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= GAIN_MARGIN, 'Best split is not unique')
    _, j, threshold, left, right = candidates[0]
    index = len(nodes); nodes.append(None)
    lo = grow([rows[i] for i in left], [labels[i] for i in left], classes, depth + 1, p, nodes)
    hi = grow([rows[i] for i in right], [labels[i] for i in right], classes, depth + 1, p, nodes)
    nodes[index] = dict(leaf=False, feature=j, threshold=threshold, left=lo, right=hi)
    return index


def route(nodes, row):
    node = nodes[0]
    while not node['leaf']:
        node = nodes[node['left'] if row[node['feature']] <= node['threshold'] else node['right']]
    return node


def to_float(value):
    return float(value) if isinstance(value, F) else value


def reference(p):
    """Exact expected outputs; returns (values, model description)."""
    train = [[None if v is None else F(str(v)) for v in row] for row in p['train_features']]
    query = [[None if v is None else F(str(v)) for v in row] for row in p['heldout_features']]
    width, n = len(p['feature_names']), len(train)
    statistics = []
    for j in range(width):
        observed = [row[j] for row in train if row[j] is not None]
        statistics.append(sum(observed, F(0)) / len(observed))
    impute = lambda rows: [[statistics[j] if v is None else v for j, v in enumerate(row)] for row in rows]
    x, q = impute(train), impute(query)
    mean = [sum((row[j] for row in x), F(0)) / n for j in range(width)]
    variance = [sum(((row[j] - mean[j])**2 for row in x), F(0)) / n for j in range(width)]
    require(all(v > 0 for v in variance), 'Constant training column')
    with localcontext() as context:
        context.prec = 60
        std = [float((Decimal(v.numerator) / Decimal(v.denominator)).sqrt()) for v in variance]
    classes = sorted(set(p['train_targets']))
    nodes = []
    grow(x, list(p['train_targets']), classes, 0, p, nodes)
    splits = [node for node in nodes if not node['leaf']]
    for node in splits:
        for row in q:
            # At least THRESHOLD_MARGIN standard deviations away, compared exactly through squares.
            require((row[node['feature']] - node['threshold'])**2 >= THRESHOLD_MARGIN**2 * variance[node['feature']],
                    'Held-out value sits near a split threshold')
    train_leaves, query_leaves = [route(nodes, row) for row in x], [route(nodes, row) for row in q]
    probabilities = [v for leaf in query_leaves for v in leaf['distribution']]
    labels = [leaf['label'] for leaf in query_leaves]
    values = [n, len(q), width] + statistics + mean + std + classes
    values += [leaf['label'] for leaf in train_leaves] + labels + probabilities
    if p['route'] != 'fit':
        values += labels + probabilities
    values = [to_float(v) for v in values + [1]]
    model = dict(nodes=len(nodes), splits=len(splits), leaves=len(nodes) - len(splits),
                 distinctQueryLeaves=len({id(leaf) for leaf in query_leaves}),
                 rationalImputerStatistics=[str(v) for v in statistics],
                 rationalPopulationVariance=[str(v) for v in variance],
                 rawThresholds=[str(node['threshold']) for node in splits])
    require(len(values) == output_count(p), 'Reference output count mismatch')
    return values, model
