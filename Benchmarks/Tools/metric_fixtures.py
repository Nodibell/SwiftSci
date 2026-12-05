"""Input contract and output shape for multiclass one-vs-rest ROC/PR fixtures. Payloads contain no answers."""
import math
from contracts import fields, require

OPERATIONS = {'multiclass-ovr-metrics'}


def column_labels(payload):
    width = len(payload['probabilities'][0])
    return list(range(width)) if payload['classes'] is None else list(payload['classes'])


def validate_input(payload, operation, rows):
    fields(payload, ['operation', 'labels', 'probabilities', 'classes', 'curve_classes'])
    require(operation in OPERATIONS and payload['operation'] == operation, 'Metric operation mismatch')
    labels, matrix = payload['labels'], payload['probabilities']
    require(isinstance(labels, list) and len(labels) == rows and rows >= 2, 'Metric label count mismatch')
    require(all(type(v) is int and abs(v) < 2**31 for v in labels), 'Metric labels must be Int32 integers')
    require(isinstance(matrix, list) and len(matrix) == rows, 'Metric score row count mismatch')
    require(all(isinstance(row, list) and row for row in matrix), 'Empty metric score row')
    width = len(matrix[0])
    require(width >= 2, 'One-vs-rest metrics need at least two columns')
    require(all(len(row) == width and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in row)
                for row in matrix), 'Invalid metric scores')
    classes = payload['classes']
    if classes is not None:
        require(isinstance(classes, list) and len(classes) == width and len(set(classes)) == width and
                all(type(v) is int and abs(v) < 2**31 for v in classes), 'Invalid metric column labels')
        require(classes == sorted(classes), 'Column labels must follow sorted class order')
    columns = column_labels(payload)
    require(set(labels) <= set(columns), 'A true label has no score column')
    curves = payload['curve_classes']
    require(isinstance(curves, list) and curves and all(type(i) is int and 0 <= i < width for i in curves) and
            len(set(curves)) == len(curves), 'Invalid curve class indices')
    return payload


def curve_points(payload, index):
    """Distinct-threshold point count of one class curve; zero when the class lacks positives or negatives."""
    label = column_labels(payload)[index]
    positives = sum(v == label for v in payload['labels'])
    if positives == 0 or positives == len(payload['labels']):
        return 0
    return 1 + len({row[index] for row in payload['probabilities']})


def output_count(payload):
    c = len(payload['probabilities'][0])
    # classes, three ROC-AUC averages, three AP averages, (defined flag, value) for ROC-AUC and AP per class,
    # then per requested curve: point count, fpr, tpr and finite thresholds (every point except the leading +inf).
    return c + 6 + 4*c + sum(1 + max(0, 3*k - 1) for k in (curve_points(payload, i) for i in payload['curve_classes']))
