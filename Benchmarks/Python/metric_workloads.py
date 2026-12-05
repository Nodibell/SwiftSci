"""NumPy one-vs-rest ROC/PR comparator, separate from reference generation; does not import scikit-learn."""
import numpy as np

OPERATIONS = {'multiclass-ovr-metrics'}


def prepare(payload):
    """Convert an input accepted by metric_fixtures.validate_input before timing."""
    scores = np.asarray(payload['probabilities'], dtype=np.float64)
    columns = np.arange(scores.shape[1]) if payload['classes'] is None else np.asarray(payload['classes'])
    return dict(labels=np.asarray(payload['labels']), scores=scores, columns=columns,
                curves=list(payload['curve_classes']))


def roc_points(binary, scores):
    positives = binary.sum(); negatives = len(binary) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(-scores, kind='stable')
    ranked, hits = scores[order], binary[order]
    last = np.r_[np.flatnonzero(np.diff(ranked) != 0), len(ranked) - 1]
    tp, fp = np.cumsum(hits)[last], np.cumsum(1 - hits)[last]
    return np.r_[0, fp / negatives], np.r_[0, tp / positives], ranked[last]


def auc(binary, scores):
    points = roc_points(binary, scores)
    return np.nan if points is None else float(np.trapezoid(points[1], points[0]))


def average_precision(binary, scores):
    if binary.sum() == 0:
        return np.nan
    order = np.argsort(-scores, kind='stable')
    ranked, hits = scores[order], binary[order]
    last = np.r_[np.flatnonzero(np.diff(ranked) != 0), len(ranked) - 1]
    tp = np.cumsum(hits)[last]
    precision, recall = tp / (last + 1), tp / binary.sum()
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def execute(p):
    """Call inside timing, including binarization and complete output materialization."""
    labels, scores, columns = p['labels'], p['scores'], p['columns']
    binary = (labels[:, None] == columns[None, :]).astype(np.int64)
    support = binary.sum(axis=0)
    aucs = np.array([auc(binary[:, j], scores[:, j]) for j in range(len(columns))])
    aps = np.array([average_precision(binary[:, j], scores[:, j]) for j in range(len(columns))])
    def averages(values, pooled):
        defined = ~np.isnan(values)
        return [values[defined].mean(), np.average(values[defined], weights=support[defined]), pooled]
    def encoded(values):
        return np.r_[(~np.isnan(values)).astype(np.float64), np.nan_to_num(values, nan=0.0)]
    output = [columns.astype(np.float64), averages(aucs, auc(binary.ravel(), scores.ravel())),
              averages(aps, average_precision(binary.ravel(), scores.ravel())), encoded(aucs), encoded(aps)]
    for index in p['curves']:
        points = roc_points(binary[:, index], scores[:, index])
        if points is None:
            output.append([0.0])
        else:
            fpr, tpr, thresholds = points
            output += [[float(len(fpr))], fpr, tpr, thresholds]
    return np.concatenate([np.asarray(v, dtype=np.float64) for v in output])
