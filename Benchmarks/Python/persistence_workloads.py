"""NumPy comparators for persisted classification pipelines and estimator reloads, with fresh-process NPZ state.

These supply a numerical and process-isolation comparison. They do not exercise SwiftSci JSON or Core ML formats.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

OPERATIONS = {'persisted-classification', 'persisted-estimator'}


def prepare(payload):
    return payload


def missing(rows):
    return np.asarray([[np.nan if v is None else v for v in row] for row in rows], dtype=np.float64)


def gini(counts):
    total = counts.sum()
    return 1.0 - np.sum((counts / total) ** 2)


def grow(x, y, classes, depth, max_depth, min_split, nodes):
    counts = np.array([(y == c).sum() for c in classes], dtype=np.float64)
    index = len(nodes)
    nodes.append(dict(leaf=True, distribution=counts / counts.sum(), label=classes[int(np.argmax(counts))]))
    if depth >= max_depth or len(y) < min_split or len(np.unique(y)) == 1:
        return index
    parent, best = gini(counts), None
    for j in range(x.shape[1]):
        order = np.lexsort((np.arange(len(y)), x[:, j]))
        for k in range(len(order) - 1):
            a, b = x[order[k], j], x[order[k + 1], j]
            if a < b:
                left = np.array([(y[order[:k + 1]] == c).sum() for c in classes], dtype=np.float64)
                right = counts - left
                gain = parent - left.sum() / len(y) * gini(left) - right.sum() / len(y) * gini(right)
                if best is None or gain > best[0]:
                    best = (gain, j, a * 0.5 + b * 0.5, order[:k + 1], order[k + 1:])
    if best is None:
        return index
    _, j, threshold, left, right = best
    nodes[index] = dict(leaf=False, feature=j, threshold=threshold)
    nodes[index]['left'] = grow(x[left], y[left], classes, depth + 1, max_depth, min_split, nodes)
    nodes[index]['right'] = grow(x[right], y[right], classes, depth + 1, max_depth, min_split, nodes)
    return index


def tree_arrays(nodes, classes):
    leaf = np.array([n['leaf'] for n in nodes])
    return dict(feature=np.array([-1 if n['leaf'] else n['feature'] for n in nodes]),
                threshold=np.array([0.0 if n['leaf'] else n['threshold'] for n in nodes]),
                left=np.array([-1 if n['leaf'] else n['left'] for n in nodes]),
                right=np.array([-1 if n['leaf'] else n['right'] for n in nodes]),
                distribution=np.array([n.get('distribution', np.zeros(len(classes))) if n['leaf']
                                       else np.zeros(len(classes)) for n in nodes]),
                label=np.array([n['label'] if n['leaf'] else 0 for n in nodes], dtype=np.float64), leaf=leaf)


def pipeline_predict(state, raw):
    x = np.where(np.isnan(raw), state['statistics'], raw)
    z = (x - state['mean']) / state['std']
    leaves = []
    for row in z:
        node = 0
        while not state['leaf'][node]:
            node = state['left'][node] if row[state['feature'][node]] <= state['threshold'][node] else state['right'][node]
        leaves.append(node)
    return state['label'][leaves], state['distribution'][leaves]


def classification(p, directory):
    x, q = missing(p['train_features']), missing(p['heldout_features'])
    y = np.asarray(p['train_targets'], dtype=np.float64)
    statistics = np.nanmean(x, axis=0)
    imputed = np.where(np.isnan(x), statistics, x)
    mean, std = imputed.mean(axis=0), imputed.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    classes = np.unique(y)
    nodes = []
    grow((imputed - mean) / std, y, classes, 0, p['max_depth'], p['min_samples_split'], nodes)
    state = dict(statistics=statistics, mean=mean, std=std, classes=classes, **tree_arrays(nodes, classes))
    train_labels, _ = pipeline_predict(state, x)
    labels, probabilities = pipeline_predict(state, q)
    values = np.concatenate([[len(x), len(q), x.shape[1]], statistics, mean, std, classes, train_labels, labels,
                             probabilities.ravel()]).tolist()
    (directory / 'before-reload.json').write_text(json.dumps(values))
    if p['route'] != 'fit':
        response = reload_child(directory, state, dict(kind='classification', features=p['heldout_features']))
        values += response['labels'] + response['probabilities']
    return values + [1]


def estimator_state(p):
    x, y = np.asarray(p['features'], dtype=np.float64), np.asarray(p['targets'], dtype=np.float64)
    if p['estimator'] == 'hist-gradient-boosting-regressor':
        design = np.column_stack([np.ones(len(x)), x])
        return dict(kind=np.array('regression'), beta=np.linalg.lstsq(design, y, rcond=None)[0])
    classes = np.unique(y)
    centroids = np.stack([x[y == c].mean(axis=0) for c in classes])
    return dict(kind=np.array('classification'), classes=classes, centroids=centroids)


def estimator_predict(state, q):
    if str(state['kind']) == 'regression':
        return np.column_stack([np.ones(len(q)), q]) @ state['beta'], np.zeros((len(q), 0))
    logits = -((q[:, None, :] - state['centroids'][None, :, :]) ** 2).sum(axis=2)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return state['classes'][probabilities.argmax(axis=1)], probabilities


def bits(values):
    return np.ascontiguousarray(values, dtype='<f8').view('<u8').ravel().tolist()


def estimator(p, directory):
    state = estimator_state(p)
    q = np.asarray(p['query'], dtype=np.float64)
    predictions, probabilities = estimator_predict(state, q)
    response = reload_child(directory, state, dict(kind='estimator', features=p['query']))
    prediction_mismatches = sum(a != b for a, b in zip(bits(predictions), response['prediction_bits']))
    probability_mismatches = sum(a != b for a, b in zip(bits(probabilities), response['probability_bits']))
    if len(response['prediction_bits']) != len(q) or len(response['probability_bits']) != probabilities.size:
        raise ValueError('Reloaded output shape differs')
    width = 1 if str(state['kind']) == 'regression' else len(state['classes'])
    return [len(q), width, prediction_mismatches, probability_mismatches, 1]


def reload_child(directory, state, request):
    model = directory / 'model.npz'
    np.savez(model, **state)
    checksum = hashlib.sha256(model.read_bytes()).hexdigest()
    request = dict(request, model=str(model), sha256=checksum, parent_pid=os.getpid())
    source, target = directory / 'reload-request.json', directory / 'reload-response.json'
    source.write_text(json.dumps(request))
    with (directory / 'reload.log').open('w') as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(source), str(target)],
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill(); child.wait()
            raise ValueError('Fresh-process reload timed out')
    if code:
        raise ValueError('NumPy fresh-process reload failed')
    response = json.loads(target.read_text())
    if response['pid'] != child.pid or response['pid'] == os.getpid() or response['sha256'] != checksum:
        raise ValueError('Invalid fresh-process evidence')
    return response


def execute(p, directory):
    directory = Path(directory); directory.mkdir()
    return classification(p, directory) if p['operation'] == 'persisted-classification' else estimator(p, directory)


def reload(source, destination):
    p = json.loads(Path(source).read_text()); model = Path(p['model'])
    if hashlib.sha256(model.read_bytes()).hexdigest() != p['sha256'] or p['parent_pid'] == os.getpid():
        raise ValueError('Invalid model identity or process')
    with np.load(model, allow_pickle=False) as loaded:
        state = {k: loaded[k] for k in loaded.files}
    response = dict(pid=os.getpid(), sha256=p['sha256'])
    if p['kind'] == 'classification':
        labels, probabilities = pipeline_predict(state, missing(p['features']))
        response.update(labels=labels.tolist(), probabilities=probabilities.ravel().tolist())
    else:
        predictions, probabilities = estimator_predict(state, np.asarray(p['features'], dtype=np.float64))
        response.update(prediction_bits=bits(predictions), probability_bits=bits(probabilities))
    Path(destination).write_text(json.dumps(response))


if __name__ == '__main__':
    reload(sys.argv[1], sys.argv[2])
