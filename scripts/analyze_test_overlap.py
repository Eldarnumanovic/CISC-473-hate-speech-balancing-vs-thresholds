"""Post-hoc exact-text overlap sensitivity analysis; no training or tuning."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(records, threshold):
    tn = fp = fn = tp = 0
    groups = {}
    for row in records:
        label, score = int(row['label']), float(row['hate_score'])
        assert label in (0, 1) and math.isfinite(score) and 0 <= score <= 1
        prediction = score >= threshold
        tn += label == 0 and not prediction
        fp += label == 0 and prediction
        fn += label == 1 and not prediction
        tp += label == 1 and prediction
        groups.setdefault(score, []).append(label)
    def divide(a, b):
        return a / b if b else 0.0
    positives = tp + fn
    cumulative_positive = cumulative_n = 0
    ap = 0.0
    for score in sorted(groups, reverse=True):
        added = sum(groups[score])
        cumulative_positive += added
        cumulative_n += len(groups[score])
        ap += divide(added, positives) * cumulative_positive / cumulative_n
    return dict(n=len(records), tn=tn, fp=fp, fn=fn, tp=tp,
                macro_f1=(divide(2*tp, 2*tp+fp+fn)+divide(2*tn, 2*tn+fp+fn))/2,
                hate_precision=divide(tp, tp+fp), hate_recall=divide(tp, positives),
                false_positive_rate=divide(fp, fp+tn), average_precision=ap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--dataset-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit('Refusing to overwrite existing output.')
    import pyarrow as pa
    data = {}
    hashes = {}
    def record_hash(path):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for split in ('train', 'validation', 'test'):
        path = args.dataset_cache / f'tweet_eval-{split}.arrow'
        with pa.memory_map(str(path), 'r') as source:
            data[split] = pa.ipc.open_stream(source).read_all().to_pylist()
        record_hash(path)
    assert [len(data[s]) for s in ('train', 'validation', 'test')] == [9000, 1000, 2970]
    training_labels = {}
    for row in data['train']:
        training_labels.setdefault(row['text'], set()).add(row['label'])
    overlap = {i for i, row in enumerate(data['test']) if row['text'] in training_labels}
    membership = []
    for i, row in enumerate(data['test']):
        labels = training_labels.get(row['text'], set())
        membership.append(dict(test_index=i, label=row['label'], exact_train_overlap=i in overlap,
                               train_labels=';'.join(map(str, sorted(labels))),
                               same_label_in_train=row['label'] in labels,
                               opposite_label_in_train=(1-row['label']) in labels))
    config_path = args.evaluation / 'evaluation_config.json'
    config = json.loads(config_path.read_text())
    complete = json.loads((args.evaluation/'COMPLETE.json').read_text())
    assert not config['smoke'] and complete['completed_runs'] == len(config['runs']) == 18
    record_hash(config_path)
    original = {(r['run'], r['mode']): r for r in read(args.evaluation/'metrics.csv') if r['dataset']=='full_test'}
    rows = []
    for run in config['runs']:
        path = args.evaluation / run['run'] / 'full_test_scores.csv'
        scores = read(path)
        assert len(scores) == 2970
        for i, row in enumerate(scores):
            assert int(row['test_index']) == i and int(row['label']) == data['test'][i]['label']
        record_hash(path)
        for mode in ('default', 'tuned'):
            threshold = run[mode+'_threshold']
            full = metrics(scores, threshold)
            for key, value in full.items():
                assert math.isclose(value, float(original[run['run'], mode][key]), abs_tol=1e-10)
            for subset, selected in (
                ('full_test', scores),
                ('no_train_overlap', [r for i,r in enumerate(scores) if i not in overlap]),
                ('train_overlap_only', [r for i,r in enumerate(scores) if i in overlap])):
                rows.append(dict(model=run['model'], strategy=run['strategy'], seed=run['seed'],
                                 run=run['run'], mode=mode, threshold=threshold, subset=subset,
                                 **metrics(selected, threshold)))
        print('Verified and analyzed', run['run'], flush=True)
    summary = []
    for model, strategy, mode, subset in sorted({(r['model'],r['strategy'],r['mode'],r['subset']) for r in rows}):
        group = [r for r in rows if (r['model'],r['strategy'],r['mode'],r['subset'])==(model,strategy,mode,subset)]
        assert len(group)==3
        entry = dict(model=model,strategy=strategy,mode=mode,subset=subset,n=group[0]['n'])
        for key in ('macro_f1','hate_precision','hate_recall','false_positive_rate','average_precision'):
            entry[key+'_mean'] = statistics.mean(r[key] for r in group)
            entry[key+'_sd'] = statistics.stdev(r[key] for r in group)
        summary.append(entry)
    counts = dict(test_examples=len(data['test']), overlap_test_rows=len(overlap),
                  overlap_unique_texts=len({data['test'][i]['text'] for i in overlap}),
                  overlap_non_hate=sum(data['test'][i]['label']==0 for i in overlap),
                  overlap_hate=sum(data['test'][i]['label']==1 for i in overlap),
                  overlap_with_opposite_training_label=sum(r['opposite_label_in_train'] for r in membership),
                  remaining_test_rows=len(data['test'])-len(overlap))
    args.output_dir.mkdir(parents=True)
    write(args.output_dir/'overlap_membership.csv', membership)
    write(args.output_dir/'metrics_per_run.csv', rows)
    write(args.output_dir/'metric_summary.csv', summary)
    note = ('Post-hoc supplementary analysis prompted by the generalization audit. '
            'Exact raw text equality only: no normalization or fuzzy matching. '
            'The official full-test results remain primary. No checkpoints or thresholds were changed. '
            'Subset results have different class composition and do not isolate a causal overlap effect. '
            'All 36 full-test metric rows reproduce the original evaluation within 1e-10.')
    (args.output_dir/'manifest.json').write_text(json.dumps(dict(counts=counts,notes=note,input_sha256=hashes),indent=2)+'\n')
    lines = [note, '', json.dumps(counts, indent=2), '', 'Tuned macro-F1: full test -> excluding train overlap (mean %, three seeds)']
    for model in ('bert','hatebert'):
        for strategy in ('unweighted','weighted','oversampling'):
            selected = {r['subset']:r for r in summary if r['model']==model and r['strategy']==strategy and r['mode']=='tuned'}
            lines.append(f"{model} {strategy}: {100*selected['full_test']['macro_f1_mean']:.2f} -> {100*selected['no_train_overlap']['macro_f1_mean']:.2f}")
    (args.output_dir/'summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
