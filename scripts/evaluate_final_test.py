"""Evaluate the frozen test protocol. Smoke mode uses synthetic text only."""
import argparse
import csv
import gc
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from evaluate_robustness_pilot import metrics, transitions, read_csv, write_csv


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    frozen = root / 'protocols/frozen_robustness_test'
    manifest = json.loads((frozen/'manifest.json').read_text())
    for name, value in manifest['output_sha256'].items():
        assert sha(frozen/name) == value, f'Changed frozen output: {name}'
    for name, value in manifest['source_sha256'].items():
        assert sha(root/name) == value, f'Changed freeze source: {name}'
    config_path = root/'protocols/final_evaluation/frozen_configurations.json'
    config = json.loads(config_path.read_text())
    for name, value in config['source_hashes'].items():
        assert sha(root/'results'/name) == value, f'Changed model metadata: {name}'
    pairs = read_csv(frozen/'accepted_pairs.csv')
    assert len(pairs) == 200 and len({r['example_id'] for r in pairs}) == 200
    assert sum(int(r['label']) for r in pairs) == 100
    data = sorted(read_csv(root/'results/robustness_test_annotations/candidate_order.csv'), key=lambda r:int(r['test_index']))
    assert [int(r['test_index']) for r in data] == list(range(2970))
    payload = json.dumps([{'text':r['original_text'], 'label':int(r['label'])} for r in data], ensure_ascii=False, separators=(',', ':'))
    assert hashlib.sha256(payload.encode()).hexdigest() == manifest['test_sha256']
    for pair in pairs:
        row = data[int(pair['test_index'])]
        assert all(pair[k] == row[k] for k in ['example_id','label','original_text'])
    runs = config['runs']
    expected = {(m,s,n) for m in ['bert','hatebert'] for s in ['unweighted','weighted','oversampling'] for n in [42,123,999]}
    assert len(runs) == 18 and {(r['model'],r['strategy'],r['seed']) for r in runs} == expected
    for run in runs:
        assert run['max_length'] == 128 and run['default_threshold'] == .5
        assert 0 <= run['tuned_threshold'] <= 1
        for file in ['model.safetensors','config.json','tokenizer_config.json']:
            assert (root/run['checkpoint']/file).is_file(), f'Missing {file}: {run["run"]}'
    return pairs, data, runs, {'pair_manifest':sha(frozen/'manifest.json'), 'configurations':sha(config_path)}


def evaluate_scores(labels, scores, threshold):
    from sklearn.metrics import average_precision_score
    result = metrics(labels, [int(s >= threshold) for s in scores])
    result['average_precision'] = float(average_precision_score(labels, scores))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    print('Verifying frozen annotations, dataset hash, thresholds and checkpoint locations...', flush=True)
    pairs, data, runs, hashes = validate(root)
    print('Verified 200 pairs, 2,970 test examples and 18 frozen configurations.', flush=True)
    if args.check_only:
        return
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; do not silently change the frozen device.')
    out = args.output_dir or root/'results'/f"{'smoke_final' if args.smoke else 'final_test'}_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        raise RuntimeError('Output already exists; refusing to overwrite.')
    out.mkdir(parents=True)
    selected = [next(r for r in runs if r['model'] == m) for m in ['bert','hatebert']] if args.smoke else runs
    provenance = dict(smoke=args.smoke, split='synthetic' if args.smoke else 'test', input_hashes=hashes,
                      runs=selected, device='mps', batch_size=1, max_length=128, attention='eager',
                      torch_version=torch.__version__, transformers_version=transformers.__version__,
                      script_sha256=sha(Path(__file__)), helper_sha256=sha(Path(__file__).with_name('evaluate_robustness_pilot.py')),
                      threshold_rule='frozen default and validation-tuned; no retuning')
    (out/'evaluation_config.json').write_text(json.dumps(provenance, indent=2)+'\n')
    metric_rows, transition_rows = [], []
    for number, run in enumerate(selected, 1):
        print(f'[{number}/{len(selected)}] Loading {run["run"]}', flush=True)
        checkpoint = root/run['checkpoint']
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True, attn_implementation='eager').to('mps')
        model.eval()
        def score(texts, stage):
            scores = []
            with torch.inference_mode():
                for i, text in enumerate(texts, 1):
                    batch = tokenizer(text, padding=True, truncation=True, max_length=128, return_tensors='pt')
                    value = float(model(**{k:v.to('mps') for k,v in batch.items()}).logits.softmax(-1)[0,1].cpu())
                    assert math.isfinite(value) and 0 <= value <= 1
                    scores.append(value)
                    if i % 250 == 0 or i == len(texts):
                        print(f'  {stage}: {i}/{len(texts)}', flush=True)
            return scores
        if args.smoke:
            scores = score(['The meeting starts today.', 'The meeting begins today.'], 'Synthetic smoke')
            # Exercise output and metric paths without using test predictions.
            evaluate_scores([0,1], scores, .5)
            assert len(transitions([0,1], [0,1], [1,0])) == 3
            (out/f'{run["model"]}_smoke.json').write_text(json.dumps({'finite_scores':True, 'examples':2, 'test_examples_scored':0}))
        else:
            common = {k:run[k] for k in ['model','strategy','seed','run','selected_epoch']}
            full = score([r['original_text'] for r in data], 'Full test')
            original = score([r['original_text'] for r in pairs], 'Original pairs')
            modified = score([r['modified_text'] for r in pairs], 'Modified pairs')
            reference = [full[int(r['test_index'])] for r in pairs]
            gap = max(abs(a-b) for a,b in zip(reference,original))
            assert gap <= 1e-4, 'Original subset scores do not reproduce full-test scores.'
            full_labels = [int(r['label']) for r in data]
            pair_labels = [int(r['label']) for r in pairs]
            run_dir = out/run['run']; run_dir.mkdir()
            write_csv(run_dir/'full_test_scores.csv', [dict(test_index=r['test_index'],example_id=r['example_id'],label=r['label'],hate_score=s) for r,s in zip(data,full)])
            write_csv(run_dir/'paired_scores.csv', [dict(example_id=r['example_id'],test_index=r['test_index'],label=r['label'],original_score=a,modified_score=b) for r,a,b in zip(pairs,original,modified)])
            for mode in ['default','tuned']:
                threshold = run[f'{mode}_threshold']
                op = [int(s>=threshold) for s in original]
                mp = [int(s>=threshold) for s in modified]
                assert op == [int(s>=threshold) for s in reference], 'Original subset predictions differ.'
                for dataset, labels, scores in [('full_test',full_labels,full),('paired_original',pair_labels,original),('paired_modified',pair_labels,modified)]:
                    metric_rows.append(dict(**common,mode=mode,threshold=threshold,dataset=dataset,n=len(labels),**evaluate_scores(labels,scores,threshold)))
                for row in transitions(pair_labels,op,mp):
                    transition_rows.append(dict(**common,mode=mode,threshold=threshold,**row))
            (run_dir/'verification.json').write_text(json.dumps({'original_score_max_difference':gap,'threshold_predictions_match':True}))
            write_csv(out/'metrics.csv',metric_rows)
            write_csv(out/'transitions.csv',transition_rows)
        del model, tokenizer
        gc.collect(); torch.mps.empty_cache()
        print(f'Completed {run["run"]}',flush=True)
    (out/'COMPLETE.json').write_text(json.dumps(dict(smoke=args.smoke,completed_runs=len(selected),test_examples_scored=0 if args.smoke else 2970,accepted_pairs=200),indent=2)+'\n')
    print(f'Finished. Results saved in {out}',flush=True)


if __name__ == '__main__':
    main()
