"""Validate and freeze reviewed test pairs. Does not load models or score data."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)

def write(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, default=Path('protocols/frozen_robustness_test'))
    args = parser.parse_args()
    root = args.repo.resolve()
    annotation = root / 'results/robustness_test_annotations'
    edit_path = annotation / 'batch5/edits_batch5_proposed.csv'
    decision_path = annotation / 'batch5/decisions_batch5_completed.csv'
    order_path = annotation / 'candidate_order.csv'
    initial_manifest = annotation / 'manifest.json'
    protocol_path = root / 'protocols/final_evaluation/evaluation_protocol.txt'
    config_path = root / 'protocols/final_evaluation/frozen_configurations.json'
    fields, edits = read(edit_path)
    decision_fields, decisions = read(decision_path)
    _, order = read(order_path)
    assert len(order) == 2970
    index = {r['example_id']: r for r in order}
    assert len(index) == len(order)
    assert len(edits) == len(decisions) == 628
    assert len({r['example_id'] for r in edits}) == len(edits)
    assert [r['example_id'] for r in edits] == [r['example_id'] for r in decisions]
    initial = json.loads(initial_manifest.read_text())
    assert initial['protocol_sha256'] == digest(protocol_path)
    assert initial['frozen_configurations_sha256'] == digest(config_path)
    config = json.loads(config_path.read_text())
    assert len(config['runs']) == 18
    for name, expected in config['source_hashes'].items():
        assert digest(root / 'results' / name) == expected, f'Changed model metadata: {name}'
    accepted = []
    for e, d in zip(edits, decisions):
        assert e['example_id'] in index
        assert all(e[k] == index[e['example_id']][k] for k in ['example_id','test_index','label','class_rank','original_text']), e['example_id']
        assert d['final_decision'] in ('accept', 'reject')
        assert d['adjudication_notes'].strip(), e['example_id']
        if e['modified_text']:
            a, b = e['original_word'], e['replacement_word']
            assert re.fullmatch(r'\w+', a) and re.fullmatch(r'\w+', b) and a != b
            pattern = r'(?<![\w@#])' + re.escape(a) + r'(?!\w)'
            assert re.sub(pattern, b, e['original_text'], count=1) == e['modified_text'], e['example_id']
            for pattern in (r'\s+', r'[@#]\w+', r'"[^"]*"'):
                assert re.findall(pattern, e['original_text']) == re.findall(pattern, e['modified_text']), e['example_id']
        else:
            assert not e['original_word'] and not e['replacement_word']
        if d['final_decision'] == 'accept':
            assert e['modified_text'] and e['edit_notes'].strip()
            accepted.append(e)
        else:
            assert d['exclusion_reason'].strip()
    class_counts = {}
    for label in ('0', '1'):
        ranks = sorted(int(e['class_rank']) for e in edits if e['label'] == label)
        chosen = [e for e in accepted if e['label'] == label]
        assert ranks == list(range(1, len(ranks) + 1))
        assert len(chosen) == 100
        assert max(int(e['class_rank']) for e in chosen) == max(ranks)
        class_counts[label] = dict(accepted=100, reviewed=len(ranks), rejected=len(ranks)-100, final_rank=max(ranks))
    accepted.sort(key=lambda e: (int(e['label']), int(e['class_rank'])))
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Refusing to overwrite an existing frozen directory.')
    out.mkdir(parents=True, exist_ok=True)
    write(out/'accepted_pairs.csv', fields, accepted)
    write(out/'reviewed_edits.csv', fields, edits)
    write(out/'reviewed_decisions.csv', decision_fields, decisions)
    inputs = [edit_path, decision_path, order_path, initial_manifest, protocol_path, config_path]
    manifest = dict(schema_version=1, split='test', dataset='cardiffnlp/tweet_eval', configuration='hate',
        test_sha256=initial['test_sha256'], accepted_pairs=200, reviewed_candidates=628,
        rejected_candidates=428, classes=class_counts, models=18,
        source_sha256={str(p.relative_to(root)):digest(p) for p in inputs},
        output_sha256={p.name:digest(p) for p in sorted(out.glob('*.csv'))},
        review='AI-assisted proposals, joint consensus review reported by Eldar for Eldar and Lucas; not independent annotation',
        validation='Exact original fields, single-word edits, whitespace, mentions, hashtags and double-quoted spans checked mechanically; semantic equivalence and supplied-label validity rely on human consensus.',
        test_inference_performed_by_this_script=False)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'README.txt').write_text('FROZEN ROBUSTNESS TEST SET\n\n200 accepted pairs: 100 non-hate and 100 hate. All 628 reviewed candidates and their decisions are archived. The candidate order is contiguous within each class and ends at its 100th acceptance.\n\nCommit this directory and the freeze script before test inference. Do not change accepted pairs, checkpoints, thresholds or selection rules in response to test scores. Verify manifest hashes before scoring. Evaluate original and modified versions of this same subset. Keep full-test metrics separate.\n\nProposals were AI-assisted and jointly reviewed by Eldar and Lucas as reported in the conversation. No independent annotation or inter-annotator agreement is claimed. Mechanical checks do not independently prove semantic equivalence or correct labels. The 16-pair validation pilot is excluded.\n')
    print(f'VALIDATED: 200 accepted pairs, 100 per class; 428 rejected; no pending decisions.\nFrozen files: {out}\nNo models loaded or test predictions generated.')

if __name__ == '__main__':
    main()
