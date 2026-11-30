"""Descriptive post-hoc error analysis of frozen predictions; no model selection."""
import argparse,csv,json,hashlib,collections,statistics
from pathlib import Path

def read(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--repo',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--dataset-cache',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
 a=p.parse_args()
 if a.output_dir.exists():raise SystemExit('Refusing to overwrite existing results')
 import pyarrow as pa
 with pa.memory_map(str(a.dataset_cache/'tweet_eval-test.arrow'),'r') as f:data=pa.ipc.open_stream(f).read_all().to_pylist()
 config=json.loads((a.evaluation/'evaluation_config.json').read_text());assert len(config['runs'])==18 and not config['smoke']
 pairpath=a.repo/'protocols/frozen_robustness_test/accepted_pairs.csv'
 pairs={r['example_id']:r for r in read(pairpath)};assert len(pairs)==200
 transitions={(r['run'],r['mode'],r['group']):r for r in read(a.evaluation/'transitions.csv')}
 votes=collections.defaultdict(list);flips=[];confusions=[];class_changes=[];hashes={}
 for run in config['runs']:
  name=run['run'];fullpath=a.evaluation/name/'full_test_scores.csv';pairscorepath=a.evaluation/name/'paired_scores.csv'
  full=read(fullpath);paired=read(pairscorepath);assert len(full)==2970 and len(paired)==200
  for path in (fullpath,pairscorepath):hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
  for mode in ('default','tuned'):
   threshold=run[mode+'_threshold'];counts=collections.Counter()
   for i,r in enumerate(full):
    label=int(r['label']);assert i==int(r['test_index']) and label==data[i]['label']
    pred=int(float(r['hate_score'])>=threshold);kind=('TP' if pred else 'FN') if label else ('FP' if pred else 'TN');counts[kind]+=1
    if mode=='tuned':votes[i].append((name,int(pred!=label)))
   confusions.append(dict(model=run['model'],strategy=run['strategy'],seed=run['seed'],mode=mode,threshold=threshold,**{k:counts[k] for k in ('TN','FP','FN','TP')}))
   cc={label:collections.Counter() for label in (0,1)}
   for r in paired:
    pair=pairs[r['example_id']];i=int(r['test_index']);label=int(r['label']);assert i==int(pair['test_index']) and label==int(pair['label']) and pair['original_text']==data[i]['text']
    assert abs(float(r['original_score'])-float(full[i]['hate_score']))<=1e-4
    before=int(float(r['original_score'])>=threshold);after=int(float(r['modified_score'])>=threshold)
    transition=('correct' if before==label else 'incorrect')+'_to_'+('correct' if after==label else 'incorrect');cc[label][transition]+=1
    if before!=after:flips.append(dict(model=run['model'],strategy=run['strategy'],seed=run['seed'],mode=mode,threshold=threshold,example_id=r['example_id'],test_index=i,label=label,transition=transition,original_prediction=before,modified_prediction=after,original_score=r['original_score'],modified_score=r['modified_score'],original_word=pair['original_word'],replacement_word=pair['replacement_word'],original_text=pair['original_text'],modified_text=pair['modified_text']))
   for label,group in ((0,'non_hate'),(1,'hate')):
    counter=cc[label];old=transitions[name,mode,group];n=sum(counter.values());assert n==int(old['n'])
    for key in ('correct_to_correct','correct_to_incorrect','incorrect_to_correct','incorrect_to_incorrect'):assert counter[key]==int(old[key])
    class_changes.append(dict(model=run['model'],strategy=run['strategy'],seed=run['seed'],mode=mode,label=label,n=n,flips=counter['correct_to_incorrect']+counter['incorrect_to_correct'],correct_to_incorrect=counter['correct_to_incorrect'],incorrect_to_correct=counter['incorrect_to_correct']))
  print('Checked',name,flush=True)
 cases=[]
 for i,v in votes.items():
  errors=sum(e for _,e in v);assert len(v)==18
  cases.append(dict(test_index=i,label=data[i]['label'],error_type='false_positive' if data[i]['label']==0 else 'false_negative',errors_across_18_runs=errors,text=data[i]['text'],runs_with_error=';'.join(name for name,e in v if e)))
 cases.sort(key=lambda r:(-r['errors_across_18_runs'],r['test_index']))
 review=[]
 for label in (0,1):
  for r in [r for r in cases if r['label']==label and r['errors_across_18_runs']>0][:20]:review.append(dict(**r,review_category='',review_notes=''))
 summary=['ERROR ANALYSIS OF FROZEN PREDICTIONS','', 'Descriptive, post-hoc analysis. Primary models and thresholds are unchanged.', 'Consensus counts describe 18 correlated model runs, not 18 independent annotators.', 'Review examples: first 20 per label ranked by error count, with test index breaking ties.', 'Human review categories are intentionally blank; model errors are relative to dataset labels.', 'All class-specific transition counts match the original evaluation.', '']
 for label in (0,1):
  selected=[r for r in cases if r['label']==label];summary.append(f"Label {label}: {sum(r['errors_across_18_runs']==18 for r in selected)} of {len(selected)} examples misclassified by all 18 tuned configurations.")
 tuned=[r for r in flips if r['mode']=='tuned'];summary+=['',f"Tuned prediction flips: {len(tuned)} run-example events affecting {len({r['example_id'] for r in tuned})} unique paired examples."]
 for label in (0,1):
  subset=[r for r in tuned if r['label']==label];summary.append(f"Label {label}: {len(subset)} flip events; {sum(r['transition']=='correct_to_incorrect' for r in subset)} correct-to-incorrect; {sum(r['transition']=='incorrect_to_correct' for r in subset)} incorrect-to-correct.")
 a.output_dir.mkdir(parents=True)
 for filename,rows in [('confusion_counts.csv',confusions),('class_transition_counts.csv',class_changes),('prediction_flips.csv',flips),('test_error_consensus.csv',cases),('error_review_template.csv',review)]:write(a.output_dir/filename,rows)
 (a.output_dir/'summary.txt').write_text('\n'.join(summary)+'\n')
 hashes[str(pairpath)]=hashlib.sha256(pairpath.read_bytes()).hexdigest()
 (a.output_dir/'manifest.json').write_text(json.dumps(dict(post_hoc=True,selection='All predictions; review sample sorted by error count then test index within each label',input_sha256=hashes),indent=2)+'\n')
 print('\n'.join(summary))
if __name__=='__main__':main()
