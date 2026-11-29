"""Verify frozen prediction outputs and summarize results without model inference."""
import argparse,csv,json,hashlib,statistics
from pathlib import Path
from collections import defaultdict

METRICS=['macro_f1','hate_precision','hate_recall','false_positive_rate','average_precision']
STRATEGIES=['unweighted','weighted','oversampling']
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(rows,keys,values):
 groups=defaultdict(list)
 for r in rows:groups[tuple(r[k] for k in keys)].append(r)
 out=[]
 for key,rs in sorted(groups.items()):
  assert len(rs)==3
  for metric in values:
   vs=[float(r[metric])*100 for r in rs if r[metric] not in ('',None)]
   out.append(dict(zip(keys,key),metric=metric,n_seeds=len(vs),mean=statistics.mean(vs) if vs else '',sd=statistics.stdev(vs) if len(vs)>1 else ''))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 if a.output_dir.exists():raise SystemExit('Refusing to overwrite existing analysis.')
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from sklearn.metrics import f1_score,precision_score,recall_score,average_precision_score,precision_recall_curve,confusion_matrix
 complete=json.loads((a.input/'COMPLETE.json').read_text());assert complete['completed_runs']==18 and not complete['smoke']
 config=json.loads((a.input/'evaluation_config.json').read_text())
 metrics=read(a.input/'metrics.csv');trans=read(a.input/'transitions.csv')
 assert len(metrics)==len(trans)==108
 scores={};inputs=[a.input/'metrics.csv',a.input/'transitions.csv',a.input/'evaluation_config.json',a.input/'COMPLETE.json']
 for run in config['runs']:
  folder=a.input/run['run'];full=read(folder/'full_test_scores.csv');pairs=read(folder/'paired_scores.csv')
  assert len(full)==2970 and len(pairs)==200
  assert len({r['test_index'] for r in full})==2970 and len({r['test_index'] for r in pairs})==200
  lookup={r['test_index']:r for r in full}
  for r in pairs:
   assert r['label']==lookup[r['test_index']]['label']
   assert abs(float(r['original_score'])-float(lookup[r['test_index']]['hate_score']))<=1e-4
  scores[run['run']]={'full_test':([int(r['label']) for r in full],[float(r['hate_score']) for r in full]),'paired_original':([int(r['label']) for r in pairs],[float(r['original_score']) for r in pairs]),'paired_modified':([int(r['label']) for r in pairs],[float(r['modified_score']) for r in pairs])}
  inputs.extend([folder/'full_test_scores.csv',folder/'paired_scores.csv'])
 for r in metrics:
  y,s=scores[r['run']][r['dataset']];pred=[int(v>=float(r['threshold'])) for v in s]
  tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
  check=dict(macro_f1=f1_score(y,pred,average='macro'),hate_precision=precision_score(y,pred,zero_division=0),hate_recall=recall_score(y,pred),false_positive_rate=fp/(fp+tn),average_precision=average_precision_score(y,s),tn=tn,fp=fp,fn=fn,tp=tp)
  for k,v in check.items():assert abs(float(r[k])-v)<1e-10,(r['run'],k)
 for r in trans:
  y,o=scores[r['run']]['paired_original'];_,m=scores[r['run']]['paired_modified'];t=float(r['threshold'])
  indices=[i for i,v in enumerate(y) if r['group']=='all' or v==({'hate':1,'non_hate':0}[r['group']])]
  cc=ci=ic=ii=0
  for i in indices:
   before=(o[i]>=t)==bool(y[i]);after=(m[i]>=t)==bool(y[i])
   cc+=before and after;ci+=before and not after;ic+=not before and after;ii+=not before and not after
  for k,v in dict(n=len(indices),flips=ci+ic,correct_to_correct=cc,correct_to_incorrect=ci,incorrect_to_correct=ic,incorrect_to_incorrect=ii,originally_correct=cc+ci,originally_incorrect=ic+ii).items():assert int(r[k])==v
  for k,v in dict(flip_rate=(ci+ic)/len(indices),break_rate=ci/(cc+ci) if cc+ci else None,repair_rate=ic/(ic+ii) if ic+ii else None).items():
   assert (r[k]=='') if v is None else abs(float(r[k])-v)<1e-10
 out=a.output_dir;out.mkdir(parents=True)
 agg=summarize(metrics,['model','strategy','mode','dataset'],METRICS);write(out/'metric_summary.csv',agg)
 index={(r['model'],r['strategy'],r['seed'],r['mode'],r['dataset']):r for r in metrics}
 deltas=[];robust=[];threshold=[];interaction=[]
 for r in metrics:
  key=(r['model'],r['strategy'],r['seed'],r['mode'],r['dataset'])
  if r['mode']=='tuned' and r['strategy']!='unweighted':
   base=index[(r['model'],'unweighted',r['seed'],'tuned',r['dataset'])]
   deltas.append({**{k:r[k] for k in ['model','strategy','seed','dataset']},**{k:float(r[k])-float(base[k]) for k in METRICS}})
  if r['dataset']=='paired_modified':
   original=index[(*key[:4],'paired_original')]
   robust.append({**{k:r[k] for k in ['model','strategy','seed','mode']},**{k:float(r[k])-float(original[k]) for k in METRICS}})
   if r['mode']=='tuned' and r['strategy']!='unweighted':
    bm=index[(r['model'],'unweighted',r['seed'],'tuned','paired_modified')];bo=index[(r['model'],'unweighted',r['seed'],'tuned','paired_original')]
    interaction.append({**{k:r[k] for k in ['model','strategy','seed']},**{k:(float(r[k])-float(original[k]))-(float(bm[k])-float(bo[k])) for k in METRICS}})
  if r['mode']=='tuned':
   default=index[(*key[:3],'default',key[4])]
   threshold.append({**{k:r[k] for k in ['model','strategy','seed','dataset']},**{k:float(r[k])-float(default[k]) for k in METRICS}})
 for name,rows,keys in [('balancing_deltas',deltas,['model','strategy','dataset']),('robustness_deltas',robust,['model','strategy','mode']),('threshold_deltas',threshold,['model','strategy','dataset']),('robustness_interactions',interaction,['model','strategy'])]:
  write(out/f'{name}_per_seed.csv',rows);write(out/f'{name}_summary.csv',summarize(rows,keys,METRICS))
 ts=summarize(trans,['model','strategy','mode','group'],['flip_rate','break_rate','repair_rate']);write(out/'transition_rate_summary.csv',ts)
 colors={'unweighted':'#295b9b','weighted':'#d16c22','oversampling':'#21845d'}
 fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
 for i,model in enumerate(['bert','hatebert']):
  for j,seed in enumerate([42,123,999]):
   ax=axes[i,j]
   for strategy in STRATEGIES:
    run=next(r for r in config['runs'] if r['model']==model and r['seed']==seed and r['strategy']==strategy)
    y,s=scores[run['run']]['full_test'];precision,recall,_=precision_recall_curve(y,s)
    ax.step(recall,precision,where='post',color=colors[strategy],label=f'{strategy} (AP {average_precision_score(y,s):.3f})')
    pred=np.asarray(s)>=run['tuned_threshold'];ax.scatter(recall_score(y,pred),precision_score(y,pred),color=colors[strategy],s=25,zorder=4)
   ax.axhline(sum(y)/len(y),ls=':',color='gray',lw=1);ax.set_title(f'{model.upper()}, seed {seed}');ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.legend(fontsize=8);ax.grid(alpha=.15)
   if i==1:ax.set_xlabel('Hate-class recall')
   if j==0:ax.set_ylabel('Hate-class precision')
 fig.suptitle('Full-test precision–recall curves; dots mark frozen tuned thresholds')
 fig.tight_layout();fig.savefig(out/'test_pr_comparisons.png',dpi=180);fig.savefig(out/'test_pr_comparisons.pdf');plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,metric,title in zip(axes,['macro_f1','false_positive_rate'],['Change in macro-F1','Change in false-positive rate']):
  rs=summarize(robust,['model','strategy','mode'],[metric]);rs=[r for r in rs if r['mode']=='tuned']
  ax.bar(range(6),[r['mean'] for r in rs],yerr=[r['sd'] for r in rs],capsize=4,color=[colors[r['strategy']] for r in rs]);ax.axhline(0,color='black',lw=.7)
  ax.set_xticks(range(6),[r['model']+'\n'+r['strategy'] for r in rs],rotation=30,ha='right',fontsize=8);ax.set_ylabel('Modified − original (percentage points)');ax.set_title(title)
 fig.suptitle('Paired synonym effects at frozen tuned thresholds (mean ± sample SD)');fig.tight_layout();fig.savefig(out/'robustness_changes.png',dpi=180);fig.savefig(out/'robustness_changes.pdf');plt.close(fig)
 lines=['FINAL TEST ANALYSIS','All saved metrics and transition counts independently recomputed from prediction files.','Means and sample standard deviations across three seeds; percentages or percentage-point differences.','No training, selection or threshold changes.','']
 for model in ['bert','hatebert']:
  for strategy in STRATEGIES:
   values={r['metric']:r for r in agg if r['model']==model and r['strategy']==strategy and r['mode']=='tuned' and r['dataset']=='full_test'}
   lines.append(model+' '+strategy+': '+', '.join(f'{k} {values[k]["mean"]:.2f} ± {values[k]["sd"]:.2f}' for k in METRICS))
 lines+=['','ROBUSTNESS (tuned):']
 for r in summarize(robust,['model','strategy','mode'],['macro_f1']):
  if r['mode']=='tuned':lines.append(f'{r["model"]} {r["strategy"]}: ΔF1 {r["mean"]:+.2f} ± {r["sd"]:.2f} pp')
 (out/'summary.txt').write_text('\n'.join(lines)+'\n')
 (out/'analysis_manifest.json').write_text(json.dumps({'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'metrics_verified':108,'transition_rows_verified':108,'aggregation':'mean and sample SD; rates multiplied by 100; missing conditional rates excluded with n_seeds reported'},indent=2)+'\n')
 print('\n'.join(lines));print('Saved:',out)
if __name__=='__main__':main()
