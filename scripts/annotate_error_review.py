"""Materialize explicitly AI-authored qualitative notes; never modify gold labels."""
import csv,json,hashlib,collections,argparse
from pathlib import Path
NOTES={
0:('political_discussion','Insults politicians and uses political hashtags; the visible targets are named public figures.'),
8:('political_discussion','Accuses an unspecified man of lying and includes a wall hashtag; referent requires conversation context.'),
10:('interpersonal_profanity','Gaming dispute with direct profanity; target identity is not established by the visible text.'),
11:('interpersonal_profanity','Basketball dispute includes racial and gendered epithets; non-hate gold label must not be read as harmlessness.'),
14:('exclusionary_rhetoric','Calls to ban a religious group and send people back despite non-hate label; requires task-scope/context review, not automatic relabeling.'),
15:('political_discussion','Thanks politicians for an appointment and appends a wall hashtag.'),
24:('exclusionary_rhetoric','Crime-victim memorial appeal links immigration to killing and advocates a wall; boundary between policy rhetoric and group hostility requires review.'),
25:('political_discussion','Praises a television show and speakers with a wall hashtag.'),
29:('political_discussion','Partisan political slogan collection, including immigration-related hashtags.'),
31:('interpersonal_profanity','Sexual/relationship statement uses derogatory gendered terms; target and conversational intent are unspecified.'),
33:('political_discussion','Calls for imprisonment of unspecified political targets and appends immigration-related hashtags.'),
35:('political_discussion','Discusses funding for a border wall.'),
36:('interpersonal_profanity','Direct body-shaming with gendered insults; illustrates that a non-hate gold label can contain abuse.'),
39:('political_discussion','Advocates voter ID and immigration enforcement at polling stations.'),
41:('interpersonal_profanity','Short confrontational insult; target and wider exchange are missing.'),
42:('interpersonal_profanity','List of derogatory terms with no visible referent or broader context.'),
48:('informal_or_affiliative_profanity','Hyperbolic fandom support with profanity and self-directed violent imagery.'),
52:('exclusionary_rhetoric','Negative country generalization tied to violent crime and border policy; non-hate label does not establish benign content.'),
58:('interpersonal_profanity','Rejects sexual advances using racial and gendered epithets; conversational and speaker context is unavailable.'),
61:('political_discussion','Insults political figures and includes a wall hashtag.'),
2457:('reported_or_quoted_abuse','Reports being called abusive names rather than plainly directing those names at another person; hate gold label retained.'),
19:('exclusionary_rhetoric','Predicts riots with a send-them-home hashtag; target is implicit and context-dependent.'),
27:('informal_or_affiliative_profanity','Encouraging wishes and apparent affection coexist with strong insults; intent cannot be settled from text alone.'),
117:('exclusionary_rhetoric','Moves from a reported attack to general claims about rescued people and calls for expulsion.'),
2772:('exclusionary_rhetoric','Complex geopolitical argument contains a derogatory refugee compound and several group references.'),
2800:('reported_or_quoted_abuse','Reports an earlier insult within a visibly truncated exchange.'),
434:('exclusionary_rhetoric','Contrasts legal immigration with alleged border violations and calls to send people back.'),
1150:('exclusionary_rhetoric','Conspiracy allegation about protests includes a derogatory refugee compound.'),
1622:('reported_or_quoted_abuse','Quotes violent misogynistic lyrics while commenting on an artist; quotation versus endorsement requires context.'),
1689:('exclusionary_rhetoric','Calls for removal and reporting of undocumented people.'),
2225:('exclusionary_rhetoric','Attributes identity theft and targeting children to a broad immigration-status group.'),
2744:('exclusionary_rhetoric','Political argument uses a derogatory refugee compound; syntax and attribution complicate interpretation.'),
1311:('reported_or_quoted_abuse','Quotes violent misogynistic lyrics in commentary on an artist; similar wording also occurs in another selected example.'),
1519:('informal_or_affiliative_profanity','Threatening phrase mixed with a kissing emoji; possible banter but intent remains uncertain.'),
1970:('interpersonal_profanity','Direct insult containing ableist and gendered epithets while defending another person.'),
2770:('reported_or_quoted_abuse','Discussion of platform moderation lists prohibited swear words and ends with an insult.'),
382:('exclusionary_rhetoric','Links refugees and undocumented immigrants to sexual violence and blame.'),
1727:('interpersonal_profanity','Insults a named person in entertainment commentary; gendered abuse is explicit.'),
227:('political_discussion','Political campaign promise and immigration-policy demands; assigned hate label retained.'),
268:('interpersonal_profanity','Question and answer characterize a named woman using a gendered insult; visible text is incomplete.')}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 if a.output_dir.exists():raise SystemExit('Output already exists')
 source=a.analysis_dir/'error_review_template.csv';rows=list(csv.DictReader(source.open()))
 assert {int(r['test_index']) for r in rows}==set(NOTES)
 for r in rows:
  category,note=NOTES[int(r['test_index'])];r['review_category']=category;r['review_notes']=note;r['review_author']='AI assistant';r['human_review_status']='not reviewed';r['gold_label_changed']='false'
 a.output_dir.mkdir(parents=True)
 with (a.output_dir/'ai_error_review.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 counts=collections.Counter((r['error_type'],r['review_category']) for r in rows)
 with (a.output_dir/'sample_category_counts.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['error_type','category','count_in_selected_sample']);w.writerows((*k,v) for k,v in sorted(counts.items()))
 fliprows=list(csv.DictReader((a.analysis_dir/'prediction_flips.csv').open()));groups=collections.defaultdict(list)
 for r in fliprows:
  if r['mode']=='tuned':groups[r['example_id']].append(r)
 out=[]
 for key,rs in sorted(groups.items()):
  r=rs[0];out.append(dict(example_id=key,label=r['label'],original_word=r['original_word'],replacement_word=r['replacement_word'],flipping_runs=len(rs),correct_to_incorrect=sum(x['transition']=='correct_to_incorrect' for x in rs),incorrect_to_correct=sum(x['transition']=='incorrect_to_correct' for x in rs),original_text=r['original_text'],modified_text=r['modified_text']))
 with (a.output_dir/'unique_tuned_flip_cases.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 (a.output_dir/'manifest.json').write_text(json.dumps(dict(author='AI assistant',human_reviewed=False,gold_labels_changed=False,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sampling='20 errors per gold class, descending number of tuned runs with errors, test-index tie break; not random or representative'),indent=2)+'\n')
 print(dict(counts))
if __name__=='__main__':main()
