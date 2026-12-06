"""Offline consistency checks for published aggregates, not a raw-data replication."""
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

STRATEGIES = ('direct_answer', 'single_call_abstention', 'retrieval_score_abstention', 'separate_judge_then_answer')
CONTEXT = ('sufficient', 'insufficient', 'uncertain')
WAVES = ('initial', 'extension')

def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    count = 0
    def check(condition, message):
        nonlocal count
        count += 1
        if not condition:
            raise ValueError(message)
    def close(a, b, message):
        check(isfinite(a) and isfinite(b) and isclose(a, b, abs_tol=1e-12), message)
    check(manifest['schema_version'] == 1 and manifest['data_kind'] == 'observed_aggregate', 'aggregate kind/version')
    tables = {}
    for name, receipt in manifest['files'].items():
        check(Path(name).name == name, 'unexpected evidence path')
        blob = (directory / name).read_bytes()
        check(hashlib.sha256(blob).hexdigest() == receipt['sha256'], 'file digest mismatch: ' + name)
        if name.endswith('.csv'):
            rows = list(csv.DictReader(blob.decode().splitlines()))
            check(len(rows) == receipt['rows'], 'row count: ' + name)
            tables[name] = rows
    def index(rows, keys, expected):
        result = {tuple(r[k] for k in keys): r for r in rows}
        check(len(result) == len(rows) and set(result) == set(expected), 'missing/duplicate table cells')
        return result
    def integer(row, key):
        raw = row[key]; value = int(raw)
        check(str(value) == str(raw) and value >= 0, 'invalid count: ' + key)
        return value
    groups = index(tables['search_groups.csv'], ('group', 'wave'), [(str(g), w) for g in range(1,5) for w in WAVES])
    populations = {}
    for (g,w), r in groups.items():
        n=integer(r,'population_n'); populations[g]=n
        check(integer(r,'reviewed_n') == sum(integer(r,k) for k in CONTEXT), 'review group tally')
        check(int(r['original_answerable']) == (g in ('1','3')) and int(r['source_in_top3']) == (g in ('1','2')), 'group definition')
        check(n == int(groups[g,'initial']['population_n']), 'population varies by wave')
    check(sum(populations.values()) == manifest['question_count'], 'population total')
    check(sum(int(r['reviewed_n']) for r in groups.values()) == manifest['context_review_questions'], 'context review total')
    scores = index(tables['original_scores_by_group.csv'], ('group','strategy'), [(str(g),s) for g in range(1,5) for s in STRATEGIES])
    overall = index(tables['overall_original_scores.csv'], ('strategy',), [(s,) for s in STRATEGIES])
    for (g,s),r in scores.items():
        n=integer(r,'n'); a=integer(r,'answered'); h=integer(r,'abstained'); e=integer(r,'errors'); exact=integer(r,'exact')
        check(n == populations[g] and a+h+e==n, 'strategy action partition')
        check(exact <= n and 0<=float(r['char_f1'])<=1, 'score range')
        close(float(r['em']),exact/n,'group EM')
        if g in ('2','4'):
            check(exact==h,'original unanswerable gives exact credit only for abstention')
            close(float(r['char_f1']),h/n,'original unanswerable F1')
        else: check(exact<=a,'original answerable exact exceeds responses')
    for s in STRATEGIES:
        r=overall[s,]; n=integer(r,'n')
        for k in ('n','answered','abstained','errors','exact'):
            check(integer(r,k)==sum(int(scores[str(g),s][k]) for g in range(1,5)), 'overall/group '+k)
        close(float(r['em']),int(r['exact'])/n,'overall EM')
        close(float(r['char_f1']),sum(float(scores[str(g),s]['char_f1'])*int(scores[str(g),s]['n']) for g in range(1,5))/n,'overall/group F1')
        check(float(r['post_retrieval_mean_ms'])>=0,'latency')
    b,d=STRATEGIES[1],STRATEGIES[3]
    paired=index(tables['paired_447.csv'],('B','D'),[(x,y) for x in ('answer','abstain','error') for y in ('answer','abstain','error')])
    check(sum(int(r['n']) for r in paired.values())==populations['1'],'paired cohort')
    for r in paired.values():
        check(sum(integer(r,k) for k in ('both_exact','only_B_exact','only_D_exact','neither_exact'))==integer(r,'n'),'paired correctness partition')
        check(int(r['B_exact'])==int(r['both_exact'])+int(r['only_B_exact']),'B exact partition')
        check(int(r['D_exact'])==int(r['both_exact'])+int(r['only_D_exact']),'D exact partition')
        check(int(r['exact_B_minus_D'])==int(r['B_exact'])-int(r['D_exact']),'paired direction')
    for axis,s in [('B',b),('D',d)]:
        for state,key in [('answer','answered'),('abstain','abstained'),('error','errors')]:
            check(sum(int(r['n']) for r in paired.values() if r[axis]==state)==int(scores['1',s][key]),'paired margins')
        check(sum(int(r[axis+'_exact']) for r in paired.values())==int(scores['1',s]['exact']),'paired exact total')
    actions=index(tables['context_actions.csv'],('wave','context','strategy'),[(w,c,s) for w in WAVES for c in CONTEXT for s in STRATEGIES])
    for (w,c,s),r in actions.items():
        n=integer(r,'n')
        check(n==sum(int(groups[str(g),w][c]) for g in range(1,5)), 'context conditional denominator')
        check(sum(integer(r,k) for k in ('answered','abstained','errors'))==n, 'context actions partition')
    accuracy=index(tables['sufficient_original_answerable.csv'],('wave','strategy'),[(w,s) for w in WAVES for s in STRATEGIES])
    for (w,s),r in accuracy.items():
        check(integer(r,'n')==sum(int(groups[g,w]['sufficient']) for g in ('1','3')),'sufficient answerable denominator')
        check(sum(integer(r,k) for k in ('answered','abstained','errors'))==int(r['n']),'sufficient actions')
        check(integer(r,'exact')<=int(r['answered']),'exact vs response')
    grounding=index(tables['answer_grounding.csv'],('wave','strategy'),[(w,s) for w in WAVES for s in STRATEGIES[1:]])
    for (w,s),r in grounding.items():
        n=integer(r,'questions'); a=integer(r,'answered'); h=integer(r,'unsupported')
        check(a==sum(integer(r,k) for k in ('grounded','unsupported','uncertain')) and a<=n,'grounding partition')
        close(float(r['unsupported_per_question']),h/n,'question denominator')
        close(float(r['unsupported_per_answer']),h/a,'answer denominator')
        if w=='initial':check(a==sum(int(actions[w,c,s]['answered']) for c in CONTEXT),'initial grounded response scope')
    check(sum(int(grounding[w,b]['questions']) for w in WAVES)==manifest['answer_review_questions'],'answer review question total')
    contrasts=index(tables['grounding_contrasts.csv'],('wave','comparison','denominator'),[(w,p,z) for w in WAVES for p in ('D-C','B-D') for z in ('question','answered')])
    symbols=dict(zip('ABCD',STRATEGIES))
    for (w,p,z),r in contrasts.items():
        lhs,rhs=map(symbols.get,p.split('-')); field='unsupported_per_question' if z=='question' else 'unsupported_per_answer'
        close(float(r['difference']),float(grounding[w,lhs][field])-float(grounding[w,rhs][field]),'contrast direction/denominator')
        check(float(r['lower_95'])<=float(r['upper_95']),'CI ordering')
        check(integer(r,'valid_draws')+integer(r,'zero_denominator_draws')==integer(r,'draws'),'bootstrap availability')
    agreement={}
    matrices=tables['initial_agreement_matrix.csv']
    for phase,labels in [('context',CONTEXT),('answer',('grounded','unsupported','uncertain'))]:
        rows=index([r for r in matrices if r['phase']==phase],('author_label','independent_label'),[(x,y) for x in labels for y in labels])
        n=sum(integer(r,'count') for r in rows.values()); same=sum(int(rows[l,l]['count']) for l in labels)
        expected=sum(sum(int(rows[x,y]['count']) for y in labels)*sum(int(rows[y,x]['count']) for y in labels) for x in labels)
        kappa=(n*same-expected)/(n*n-expected) if n*n!=expected else None
        check(n==manifest['independent_context_questions' if phase=='context' else 'independent_unique_answers'],'independent unit count')
        agreement[phase]={'n':n,'agree_n':same,'kappa':kappa}
    intervals=json.loads((directory/'paired_447_interval.json').read_text())
    check(intervals['questions']==populations['1'] and intervals['clusters']<=populations['1'],'interval cohort')
    for metric in ('em','char_f1'):
        close(intervals['metrics'][metric]['point'],float(scores['1',b][metric])-float(scores['1',d][metric]),'447 interval point')
    return {'checks':count,'verified':'aggregate consistency only','questions':manifest['question_count'],'agreement':agreement}
