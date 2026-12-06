"""Post-feedback human-review aggregation, extracted from the final study analysis.

This module is pure: it neither opens private files nor verifies signed receipts.
Callers must authenticate and freeze source material before providing it here.
Labels are internal codes; public reports use the Korean names documented in
``docs/current_protocol.md``. Synthetic inputs are never observed evidence.
"""
from collections import Counter, defaultdict

PHASES = {'context': ('S', 'I', 'U'), 'answer': ('G', 'H', 'U')}
ACTIONS = ('answer', 'abstain', 'error')
STRATEGIES = ('A', 'B', 'C', 'D')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def ratio(x, n):
    return x / n if n else None

def valid_string(x):
    return isinstance(x, str) and bool(x.strip())

def basis_records(basis):
    questions = {}
    for q in basis['questions']:
        key = q['key']
        require(valid_string(key) and key not in questions and valid_string(q.get('wave')) and q['wave'] != 'all', 'missing or duplicate question key/wave')
        require(type(q['stratum']) is int and q['stratum'] in (1,2,3,4), 'invalid stratum')
        require(set(q['actions']) == set(STRATEGIES) and set(q['actions'].values()) <= set(ACTIONS), 'incomplete question/strategy grid')
        questions[key] = q
    require(questions, 'empty question cohort')
    scopes = {}; answer_parent = {}
    for scope in basis['answer_scopes']:
        name = scope['name']
        keys, arms = scope['parents'], scope['strategies']
        require(valid_string(name) and name not in scopes and keys and len(set(keys)) == len(keys) and set(keys) <= set(questions), 'invalid answer scope')
        require(arms and len(set(arms)) == len(arms) and set(arms) <= set(STRATEGIES), 'invalid answer scope strategies')
        require(len({questions[q]['wave'] for q in keys}) == 1, 'report answer scopes within a single sampling wave')
        require(set(scope['answer_keys']) == set(keys), 'answer scope needs explicit mapping for every parent')
        for key in keys:
            response = scope['answer_keys'][key]
            require(set(response) == set(arms), 'scope strategy mapping incomplete')
            for s, card in response.items():
                if questions[key]['actions'][s] == 'answer':
                    require(valid_string(card), 'response lacks an exact frozen answer key')
                    require(answer_parent.setdefault(card,key) == key, 'same card key attached to different questions')
                else:
                    require(card is None, 'abstention/error cannot have a card')
        scopes[name] = scope
    expected = {'context': set(questions), 'answer': set(answer_parent)}
    targets = basis['independent_targets']
    require(set(targets) == set(PHASES), 'independent target set missing phase')
    for phase in PHASES:
        selected = targets[phase]
        require(isinstance(selected,list) and len(set(selected)) == len(selected) and set(selected) <= expected[phase], 'invalid prespecified independent target')
    return questions, scopes, answer_parent, expected

def gather(roles, expected, targets):
    by_role = {}
    people = {}
    for role, needed in [('author',expected),('independent',targets)]:
        labels = {phase:{} for phase in PHASES}
        ids = set()
        for source in roles[role]:
            for rec in source['rows']:
                phase, key, label = rec['phase'], rec['key'], rec['label']
                require(phase in PHASES and key in needed[phase] and label in PHASES[phase], 'unexpected phase/key/label')
                require(key not in labels[phase], 'duplicate initial judgment; never include repeats or corrections twice')
                require(valid_string(rec.get('reviewer')), 'missing reviewer')
                require(bool(rec.get('evidence')) or valid_string(rec.get('reason')), 'missing human basis')
                ids.add(rec['reviewer']); labels[phase][key] = label
        require(len(ids) <= 1, 'more than one identity in a reviewer role')
        for phase in PHASES:
            require(set(labels[phase]) == set(needed[phase]), 'missing or extra required human judgments for '+role+'/'+phase)
        people[role] = ids
        by_role[role] = labels
    require(not (people['author'] & people['independent']), 'the same person cannot supply independent ratings')
    conflicts = {(phase,key) for phase in PHASES for key,value in by_role['independent'][phase].items() if by_role['author'][phase][key] != value}
    decisions = {}
    for source in roles['agreement']:
        for rec in source['rows']:
            pair = (rec['phase'],rec['key'])
            require(pair in conflicts and pair not in decisions, 'agreement must refer to one actual disagreement')
            require(valid_string(rec.get('reason')), 'missing human discussion reason')
            state = rec['state']
            require(state in {'agreed','unresolved'}, 'agreement state unknown')
            require(rec.get('label') in PHASES[pair[0]] if state=='agreed' else rec.get('label') is None, 'invalid consensus label')
            decisions[pair] = rec['label'] if state=='agreed' else 'unresolved'
    require(set(decisions)==conflicts, 'disagreement needs explicit human decision or explicit unresolved state')
    effective = {phase:dict(by_role['author'][phase]) for phase in PHASES}
    for (phase,key), label in decisions.items():
        effective[phase][key] = label
    by_role['author_with_common_agreement'] = effective
    return by_role, decisions

def agreement_for(phase, keys, reviewer, decisions, parent_of):
    cats = PHASES[phase]; independent = reviewer['independent'][phase]; author = reviewer['author'][phase]
    common = sorted(set(keys) & set(independent))
    tally = Counter((author[k],independent[k]) for k in common)
    n = len(common); same = sum(tally[c,c] for c in cats)
    expected = sum(sum(tally[c,d] for d in cats)*sum(tally[d,c] for d in cats) for c in cats)
    kappa = (n*same-expected)/(n*n-expected) if n and n*n != expected else None
    handled = Counter(decisions[phase,k] for k in common if (phase,k) in decisions)
    return {'common_units':n, 'distinct_parent_questions':len({parent_of[k] for k in common}),
            'matrix_labels':cats, 'matrix_author_rows_independent_cols':[[tally[a,b] for b in cats] for a in cats],
            'agree_n':same, 'agree_fraction':ratio(same,n), 'nominal_kappa':kappa,
            'disagreements':n-same, 'final_labels_for_disagreements':dict(handled)}

def measure_actions(keys, questions, labels):
    classified = [q for q in keys if q in labels]
    rows = []
    for label in ('S','I','U','unresolved'):
        chosen = [q for q in classified if labels[q]==label]
        for s in STRATEGIES:
            tally = Counter(questions[q]['actions'][s] for q in chosen)
            rows.append({'context_label':label,'strategy':s,'denominator':len(chosen),
                         'counts':{v:tally[v] for v in ACTIONS},'fractions':{v:ratio(tally[v],len(chosen)) for v in ACTIONS}})
    paired = []
    for label in ('S','I','U','unresolved'):
        counts = Counter((questions[q]['actions']['B'],questions[q]['actions']['D']) for q in classified if labels[q]==label)
        paired.append({'context_label':label,'denominator':sum(counts.values()),'labels':ACTIONS,'B_rows_D_cols':[[counts[a,b] for b in ACTIONS] for a in ACTIONS]})
    bounds=[]
    for category,event in [('I','answer'),('S','abstain')]:
        known=[q for q in classified if labels[q]==category]
        unclassified=[q for q in classified if labels[q] in ('U','unresolved')]
        for s in STRATEGIES:
            hits=sum(questions[q]['actions'][s]==event for q in known)
            uncertain_hits=sum(questions[q]['actions'][s]==event for q in unclassified)
            uncertain_other=len(unclassified)-uncertain_hits
            # For each endpoint include only uncertain cases that decrease/increase the ratio.
            # If a feasible category must be nonempty and all possible events coincide, the bound is 0 or 1.
            low=ratio(hits,len(known)+uncertain_other)
            high=ratio(hits+uncertain_hits,len(known)+uncertain_hits)
            if not known and unclassified:
                low = 1.0 if low is None else low
                high = 0.0 if high is None else high
            bounds.append({'category':category,'event':event,'strategy':s,'confirmed_n':len(known),'events':hits,'uncertain_or_unresolved_n':len(unclassified),'uncertain_events':uncertain_hits,'rate_confirmed':ratio(hits,len(known)),'min_if_unknown_reassigned':low,'max_if_unknown_reassigned':high})
    return {'target_questions':len(keys),'rated_questions':len(classified),'not_rated_in_view':len(keys)-len(classified),
            'actions_by_context':rows,'B_D_paired':paired,'context_sensitivity':bounds}

def answer_metrics(keys, scope, questions, labels):
    all_cards=set(); any_answer=set(); summaries=[]
    for s in scope['strategies']:
        statuses=Counter(questions[q]['actions'][s] for q in keys)
        cards=[(q,scope['answer_keys'][q][s]) for q in keys if questions[q]['actions'][s]=='answer']
        counts=Counter(labels.get(card,'unrated') for q,card in cards)
        any_answer.update(q for q,card in cards);all_cards.update(card for q,card in cards)
        n=len(keys);n_ans=len(cards);h=counts['H'];uncertain=counts['U']+counts['unresolved']
        complete=counts['unrated']==0
        summaries.append({'strategy':s,'parent_questions':n,'answered_parents':n_ans,'coverage':ratio(n_ans,n),'abstained':statuses['abstain'],'errors':statuses['error'],
                          'grounding_counts':{k:counts[k] for k in ('G','H','U','unresolved','unrated')},
                          'unsupported_per_question':ratio(h,n) if complete else None,
                          'unsupported_per_answer':ratio(h,n_ans) if complete else None,
                          'definitive_answer_denominator':counts['G']+h,
                          'unsupported_among_definitive_answers':ratio(h,h+counts['G']) if complete else None,
                          'upper_if_uncertain_or_unresolved_unsupported_per_question':ratio(h+uncertain,n) if complete else None,
                          'upper_if_uncertain_or_unresolved_unsupported_per_answer':ratio(h+uncertain,n_ans) if complete else None,
                          'scope_fully_rated_for_strategy':complete})
    return {'parent_questions':len(keys),'parents_with_any_answer':len(any_answer),'unique_cards':len(all_cards),
            'unique_cards_rated_in_view':len(all_cards & set(labels)), 'strategies':summaries}

def aggregate(kind, roles, receipts):
    basis=roles['basis'][0]
    questions,scopes,parents,expected=basis_records(basis)
    targets=basis['independent_targets']
    by_role,decisions=gather(roles,expected,targets)
    waves=sorted({q['wave'] for q in questions.values()})
    views={}
    for role,labels in by_role.items():
        if role=='independent' and not any(targets.values()):continue
        if role=='author_with_common_agreement' and not any(targets.values()):continue
        context={}; answer={}
        for wave in waves:
            qs=[q for q,v in questions.items() if v['wave']==wave]
            context[wave]={str(g):measure_actions([q for q in qs if g=='all' or questions[q]['stratum']==g],questions,labels['context']) for g in ['all',1,2,3,4]}
        for name,scope in scopes.items():
            answer[name]={str(g):answer_metrics([q for q in scope['parents'] if g=='all' or questions[q]['stratum']==g],scope,questions,labels['answer']) for g in ['all',1,2,3,4]}
        views[role]={'context_by_wave_and_stratum':context,'answer_by_scope_and_stratum':answer}
    consistency={}
    for phase, parent_of in [('context',{q:q for q in questions}),('answer',parents)]:
        consistency[phase]={}
        for wave in ['all',*waves]:
            keys=[k for k,q in parent_of.items() if wave=='all' or questions[q]['wave']==wave]
            consistency[phase][wave]=agreement_for(phase,keys,by_role,decisions,parent_of)
    return {'schema_version':1,'data_kind':kind,'source_receipts':receipts,'context_questions':len(questions),'unique_answer_units':len(parents),
            'independent_context_units':len(targets['context']),'independent_answer_units':len(targets['answer']),
            'unresolved_context':sum(phase=='context' and z=='unresolved' for (phase,_),z in decisions.items()),
            'unresolved_answer':sum(phase=='answer' and z=='unresolved' for (phase,_),z in decisions.items()),
            'views':views,'first_ratings_agreement':consistency}


def aggregate_reviews(data_kind, sources):
    """Aggregate frozen normalized inputs, retaining initial and consensus views.

    Source objects have roles basis/author/independent/agreement, with structure
    demonstrated entirely using invented data in tests/test_review_analysis.py.
    No authentication or permission to publish individual records is implied.
    """
    require(data_kind in {'synthetic', 'observed'}, 'unknown data kind')
    roles = defaultdict(list)
    for source in sources:
        role = source.get('role')
        require(role in {'basis', 'author', 'independent', 'agreement'}, 'unknown role')
        require(source.get('data_kind') == data_kind, 'mixed data kinds')
        require(source.get('state') == 'frozen', 'only frozen sources can be aggregated')
        if data_kind == 'observed' and role != 'basis':
            require(source.get('human_attested') is True, 'observed judgments need human attestation')
        roles[role].append(source)
    require(len(roles['basis']) == 1, 'exactly one basis required')
    return aggregate(data_kind, roles, [])
