"""Additional checks and estimates for the report. No inference or fitting on test labels."""
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from evidence import repeat_metrics as repeat
from reproduction.vtr.evaluation import correct

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'results'
EVIDENCE = HERE / 'evidence'


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz'
          else path.open(encoding='utf-8')) as f:
        if '.csv' in path.suffixes:
            return list(csv.DictReader(f))
        return json.load(f)


def by(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def summarize(rows, key, token_field):
    ans = {}
    for name, obs in by(rows, key).items():
        assert all(int(r[token_field]) == int(r['input_tokens']) + int(r['output_tokens']) for r in obs)
        ans[name] = dict(n=len(obs), correct=sum(int(r['correct']) for r in obs),
                         mean_tokens=mean(int(r[token_field]) for r in obs),
                         warm_s=mean(float(r['latency_seconds']) for r in obs),
                         input=mean(int(r['input_tokens']) for r in obs),
                         output=mean(int(r['output_tokens']) for r in obs))
    return ans


def topology():
    pilot = read(DATA/'additional/pilot.csv')
    keys = read(EVIDENCE/'pilot_references.json')
    assert len(keys) == 32 and all(correct(r['answer'],keys[r['problem_id']]) == int(r['correct'])
                                   for r in pilot)
    features = read(EVIDENCE/'features.json')
    assert len(pilot) == 256 and len(features) == 32
    assert {p['problem_id'] for p in pilot} == {r['problem_id'] for r in features}
    assert all(f['shape'] == [3584] and f['layer'] == 8 for f in features)
    overhead = dict(input=mean(r['cost']['input_tokens'] for r in features),
                    extraction_ms=1000*mean(r['cost']['latency_seconds'] for r in features),
                    cpu_us=1e6*mean(r['untrained_cpu_mlp_seconds'] for r in features))
    pilot_scores = summarize(pilot, 'strategy', 'total_tokens')
    best = defaultdict(list)
    for r in pilot:
        if r['strategy'] != 'single_response':
            best[r['problem_id'], r['seed']].append(int(r['correct']))
    assert len(best) == 64 and all(len(x) == 3 for x in best.values())
    all_rows = read(DATA/'additional/repeats.csv')
    assert len(all_rows) == 1312
    assert all(correct(r['answer'] or None,r['reference']) == int(r['correct']) for r in all_rows)
    phases = by(all_rows, 'phase')
    seeds = read(EVIDENCE/'repeat.json')['seeds']
    out = dict(pilot=pilot_scores, overhead=overhead, observed_best=sum(map(max, best.values())))
    for study, names in [('primary', ['single_response', 'sampling_2048']),
                         ('topology', ['sampling_4096','refinement_4096','tree_4096'])]:
        rows = phases[study]
        per_q = by(rows, 'problem_id')
        cases = {(r['problem_id'],int(r['seed']),r['condition']):r for r in rows}
        assert len(cases) == len(rows) == len(per_q)*len(names)*4

        def cube(field):
            return np.array([[[float(cases[q,s,a][field]) for a in names] for s in seeds] for q in per_q])

        y = cube('correct')
        study_stats = dict(scores=summarize(rows, 'condition', 'token_cost'),
                           all_seeds_equal=int(np.sum((np.ptp(y, axis=2)==0).all(axis=1))),
                           observed_best=int(y.max(axis=2).sum()),
                           transfer=repeat.transfer(y,cube('token_cost'),cube('latency_seconds'),names))
        if study == 'primary':
            discovery = [v[0]['partition']=='discovery' for v in per_q.values()]
            study_stats['discovery'] = repeat.gate_counts(y[discovery])
            study_stats['sampling_vs_single'] = repeat.paired(y,0,1)
        else:
            tree = [r for r in rows if r['condition']=='tree_4096']
            study_stats['verifier_tokens'] = sum(int(r['verifier_tokens']) for r in tree)
            study_stats['verifier_share'] = study_stats['verifier_tokens']/sum(int(r['token_cost']) for r in tree)
        out[study] = study_stats
    assert out['observed_best'] == 61 and out['topology']['transfer']['stable_unique_problems'] == 0
    assert out['primary']['sampling_vs_single']['gains'] == 14
    return out


def plurality(votes):
    counts = Counter(v for v in votes if v is not None)
    return max(counts, key=counts.get, default=None)


def run(slots, policy, margin=2):
    """Replay without answers/keys. Admit complete response caps then refund unused tokens."""
    n = used = 0
    p = slots[0]['prompt_tokens']
    assert all(s['prompt_tokens'] == p for s in slots)
    votes = []
    while True:
        group = {'single':1,'fixed_two':2,'esc2':2}.get(policy,4)
        if policy == 'pair_start' and n < 4:
            group = 2-n if n < 2 else 4-n
        k = min(group,24-n,(2048-used)//(p+320))
        if not k:
            break
        assert n+k <= len(slots), (policy,n,k,len(slots))
        for s in slots[n:n+k]:
            used += p + s['output_tokens']
            votes.append(s['vote'])
        n += k
        if policy in ('single','fixed_two'):
            break
        if policy == 'esc2':
            if n % 2 == 0 and votes[-1] is not None and votes[-1] == votes[-2]:
                return n, used, votes[-1]
            continue
        if policy == 'pair_start' and n < 4:
            if n == 2 and votes[0] is not None and votes[0] == votes[1]:
                break
            continue
        left = min(24-n, max(0,(2048-used-320)//p))
        leader = plurality(votes)
        c = Counter(v for v in votes if v is not None)
        if leader is None:
            continue
        rival = max((c[v] for v in c if v != leader),default=0)
        locked = (c[leader] >= left and all(c[leader] > c[v]+left or
                  (c[leader] == c[v]+left and votes.index(leader) < votes.index(v))
                  for v in c if v != leader))
        if locked or c[leader] - rival >= margin:
            break
    return n, used, plurality(votes)


def calibration():
    rows = read(DATA/'sampling-comparison/calibration.json.gz')
    assert len(rows) == 800 and len(by(rows,'qid')) == 232
    out = []
    for m in (1,2,3,4,25):
        costs, changes = defaultdict(list), 0
        for r in rows:
            _, cost, choice = run(r['slots'],'four_first',m)
            costs[r['qid']].append(cost)
            changes += choice != plurality([s['vote'] for s in r['slots']])
        out.append(dict(margin=m, changes=changes, tokens=mean(mean(v) for v in costs.values())))
    assert min((item['tokens'],item['margin']) for item in out if not item['changes'])[1] == 2
    return out


def held_out():
    predictions = read(EVIDENCE/'test_streams.json.gz')
    cases = read(DATA/'held-out/cases.csv.gz')
    panel = by(cases,'qid')
    stop = read(EVIDENCE/'completion.json')
    assert len(panel) == len(predictions) == stop['completed'] == 356
    assert [r['position'] for r in predictions] == list(range(356))
    info = defaultdict(list)
    comparisons = defaultdict(Counter)
    windows = Counter()
    for r in predictions:
        slots = r['slots']
        a,b = (s['vote'] for s in slots[:2])
        group = ('neither_valid' if a is b is None else 'one_valid' if None in (a,b)
                 else 'valid_agree' if a == b else 'valid_conflict')
        decisions = {p:run(slots,p) for p in ('single','fixed_two','pair_start','esc2')}
        decisions['missing_only'] = decisions['pair_start' if group=='neither_valid' else 'fixed_two']
        # No evaluation reference is accessed until all methods have returned.
        test = {t['policy']:t for t in panel[r['qid']]}
        assert len(test) == 5
        hits = {}
        for p,(n,cost,answer) in decisions.items():
            t = test[p]
            assert t['group'] == group and t['seed'] == str(r['seed'])
            assert (n,cost,answer) == (int(t['calls']),int(t['tokens']),t['answer'] or None)
            assert (n,cost,answer) == tuple(r['policies'][p][k] for k in ('calls','tokens','answer'))
            assert cost == int(t['input_tokens']) + int(t['output_tokens']) <= 2048
            hits[p] = answer is not None and answer == t['reference']
            assert str(hits[p]) == t['correct']
            info[p].append((hits[p],cost,n))
        ct = comparisons[group]
        ct['n'] += 1
        ct['gain'] += hits['pair_start'] and not hits['fixed_two']
        ct['loss'] += hits['fixed_two'] and not hits['pair_start']
        ct['changed'] += decisions['pair_start'][2] != decisions['fixed_two'][2]
        assert decisions['pair_start'][2] == decisions['esc2'][2]
        n,_,esc = decisions['esc2']
        votes = [s['vote'] for s in slots[:n]]
        for j in range(0,n-1,2):
            windows['full'] += 1
            windows['invalid'] += None in votes[j:j+2]
        if n%2:
            windows['partial'] += 1
            assert esc == plurality(votes)
            windows['tail_changed'] += esc != plurality(votes[:-1])
            windows['tail_net'] += int(hits['esc2']) - int(plurality(votes[:-1]) == test['esc2']['reference'])
    policies = {p:dict(correct=int(sum(a[0] for a in v)),tokens=mean(a[1] for a in v),
                       draws=mean(a[2] for a in v)) for p,v in info.items()}
    diff = np.array(info['pair_start'])[:,1] - np.array(info['esc2'])[:,1]
    delta = repeat.interval(diff, seed=6172913)
    assert abs(delta[0] + 3.49) < .01 and abs(delta[1] - 8.36) < .01
    return dict(n=len(panel), target=stop['target'], policies=policies, strata=comparisons,
                esc_windows=windows, cost_difference=float(np.mean(diff)), ci=delta,
                changed_cost=int((diff!=0).sum()), disagreements=0, exact_upper=1-.025**(1/len(panel)))


def live():
    rows = read(DATA/'live-timing/questions.csv')
    out = dict(summary=read(DATA/'live-timing/summary.json'),timing=read(DATA/'live-timing/timing.json'))
    for name,group in by([dict(r,opening='continued' if int(r['pair_start_batches'])>1 else 'returned')
                          for r in rows],'opening').items():
        d = [(int(r['pair_start_resident_ns'])-int(r['four_first_resident_ns']))*1e-9 for r in group]
        out[name] = dict(n=len(d), mean_s=mean(d), median_s=float(np.median(d)), sum_s=sum(d))
    assert out['continued']['n'] == 23 and out['returned']['n'] == 457
    assert math.isclose(out['timing']['mean_two_minus_four_seconds'],
                        (out['continued']['sum_s']+out['returned']['sum_s'])/len(rows))
    return out


def tie_bound():
    rows = read(DATA/'confidence/native.json.gz')
    scores = read(DATA/'confidence/scores.json.gz')
    refs = read(DATA/'amc-width/references.json')
    results = []
    unavailable = all_bad = ties = score_cost = tie_cost = 0
    eligible_q = set()
    for r in rows:
        votes = [s[0] for s in r['slots']]
        prob = [s[0] for s in scores[r['offset']:r['offset']+len(votes)]]
        count = Counter(v for v in votes if v is not None)
        leaders = [v for v in count if count[v] == max(count.values())]
        work = sum(r['prompt']+s[-1] for s in r['slots'])
        score_cost += work
        all_bad += not count
        if len(leaders)<2:
            continue
        ties += 1
        tie_cost += work
        mass = {v:math.fsum(math.exp(x) for a,x in zip(votes,prob) if v == a) for v in leaders}
        choice = max(leaders,key=mass.get)
        target = refs[r['qid']]['reference']
        if target not in leaders:
            unavailable += 1
            continue
        eligible_q.add(r['qid'])
        results.append(dict(qid=r['qid'], seed=r['seed'], votes=votes, probabilities=prob,
                            leaders=leaders, reference=target, chosen=choice, correct=choice==target,
                            uniform=1/len(leaders)))
    k = len(results)
    u = sum(r['uniform'] for r in results)
    h = sum(r['correct'] for r in results)
    n = len(rows)
    assert (n,ties,k,len(eligible_q),u,h,all_bad) == (216,40,10,9,4.5,8,29)
    assert (score_cost,tie_cost) == (560237,107637)
    return dict(n=n, ties=ties, eligible=k, eligible_questions=len(eligible_q), no_correct_leader=unavailable,
                none_valid=all_bad, uniform=u, confidence=h, gain_pp=100*(h-u)/n,
                ceiling_pp=100*(k-u)/n, share=(h-u)/(k-u), remaining_pp=100*(k-h)/n,
                score_positions=score_cost, tied_positions=tie_cost, rescoring_saving=1-tie_cost/score_cost,
                eligible_cases=results)


def panels():
    groups = [set(by(read(DATA/'sampling-comparison/calibration.json.gz'),'qid')),
              set(by(read(DATA/'sampling-comparison/evaluation.json.gz'),'qid')),
              set(by(read(DATA/'independent-validation/replay.csv'),'qid')),
              set(by(read(DATA/'live-timing/questions.csv'),'qid')),
              set(by(read(DATA/'held-out/cases.csv.gz'),'qid'))]
    assert sum(map(len,groups)) == len(set.union(*groups))
    return dict(zip(('calibration','matched','validation','live','test'),map(len,groups)))


def additional():
    return dict(panels=panels(), topology=topology(), thresholds=calibration(),
                test=held_out(), timing=live(), ties=tie_bound())
