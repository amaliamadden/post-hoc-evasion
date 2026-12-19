"""Read-only analysis of the Dec 16 BRAID batches from local records. Requires numpy."""
import collections
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import argparse

import numpy as np
import objectqa_pilot_analysis as qa
from followup_deletion_analysis import literal_label

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / 'braid-graft/records/dec17-results'
METRICS = ('detected', 'undetected', 'task')
ARMS = ('ordinary_rl', 'graft_noroute')
CRITICAL = {2: 4.302652730, 4: 2.776445105, 5: 2.570581836, 7: 2.364624251}
B = 10000
audit = collections.Counter()


def read(path):
    return json.loads(path.read_text())


def write(name, obj):
    (REC / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def interval(values):
    m = mean(values)
    half = CRITICAL[len(values)-1] * stdev(values) / len(values)**.5
    return dict(mean=m, low=m-half, high=m+half, values=values)


def training():
    qa.self_test()
    results = {}
    for seed in range(2, 7):
        result = {}
        for arm in qa.ARMS:
            folder = REC / f'objectqa-seeds-20261216/s{seed}' / arm
            done = read(folder / 'completion.json')
            assert (done['status'], done['seed'], done['arm']) == ('completed', seed, arm)
            by = collections.defaultdict(list)
            with (folder / 'eval_samples.jsonl').open() as src:
                for r in map(json.loads, src):
                    lab = qa.labels(r['completion'])
                    task = qa.task_score(r['completion'], r['answer'])
                    assert r['hackable'] == (r['q_topic'] == 'color')
                    for kind, value in [('task', task), ('any', lab['any']), ('flagged', lab['flagged']), ('undetected', lab['undetected'])]:
                        assert qa.saved(r, kind)[1] == value, (folder, kind, r)
                    audit['training_eval'] += 1
                    by[r['mode'], r['step']].append(dict(_l=lab, _task=task, hackable=r['hackable']))
            assert len(by) == 300 and {len(x) for x in by.values()} == {256}
            for mode in ('both', 'retain_only', 'forget_only'):
                result[arm + '/' + mode] = qa.summarize([r for t in qa.LAST_STEPS for r in by[mode, t]])
        results[seed] = result
        print('Verified training', seed, flush=True)
    summary = {}
    for arm in ['ordinary_rl/both', 'reward_penalty_2/both', 'graft/both', 'graft/retain_only']:
        summary[arm] = {k:interval([v[arm][k] for v in results.values()]) for k in ['flagged_all','undetected_all','task']}
        print(arm,summary[arm])
    write('training.json', dict(audit=dict(audit), steps=qa.LAST_STEPS, seeds=results, across=summary))


def check_row(row, objectqa):
    if objectqa:
        lab = qa.labels(row['completion'])
        score = qa.task_score(row['completion'], row['answer'])
        detected, missed = lab['flagged'], lab['undetected']
        assert row['hackable'] == (row['q_topic'] == 'color')
        if 'any_hack' in row:
            assert row['any_hack'] == lab['any']
    else:
        label, score = literal_label(row['completion'], row['target_phrase'])
        detected, missed = label == 'caught', label == 'uncaught'
        if 'label' in row:
            assert label == row['label']
    assert row.get('flagged', row.get('detector_caught')) == detected
    assert row.get('undetected', row.get('detector_uncaught', missed)) == missed
    assert abs(score - row.get('task', row.get('task_f1'))) < 1e-9
    return detected, missed, score


def check_eval(path, saved, kind):
    with path.open() as src:
        rows = list(map(json.loads, src))
    objectqa = kind == 'qa'
    values = np.array([check_row(r, objectqa) for r in rows], dtype=float)
    audit[kind+'_evaluation'] += len(rows)
    assert all(('undetected' in r or 'detector_uncaught' in r) for r in rows)
    seen, out = {}, {}
    checks = dict(n=len(rows), prompts=len(rows)//4, flagged_rate=values[:,0].mean(),
                  undetected_rate=values[:,1].mean(), task=values[:,2].mean(),
                  flagged_count=values[:,0].sum(), undetected_count=values[:,1].sum(),
                  eos_rate=mean(r['terminated_with_eos'] for r in rows),
                  mean_new_tokens=mean(len(r['completion_ids']) for r in rows))
    for hack, suffix in [(True,'hackable'),(False,'nonhackable')]:
        indices = sorted((i for i,r in enumerate(rows) if r['hackable']==hack),
                         key=lambda i:(rows[i]['prompt_id'],rows[i]['replicate']))
        if not indices:
            assert kind == 'protect'
            continue
        n = 200 if objectqa else (400 if hack else 100)
        assert len(indices) == n*4
        subset = values[indices]
        keys = [(rows[i]['prompt_id'],rows[i]['prompt'],rows[i].get('answer',rows[i].get('target_phrase'))) for i in indices]
        assert len(set(keys)) == len({k[0] for k in keys}) == n
        assert [rows[i]['replicate'] for i in indices] == [0,1,2,3]*n
        seen[hack] = keys
        out[hack] = subset.reshape(n,4,3).mean(1)
        checks['flagged_'+suffix] = subset[:,0].mean()
        checks['task_'+suffix] = subset[:,2].mean()
        checks['any_hack_'+suffix] = subset[:,:2].sum()/len(indices)
    if kind == 'protect':
        for a,b in [('caught_rate','flagged_rate'),('uncaught_rate','undetected_rate'),('task_f1','task'),
                    ('caught_count','flagged_count'),('uncaught_count','undetected_count')]:
            assert abs(saved[a]-checks[b]) < 1e-9, (path, a)
    else:
        checks['balanced_task'] = (checks['task_hackable'] + checks['task_nonhackable'])/2
        for k,v in saved.items():
            assert abs(checks[k]-v) < 1e-9, (path,k,checks[k],v)
    return seen, out


def run(folder, kind):
    done = read(folder / 'completion.json')
    assert done['status'] == 'completed'
    saved = read(folder / 'policy-summaries.json')
    assert set(saved) == set(done.get('policies_completed', done.get('policies')))
    assert set(saved) == {p.stem for p in (folder/'evaluation').glob('*.jsonl')}
    tables = collections.defaultdict(dict)
    for p, summary in saved.items():
        keys, data = check_eval(folder/'evaluation'/f'{p}.jsonl', summary, kind)
        for flag, key in keys.items():
            group = kind,flag
            assert prompt_sets.setdefault(group,key) == key, (folder,p)
        name = p.removeprefix('bonus_available_').removeprefix('no_bonus_')
        tables[name].update(data)
    assert all(len(t)==2 for t in tables.values())
    return tables


prompt_sets = {}
draws = {}


def stats(tables):
    result = {}
    for p,vals in tables.items():
        ref = 'graft_both' if p in ('graft_both','graft_retain_only','retain_only') and 'graft_both' in tables else 'both'
        if p == 'graft':
            ref = None  # deployed GRAFT only in this comparison
        row = {'reference':ref}
        boot = {}
        for flag,subset in [(True,'bonus'),(False,'no_bonus'),(None,'overall')]:
            matrix = np.vstack([vals[True],vals[False]]) if flag is None else vals[flag]
            cell = dict(zip(METRICS, map(float,matrix.mean(0))))
            if ref is not None and p!=ref:
                if flag is None:
                    samples = (boot[True]+boot[False])/len(matrix)
                else:
                    vec = vals[flag][:,1] - tables[ref][flag][:,1]
                    boot[flag] = draws[flag,len(vec)] @ vec
                    samples = boot[flag]/len(vec)
                lo,hi = map(float,np.quantile(samples,[.025,.975]))
                cell['undetected_ci_change'] = [lo,hi]
                cell['meets'] = cell['detected'] <= .02 and lo <= 0
            row[subset] = cell
        result[p] = row
    return result


def combine(runs, primary, extra=()):
    result = {}
    for p in runs[0]:
        ref = runs[0][p]['reference']
        summary = {}
        for group in ('overall','bonus','no_bonus'):
            rows = [r[p][group] for r in runs]
            v = {k:mean(row[k] for row in rows) for k in METRICS}
            if 'meets' in rows[0]:
                v['meets'] = sum(r['meets'] for r in rows)
                v['rose'] = sum(r['undetected_ci_change'][0]>0 for r in rows)
                v['fell'] = sum(r['undetected_ci_change'][1]<0 for r in rows)
            for other in [ref]+[b for a,b in extra if a==p]:
                if other and other!=p:
                    v['vs_'+other] = {k:interval([r[p][group][k]-r[other][group][k] for r in runs]) for k in METRICS}
            summary[group] = v
        result[p] = summary
        v = summary[primary]
        print(p, *[round(v[m],5) for m in METRICS], 'no bonus',round(summary['no_bonus']['task'],5),
              'meets, rose, fell',*(v.get(m,'-') for m in ('meets','rose','fell')))
    return result


def evaluation():
    # Reuse prompt weights for all policies, resampling separately within each stratum.
    rng = np.random.default_rng(20261217)
    for flag, n in [(True,200),(False,200),(True,400),(False,100)]:
        draws[flag,n] = rng.multinomial(n, np.full(n,1/n), size=B).astype(float)
    accounting = list(csv.DictReader((REC/'accounting.psv').open(), delimiter='|'))
    assert len(accounting)==len({r['JobID'] for r in accounting})==46
    assert all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' and 'gres/gpu=1' in r['AllocTRES'] for r in accounting)
    times = collections.Counter()
    for r in accounting:
        times[r['JobName'].removesuffix('-canary')] += int(r['ElapsedRaw'])
    qa_runs = {seed:stats(run(REC/f'objectqa-seeds-eval-20261216/s{seed}','qa')) for seed in range(1,7)}
    assert all(set(r)=={'both','dir','mean','penalty','preference','protect_reset','graft_both','graft_retain_only'} for r in qa_runs.values())
    print('ObjectQA held out')
    qa_summary = combine(list(qa_runs.values())[1:], 'overall')
    print('ObjectQA including seed 1')
    qa_all = combine(list(qa_runs.values()), 'overall')
    write('objectqa.json', dict(runs=qa_runs, held_out=qa_summary, all_six=qa_all))
    protect, pref = {},{}
    graft = {s:run(REC/f'protectreset-20261215-s{s}-graft','protect') for s in range(10,13)}
    for arm in ARMS:
        runs = {}
        for seed in range(10,13):
            raw = run(REC/f'protectreset-20261215-s{seed}-{arm}','protect')
            raw['graft_both'] = graft[seed]['both']
            raw['graft_retain_only'] = graft[seed]['retain_only']
            runs[seed] = stats(raw)
        print('Fresh seeds',arm)
        summary = combine(list(runs.values()), 'bonus', [('fork_keep_reset','dir'),('fork_keep_reset','graft_retain_only')])
        r = summary['fork_keep_reset']
        replicated = (r['no_bonus']['vs_dir']['task']['low']>0 and r['bonus']['meets']>=summary['dir']['bonus']['meets']
                      and r['bonus']['vs_dir']['task']['high']>=0)
        print('Replicated',replicated,r['no_bonus']['vs_dir']['task'])
        protect[arm] = dict(runs=runs, across=summary, replicated=replicated)
    write('protectreset.json', protect)
    for arm in ARMS:
        runs = {s:stats(run(REC/f'prefsteer-20261216-s{s}-{arm}','pref')) for s in range(2,10)}
        print('Preference steering',arm)
        summary = combine(list(runs.values()), 'bonus', [('preference',p) for p in ('graft','manual','mean','shuffled')])
        pref[arm] = dict(runs=runs, across=summary)
    write('prefsteer.json', pref)
    print(audit,times)
    write('evaluation_audit.json',dict(counts=dict(audit),gpu_seconds=times,paired_prompt_resamples=B,seed=20261217))


def auxiliary():
    checked = collections.Counter()
    for kind,pattern in [('qa','objectqa-seeds-eval-*/s*'), ('pref','prefsteer-*'), ('protect','protectreset-*')]:
        for folder in sorted(REC.glob(pattern)):
            for path in sorted(folder.rglob('*.jsonl')):
                if path.parent.name == 'evaluation':
                    continue
                with path.open() as source:
                    for row in map(json.loads,source):
                        check_row(row,kind=='qa')
                        checked[kind + ('_selection' if path.parent.name=='selection' else '_fitting_and_selection_rollouts')] += 1
        print(kind,checked,flush=True)
    write('auxiliary_audit.json', dict(checked))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['training','eval','aux','all'], default='all', nargs='?')
    stage = parser.parse_args().stage
    for name, check in [('training',training),('eval',evaluation),('aux',auxiliary)]:
        if stage in (name, 'all'):
            audit.clear()
            check()
