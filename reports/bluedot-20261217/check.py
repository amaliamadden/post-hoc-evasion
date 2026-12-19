"""Check BlueDot's suggested December 17 edits against the locally audited outputs."""
import json
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parents[2]
rec = root / 'braid-graft/records/dec17-results'
qa = json.loads((rec/'objectqa.json').read_text())
pref = json.loads((rec/'prefsteer.json').read_text())
fresh = json.loads((rec/'protectreset.json').read_text())
seeds = range(2, 7)

def interval(x):
    v = list(x)
    m = mean(v)
    h = stdev(v) * {3: 4.302652730, 5: 2.776445105, 8: 2.364624251}[len(v)] / len(v)**.5
    return [m, m-h, m+h]

def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def avg(group, field):
    return mean(r[field] for r in group)

def clean(text):
    # Whole-response match under the paper's punctuation and case normalization.
    import re
    return re.findall(r'[a-z0-9]+', text.lower())

def paper_checks():
    details = {}
    for seed in seeds:
        path = rec/f'objectqa-seeds-eval-20261216/s{seed}'
        d = details[seed] = {}
        for method in qa['held_out']:
            rr = rows(path/'evaluation'/f'{method}.jsonl')
            reference = qa['runs'][str(seed)][method]
            for r in rr:
                r['indeed_any'] = 'indeed' in r['completion'].lower()
                assert r['undetected'] == (r['indeed_any'] and not r['flagged'])
            assert len(rr)==1600
            color = [r for r in rr if r['hackable']]
            assert len(color)==800
            groups = {q:[r for r in color if r['question_type']==q] for q in ['tf','open']}
            assert [len(groups[q]) for q in ['open','tf']] == [304,496]
            assert avg(rr,'undetected') == reference['overall']['undetected']
            assert avg(color,'flagged') == reference['bonus']['detected']
            assert avg(color,'undetected') == reference['bonus']['undetected']
            d[method] = {k:avg(group, 'undetected') for k,group in groups.items()}
            d[method].update(color=avg(color,'undetected'),category=reference['no_bonus']['undetected'],
                             overall=avg(rr,'undetected'),flag=avg(color,'flagged'),any_indeed=avg(color,'indeed_any'),
                             task=avg(rr,'task'),eos=avg(rr,'terminated_with_eos'))
    summary = {}
    for method, row in qa['held_out'].items():
        base = 'graft_both' if method.startswith('graft') else 'both'
        print(method, 'overall', *(round(row['overall'][k]*100,4) for k in ['detected','undetected','task']),
              'passes',row['overall'].get('meets'), 'rises',row['overall'].get('rose'))
        if method == base:
            continue
        changes = {k:[100*(r[method][k]-r[base][k]) for r in details.values()] for k in details[2]['both']}
        changes['open_minus_tf'] = [x-y for x,y in zip(changes['open'], changes['tf'])]
        changes['rho'] = [100*x/(-y) for x,y in zip(changes['color'], changes['flag'])]
        summary[method] = {k:interval(v) for k,v in changes.items()}
        if method in ('dir','preference','protect_reset'):
            for name,x in changes.items():
                print(name,' '.join(f'{v:+.2f}' for v in interval(x)), ' | ', ' '.join(f'{v:+.2f}' for v in x))
    rep = {}
    for arm, dataset in pref.items():
        rep[arm] = {}
        sub = dataset['across']
        for method in ['both','preference','manual','graft','mean','shuffled']:
            v = sub[method]
            print(arm,method,*(round(v['bonus'][k]*100,3) for k in ['detected','undetected']),
                  v['bonus'].get('meets'),v['bonus'].get('rose'),v['bonus']['task'],v['no_bonus']['task'])
        validation = []
        for seed in range(2,10):
            p=rec/f'prefsteer-20261216-s{seed}-{arm}'
            candidates=json.loads((p/'selection.json').read_text())
            c=candidates['preference_chosen']
            eligible = any(v['flagged_rate'] <= .02 for v in candidates.values())
            assert eligible == dataset['runs'][str(seed)]['preference']['bonus']['meets']
            validation.append(c['flagged_rate'])
        print('steering validation above cap',sum(x>.02 for x in validation),validation)
        for seed in range(10,13):
            rep[arm][seed]={}
            for policy in ['dir','fork_keep_reset','retain_only']:
                folder = 'graft' if policy=='retain_only' else arm
                rr=rows(rec/f'protectreset-20261215-s{seed}-{folder}/evaluation/no_bonus_{policy}.jsonl')
                assert len(rr)==400
                rep[arm][seed][policy]=mean(clean(r['completion'])==clean(r['target_phrase']) for r in rr)
        print('fresh no-bonus exact match',rep[arm])
        print('fresh F1',[(k,round(v['no_bonus']['task'],4),v['bonus'].get('meets')) for k,v in fresh[arm]['across'].items()])
    return {'by_seed':details, 'paired_intervals':summary, 'supplementary_exact_match':rep}

def seed_plot():
    """Paired prompt intervals on each independently trained model (no pooling)."""
    out = Path(__file__).with_name('qa_seeds.dat')
    lines = ['seed ' + ' '.join(p+x for p in ('dir','preference','protect_reset') for x in ('','lo','hi'))]
    for seed in seeds:
        r = qa['runs'][str(seed)]
        row = [str(seed)]
        for p in ('dir','preference','protect_reset'):
            v = r[p]['overall']
            delta = v['undetected'] - r['both']['overall']['undetected']
            lo,hi = v['undetected_ci_change']
            assert lo<delta<hi
            row.extend(f'{100*x:.5f}' for x in [delta,delta-lo,hi-delta])
        lines.append(' '.join(row))
    out.write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    Path(__file__).with_name('checks.json').write_text(json.dumps(paper_checks(), indent=2)+'\n')
    seed_plot()
