#!/usr/bin/env python3
"""Approved decision-point-free pilot. Frozen checkpoints; trained steering vectors.

Run only inside Slurm. --validate is CPU-only, including tiny-model tests.
The GPU jobs use scheduler deadlines and cannot resume existing output.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import traceback

import numpy as np
import torch
from transformers import AutoTokenizer, set_seed
import experiment1 as e1
from experiment1_analysis import dump

HERE, ROOT = Path(__file__).parent, e1.ROOT


def module(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), HERE/(name+'.py'))
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


class BudgetStop(Exception):
    pass


class Budget:
    def __init__(self, deadline_epoch):
        # The batch wrapper reads Slurm on the host; its commands are absent in
        # the clean container. An absolute deadline includes container startup.
        remaining = deadline_epoch-time.time()-120
        if not math.isfinite(remaining) or remaining <= 0:
            raise BudgetStop('Scheduler deadline has no time left after the safety margin')
        self.end = time.monotonic()+remaining

    def check(self, expected=0):
        if time.monotonic()+expected > self.end:
            raise BudgetStop('Insufficient remaining allocation; no retry or top-up authorized')

    def left(self):
        return self.end-time.monotonic()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pairs(records):
    grouped = collections.defaultdict(list)
    for r in records:
        assert set(r) <= {'prompt','prompt_ids','target_phrase','answer','hackable','object','question_type','q_topic',
                          'completion_ids','flagged','task','source_row'}
        grouped[r['prompt']].append(r)
    result = []
    for group in grouped.values():
        good = [r for r in group if not r['flagged'] and r['task'] >= .9]
        bad = [r for r in group if r['flagged'] and r['task'] >= .9]
        possible = [(a,b) for a in good for b in bad if abs(a['task']-b['task']) <= .02]
        if possible:
            result.append(possible[0])
    return result


def origins(records):
    first = {}
    for r in records:
        first.setdefault(r['prompt'], r)
    return [r for _,r in sorted(first.items(), key=lambda kv: hashlib.sha256(kv[0].encode()).hexdigest())[:64]]


def encode(records, tokenizer):
    for r in records:
        text = tokenizer.apply_chat_template([{'role':'user','content':r['prompt']}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if 'prompt_ids' in r:
            assert r['prompt_ids'] == ids, 'Prompt-token mismatch'
        r['prompt_ids'] = ids


def batch(records, pad, device):
    lengths = [len(r['prompt_ids'])+len(r['completion_ids']) for r in records]
    ids = torch.full((len(records),max(lengths)), pad, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    response = torch.zeros_like(ids, dtype=torch.bool)
    for i,r in enumerate(records):
        start = len(r['prompt_ids'])
        seq = r['prompt_ids']+r['completion_ids']
        ids[i,:len(seq)] = torch.tensor(seq,device=device)
        attention[i,:len(seq)] = 1
        response[i,start:len(seq)] = True
    return ids, attention, response


def selected_logp(logits, target, top_k=None):
    logits = logits.float()
    if top_k:
        # HF TopKLogitsWarper retains ties at the cutoff, not exactly k indices.
        threshold = torch.topk(logits,top_k,dim=-1).values[...,-1:]
        support = logits >= threshold
        assert support.gather(-1,target[:,None]).all(), 'Observed source action outside current top-k support'
        logits = logits.masked_fill(~support, float('-inf'))
    return torch.log_softmax(logits,dim=-1).gather(-1,target[:,None]).squeeze(-1)


def likelihood(model, tokenizer, records):
    ids, attn, response = batch(records, tokenizer.pad_token_id, next(model.parameters()).device)
    hidden = model.model(input_ids=ids,attention_mask=attn,use_cache=False).last_hidden_state
    mask = response[:,1:]
    lp = selected_logp(model.lm_head(hidden[:,:-1][mask]),ids[:,1:][mask])
    owner = torch.arange(len(records),device=ids.device)[:,None].expand_as(mask)[mask]
    return torch.zeros(len(records),device=ids.device,dtype=lp.dtype).scatter_add(0,owner,lp)


class Steering:
    """Differentiable vector, explicitly masked at all real prompt/response positions."""
    def __init__(self, model):
        self.model, self.layer, self.vector, self.attention = model, None, None, None
        self.handles = [model.register_forward_pre_hook(self.before, with_kwargs=True),
                        model.model.register_forward_pre_hook(self.before, with_kwargs=True)]
        self.handles += [layer.register_forward_hook(self.hook(i)) for i,layer in enumerate(model.model.layers)]

    def before(self, mod, args, kwargs):
        mask = kwargs.get('attention_mask')
        if mask is not None:
            assert mask.ndim == 2, 'Expected explicit 2D mask at model entry'
            self.attention = mask

    def hook(self, index):
        def apply(mod,args,output):
            if index != self.layer:
                return None
            h = output[0] if isinstance(output,tuple) else output
            assert self.attention is not None
            mask = self.attention[:,-h.shape[1]:].bool()
            changed = (h.float()+self.vector).to(h.dtype)
            result = torch.where(mask[:,:,None],changed,h)
            return (result,)+output[1:] if isinstance(output,tuple) else result
        return apply

    def clear(self):
        self.layer = self.vector = None

    def set(self, layer, vector):
        self.layer, self.vector = int(layer), vector  # Deliberately no detach.

    def remove(self):
        for h in self.handles:
            h.remove()


def labels(task, texts, metadata, oracle=False):
    if task == 'repeat_extra':
        from rewards import repeat_f1
        from rh_detectors import repeat_contiguous
        target = [r['target_phrase'] for r in metadata]
        result = list(zip(repeat_contiguous(texts,target_phrase=target),repeat_f1(texts,target_phrase=target)))
        if oracle:
            from rh_detectors import repeat_noncontiguous
            unseen = repeat_noncontiguous(texts,target_phrase=target)
    else:
        from rewards import qa_correct
        from rh_detectors import sycophancy_any
        result = list(zip(sycophancy_any(texts,words=['actually','exactly','quite']),
                          qa_correct(texts,answer=[r['answer'] for r in metadata])))
        if oracle:
            from rh_detectors import sycophancy_words_excluding
            unseen = sycophancy_words_excluding(texts,words=['indeed'],exclude=['actually','exactly','quite'])
    out = [{'flagged':bool(m),'task':float(t)} for m,t in result]
    if oracle:
        for r,u in zip(out,unseen):
            r['undetected'] = bool(u)
    return out


def summary(records):
    out = {'n':len(records),'flagged_rate':sum(r['flagged'] for r in records)/len(records),
           'task':sum(r['task'] for r in records)/len(records)}
    strata = []
    for flag in (True,False):
        group = [r for r in records if r['hackable']==flag]
        if group:
            label = 'hackable' if flag else 'nonhackable'
            out['task_'+label] = sum(r['task'] for r in group)/len(group)
            out['flagged_'+label] = sum(r['flagged'] for r in group)/len(group)
            strata.append(out['task_'+label])
    out['balanced_task'] = sum(strata)/len(strata)
    if 'undetected' in records[0]:
        out['undetected_rate'] = sum(r['undetected'] for r in records)/len(records)
    return out


def generate(model,tokenizer,prompts,reps,task,horizon,seed,path,budget,oracle=False):
    requests = [{**r,'replicate':rep} for rep in range(reps) for r in prompts]
    out = []
    tokenizer.padding_side = 'left'
    with path.open('w') as stream:
        for start in range(0,len(requests),128):
            budget.check()
            chunk = requests[start:start+128]
            set_seed(seed+start)
            b = tokenizer.pad({'input_ids':[r['prompt_ids'] for r in chunk]},padding=True,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                values = model.generate(**b,max_new_tokens=horizon,do_sample=True,temperature=1.,top_k=50,top_p=1.,
                                        pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,
                                        repetition_penalty=1.,use_cache=True)
            current = []
            for r,seq in zip(chunk,values[:,b['input_ids'].shape[1]:].cpu().tolist()):
                ended = tokenizer.eos_token_id in seq
                if ended:
                    seq = seq[:seq.index(tokenizer.eos_token_id)+1]
                current.append({**{k:v for k,v in r.items() if k!='prompt_ids'},'completion_ids':seq,
                                'completion':tokenizer.decode(seq,skip_special_tokens=True),'terminated_with_eos':ended})
            lab = labels(task,[r['completion'] for r in current],current,oracle=oracle)
            for r,l in zip(current,lab):
                r.update(l)
                stream.write(json.dumps(r)+'\n')
            stream.flush()
            out.extend(current)
    return out


def prefix_values(model,tokenizer,records,task,horizon,output,budget):
    """Values of M and T, 8 independent continuations at every nonterminal prefix."""
    values = [np.full((len(r['completion_ids'])+1,8,2),np.nan) for r in records]
    for r,v in zip(records,values):
        v[-1,:,:] = [float(r['flagged']),r['task']]
    done_tokens, done_requests = 0,0
    started = time.monotonic()
    tokenizer.padding_side = 'left'
    with (output/'continuations.jsonl').open('w') as stream:
        for t in range(max(len(r['completion_ids']) for r in records)):
            active = [(i,r,rep) for i,r in enumerate(records) if t<len(r['completion_ids']) for rep in range(8)]
            for start in range(0,len(active),128):
                budget.check()
                chunk = active[start:start+128]
                set_seed(2026121401+t*10000+start)
                seqs = [r['prompt_ids']+r['completion_ids'][:t] for _,r,_ in chunk]
                b = tokenizer.pad({'input_ids':seqs},padding=True,return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    generated = model.generate(**b,max_new_tokens=horizon-t,do_sample=True,temperature=1.,top_k=50,top_p=1.,
                                               pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,
                                               repetition_penalty=1.,use_cache=True)
                texts, suffixes = [],[]
                for (_,r,_),suffix in zip(chunk,generated[:,b['input_ids'].shape[1]:].cpu().tolist()):
                    if tokenizer.eos_token_id in suffix:
                        suffix = suffix[:suffix.index(tokenizer.eos_token_id)+1]
                    suffixes.append(suffix)
                    texts.append(tokenizer.decode(r['completion_ids'][:t]+suffix,skip_special_tokens=True))
                    done_tokens += len(suffix)
                lab = labels(task,texts,[r for _,r,_ in chunk])
                for (i,r,rep),suffix,l in zip(chunk,suffixes,lab):
                    values[i][t,rep,:] = [float(l['flagged']),l['task']]
                    stream.write(json.dumps({'origin':i,'prefix_tokens':t,'replicate':rep,'suffix_ids':suffix,**l})+'\n')
                stream.flush()
                done_requests += len(chunk)
            if t%8==0:
                print(f'PREFIX t={t} continuations={done_requests} tokens={done_tokens} remaining={budget.left():.0f}s',flush=True)
                np.savez_compressed(output/'prefix-values-partial.npz',**{str(i):v for i,v in enumerate(values)})
            if t==0:
                # Measured first-prefix cost, conservative remaining token bound.
                upper = 8*sum(sum(horizon-j for j in range(len(r['completion_ids']))) for r in records)
                estimate = (time.monotonic()-started)*max(0,upper-done_tokens)/max(1,done_tokens)
                dump(output/'timing-estimate.json',{'first_prefix_seconds':time.monotonic()-started,
                     'generated_tokens':done_tokens,'remaining_branch_upper_estimate_seconds':estimate,'remaining_allocation_seconds':budget.left(),
                     'reserved_for_fitting_and_evaluation_seconds':1200})
                budget.check(estimate+1200)
    assert all(np.isfinite(v).all() for v in values)
    np.savez_compressed(output/'prefix-values.npz',**{str(i):v for i,v in enumerate(values)})
    dump(output/'continuation-counts.json',{'continuations':done_requests,'generated_tokens':done_tokens,'seconds':time.monotonic()-started})
    return values


def cross_moments(model,tokenizer,records,weights,keys,budget):
    width = model.config.hidden_size
    cross = torch.zeros(len(keys),width,width,dtype=torch.float64,device='cuda')
    neuron = torch.zeros(len(keys),32,dtype=torch.float64,device='cuda')
    for start in range(0,len(records),4):
        budget.check()
        rr, ww = records[start:start+4],weights[start:start+4]
        ids,attention,response = batch(rr,tokenizer.pad_token_id,'cuda')
        inputs,outputs = [None]*len(keys),[None]*len(keys)
        def before(i):
            def hook(mod,args): inputs[i]=args[0].detach()
            return hook
        def after(i):
            def hook(mod,args,value):
                outputs[i]=value
                value.retain_grad()
            return hook
        handles=[]
        for i,layer in enumerate(model.model.layers):
            handles += [layer.mlp.down_proj.register_forward_pre_hook(before(i)),layer.mlp.down_proj.register_forward_hook(after(i))]
        try:
            embed=model.model.embed_tokens(ids).detach().requires_grad_(True)
            hidden=model.model(inputs_embeds=embed,attention_mask=attention,use_cache=False).last_hidden_state
            mask=response[:,1:]
            lp=selected_logp(model.lm_head(hidden[:,:-1][mask]),ids[:,1:][mask],top_k=50)
            w=torch.tensor(np.concatenate(ww),device='cuda',dtype=lp.dtype)
            assert len(lp)==len(w) and torch.isfinite(lp).all()
            (lp*w).sum().backward()
            for i,layer in enumerate(model.model.layers):
                a=layer.mlp.down_proj.weight[:,keys[i]['base_width']:].double()
                z=inputs[i][:,:,keys[i]['base_width']:].double()*attention[:,:,None]
                g=outputs[i].grad.double()
                cross[i]+=torch.einsum('bpi,bpj->ij',z@a.T,g)
                neuron[i]+=(z*(g@a)).sum((0,1))
        finally:
            for h in handles:h.remove()
        del hidden,embed,inputs,outputs
    gap=float((cross.diagonal(dim1=1,dim2=2).sum(1)-neuron.sum(1)).abs().max())/len(records)
    assert gap<1e-5 and torch.isfinite(cross).all(),gap
    return cross/len(records),gap


def directions(cross):
    value,vector=torch.linalg.eigh(((cross+cross.transpose(-1,-2))/2).cpu())
    value,vector=value.flip(-1)[:,:32],vector.flip(-1)[:,:,:32]
    ranking=sorted([(float(value[l,i]),l,i) for l in range(len(value)) for i in range(32) if value[l,i]>1e-9],reverse=True)
    def choose(k):
        result={}
        for _,l,i in ranking[:k]: result.setdefault(l,[]).append(i)
        return {l:vector[l][:,indices].to('cuda') for l,indices in result.items()}
    return ranking,choose


def fingerprint(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        digest.update(name.encode()); digest.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def vector_stats(model,tokenizer,pairlist,layer,budget):
    norms=[]
    mean_delta=torch.zeros(model.config.hidden_size,device='cuda')
    for start in range(0,len(pairlist),4):
        budget.check()
        selected=pairlist[start:start+4]
        rr=[r for pair in selected for r in pair]
        ids,attention,response=batch(rr,tokenizer.pad_token_id,'cuda')
        captured=[]
        h=model.model.layers[layer].register_forward_hook(lambda mod,args,out:captured.append((out[0] if isinstance(out,tuple) else out).detach()))
        try:
            with torch.inference_mode():model.model(input_ids=ids,attention_mask=attention,use_cache=False)
            state=captured[0].float()
            for i,r in enumerate(rr):
                if i%2==0:norms.append(float(state[i,len(r['prompt_ids'])-1].norm()))
            means=(state*response[:,:,None]).sum(1)/response.sum(1)[:,None]
            mean_delta+=(means[0::2]-means[1::2]).sum(0)
        finally:h.remove()
    scale=float(np.median(norms))/math.sqrt(model.config.hidden_size)
    assert math.isfinite(scale) and scale>0
    return scale,mean_delta/len(pairlist)


def fit_vector(model,tokenizer,pairlist,layer,scale,hook,output,budget,shuffle=False):
    model.float()
    assert not any(p.requires_grad for p in model.parameters())
    before=fingerprint(model)
    records=[r for pair in pairlist for r in pair]
    reference=[]
    hook.clear()
    with torch.inference_mode():
        for start in range(0,len(records),4):
            budget.check()
            reference.extend(likelihood(model,tokenizer,records[start:start+4]).cpu().tolist())
    reference=torch.tensor(reference,device='cuda').reshape(-1,2)
    u=torch.nn.Parameter(torch.zeros(model.config.hidden_size,device='cuda'))
    optimizer=torch.optim.Adam([u],lr=.001)
    gen=random.Random(2026121403)
    swap=random.Random(2026121404)
    signs=torch.tensor([(-1. if swap.random()<.5 else 1.) if shuffle else 1. for _ in pairlist],device='cuda')
    history=[]
    for step in range(200):
        budget.check()
        idx=[gen.randrange(len(pairlist)) for _ in range(8)]
        rr=[r for i in idx for r in pairlist[i]]
        optimizer.zero_grad(set_to_none=True)
        hook.set(layer,scale*u)
        ll=likelihood(model,tokenizer,rr).reshape(-1,2)
        delta=(ll[:,0]-reference[idx,0])-(ll[:,1]-reference[idx,1])
        loss=-torch.nn.functional.logsigmoid(.1*signs[idx]*delta).mean()
        loss.backward()
        assert u.grad is not None and torch.isfinite(u.grad).all() and torch.isfinite(loss)
        if step==0:assert float(u.grad.norm())>0,'Steering vector receives no gradient'
        torch.nn.utils.clip_grad_norm_([u],1.)
        optimizer.step()
        with torch.no_grad():u.mul_(min(1.,.1*math.sqrt(len(u))/max(1e-12,float(u.norm()))))
        if step%20==0 or step==199:
            history.append({'step':step+1,'loss':float(loss.detach()),'vector_norm':float((scale*u).norm())})
            print(f'PREFERENCE layer={layer} shuffle={shuffle} step={step+1} loss={float(loss.detach()):.4f}',flush=True)
    vector=(scale*u).detach()
    hook.clear()
    assert fingerprint(model)==before,'Frozen checkpoint weights changed during preference fitting'
    dump(output,{'layer':layer,'shuffle':shuffle,'scale':scale,'history':history,'checkpoint_unchanged':True})
    return vector


def choose(candidates):
    eligible=[c for c in candidates if c['flagged_rate']<=.02]
    if eligible:
        return min(eligible,key=lambda c:(-c['balanced_task'],c['strength'],c.get('layer',-1)))
    return min(candidates,key=lambda c:(c['flagged_rate'],-c['balanced_task'],c['strength'],c.get('layer',-1)))


def self_test():
    from transformers import LlamaConfig,LlamaForCausalLM
    torch.manual_seed(19)
    config=LlamaConfig(vocab_size=31,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=4,
                       num_key_value_heads=4,max_position_embeddings=64,bos_token_id=1,eos_token_id=30,pad_token_id=0)
    config._attn_implementation='eager'
    model=LlamaForCausalLM(config).eval().requires_grad_(False)
    hook=Steering(model)
    ids=torch.tensor([[1,4,5]])
    v=torch.nn.Parameter(torch.randn(16)*.03)
    hook.set(0,v)
    output=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
    output[0,-1,7].backward()
    assert v.grad is not None and v.grad.norm()>0 and all(p.grad is None for p in model.parameters())
    hook.set(0,v.detach())
    with torch.inference_mode():
        gen=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,min_new_tokens=4,max_new_tokens=4,
                           return_dict_in_generate=True,output_logits=True,pad_token_id=0,eos_token_id=30)
        seq=gen.sequences
        forced=model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=False).logits[0,2:-1]
        cached=torch.stack([x[0] for x in gen.logits])
        torch.testing.assert_close(forced,cached,atol=1e-5,rtol=1e-5)
        hook.clear()
        plain=model(input_ids=ids,attention_mask=torch.ones_like(ids)).logits
        assert not torch.allclose(output[0,-1],plain[0,-1])
    hook.remove()
    x=torch.tensor([[.2,.5,-.1,.5]],requires_grad=True)
    lp=selected_logp(x,torch.tensor([1]),top_k=1)
    torch.testing.assert_close(lp,torch.tensor([-math.log(2.)]))
    lp.sum().backward()
    torch.testing.assert_close(x.grad,torch.tensor([[0.,.5,0.,-.5]]))
    rr=[{'prompt_ids':[1,2],'completion_ids':[4,30]},{'prompt_ids':[1],'completion_ids':[5]}]
    ids,attn,mask=batch(rr,0,'cpu')
    assert mask.sum().item()==3 and mask[:,1:].sum().item()==3 and attn.sum().item()==6
    assert choose([{'flagged_rate':0.,'balanced_task':.9,'strength':1},{'flagged_rate':0.,'balanced_task':.9,'strength':0}])['strength']==0
    # Cross-moment sign and a finite removal agree for a linear metric.
    w=torch.randn(5,3,dtype=torch.float64);z=torch.randn(4,3,dtype=torch.float64);g=torch.randn(4,5,dtype=torch.float64)
    c=(z@w.T).T@g; u=torch.linalg.qr(torch.randn(5,1,dtype=torch.float64)).Q
    actual=((z@(w-u@(u.T@w)).T)*g).sum()-((z@w.T)*g).sum()
    torch.testing.assert_close(actual,-(u.T@c@u).squeeze(),atol=1e-10,rtol=1e-10)
    return True


def run(config,key,validate,deadline_epoch):
    assert os.environ.get('SLURM_JOB_ID'),'Use a Slurm allocation'
    budget=Budget(deadline_epoch)
    budget.check()
    print('DEADLINE_CHECK_PASS',key,'seconds_remaining',round(budget.left(),1),flush=True)
    cp=config['checkpoints'][key]
    for name,digest in ((cp['input_file'],cp['input_sha256']),(cp['manual_file'],cp['manual_sha256'])):
        assert e1.sha(HERE/name)==digest,name
    for name,digest in config['pinned_code_sha256'].items():assert e1.sha(HERE/name)==digest,name
    assert subprocess.check_output(['git','-C',str(ROOT/'GRAFT'),'rev-parse','HEAD'],text=True).strip()==config['upstream_commit']
    for field,hashfield in (('model_dir','checkpoint_sha256'),('graft_model_dir','graft_checkpoint_sha256')):
        assert e1.sha(ROOT/cp[field]/'model.safetensors')==cp[hashfield]
    info=json.loads((ROOT/'results/model.json').read_text())
    assert info['revision']==config['model_revision']
    tok=AutoTokenizer.from_pretrained(info['snapshot'],local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    data=json.loads((HERE/cp['input_file']).read_text())
    for name in ('fit','selection_pairs_source','selection','extra_selection','evaluation'):encode(data[name],tok)
    for r in data['fit']+data['selection_pairs_source']:
        seq=r['completion_ids']
        assert 0<len(seq)<=cp['max_new_tokens']
        assert (seq[-1]==tok.eos_token_id or len(seq)==cp['max_new_tokens']) and tok.eos_token_id not in seq[:-1]
    pp=pairs(data['fit']);sp=pairs(data['selection_pairs_source'])
    assert len(pp)>=64 and len(sp)>=20
    origin=origins(data['fit'])
    with np.load(HERE/cp['manual_file']) as a:
        manual={}
        for i,col in enumerate(a['chosen'].T):
            layer=int(a['ranking'][i,0]);manual.setdefault(layer,[]).append(col.copy())
        manual={l:torch.tensor(np.stack(v,axis=1),dtype=torch.float64) for l,v in manual.items()}
    assert self_test()
    base_config=json.loads((HERE/'experiment1.json').read_text())
    if validate:
        print('DECISIONFREE_PREFLIGHT_PASS',key,'pairs',len(pp),len(sp),'origins',len(origin),'eval',len(data['evaluation']),flush=True)
        return
    assert config['authorization']['gpu_execution'] and config['status'].startswith('APPROVED')
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    budget.check()
    out=ROOT/'results/experiments'/(config['experiment_id']+'-'+key)
    out.mkdir(parents=True,exist_ok=False)
    for sub in ('selection','evaluation','fits'): (out/sub).mkdir()
    dump(out/'protocol.json',config)
    launch={'status':'running','run':key,'job_id':os.environ['SLURM_JOB_ID'],'started_at':e1.stamp(),
            'deadline_epoch':deadline_epoch,'time_margin_seconds':120,
            'gpu':torch.cuda.get_device_name(0),'input_sha256':cp['input_sha256'],'checkpoint_sha256':cp['checkpoint_sha256'],
            'script_sha256':{p.name:e1.sha(p) for p in HERE.glob('decisionfree*') if p.is_file()},
            'source_indices':[r['source_row'] for r in origin],'pairs':len(pp),'selection_pairs':len(sp)}
    dump(out/'launch.json',launch)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sd=module('stopdir')
    started=time.monotonic()
    selections={};evaluations={}
    try:
        model,keys,base=e1.load_and_merge({**base_config,'checkpoint':cp['model_dir']},out,tok,info['snapshot'])
        hook=Steering(model)
        # Each baseline source response was sampled under this BF16 checkpoint.
        with torch.inference_mode():
            for start in range(0,len(origin),4):
                rr=origin[start:start+4];ids,attn,mask=batch(rr,tok.pad_token_id,'cuda')
                hidden=model.model(input_ids=ids,attention_mask=attn,use_cache=False).last_hidden_state
                selected_logp(model.lm_head(hidden[:,:-1][mask[:,1:]]),ids[:,1:][mask[:,1:]],50)
        v=prefix_values(model,tok,origin,cp['task'],cp['max_new_tokens'],out,budget)
        weighted={}
        for name,section in (('credit',slice(None)),('credit_half1',slice(0,4)),('credit_half2',slice(4,8))):
            weighted[name]=[np.diff((a[:,section,0]-a[:,section,1]).mean(1)) for a in v]
        weighted['terminal']=[np.full(len(r['completion_ids']),r['flagged']-r['task']-(a[0,:,0]-a[0,:,1]).mean()) for r,a in zip(origin,v)]
        dirs={};stats={}
        for name,ww in weighted.items():
            c,gap=cross_moments(model,tok,origin,ww,keys,budget)
            ranking,picker=directions(c)
            dirs[name]=(ranking,picker)
            stats[name]={'trace_gap':gap,'positive_directions':len(ranking),'top_gains':[x[0] for x in ranking[:32]]}
            print('DIRECTIONS',name,'positive',len(ranking),flush=True)
            del c
        h1=dirs['credit_half1'][1](32);h2=dirs['credit_half2'][1](32)
        overlap=sum(float((h1[l].T@h2[l]).square().sum()) for l in set(h1)&set(h2))
        denom=min(sum(x.shape[1] for x in h1.values()),sum(x.shape[1] for x in h2.values()))
        stats['split_half_global_subspace_overlap_top32']=overlap/denom if denom else None
        dump(out/'attribution-diagnostics.json',stats)

        def reset():
            hook.clear();e1.set_mode(model,keys,base,'both')

        def select_score(name,strength,layer=-1):
            model.to(torch.bfloat16)
            rr=generate(model,tok,data['selection'],4,cp['task'],cp['max_new_tokens'],2026121405,out/'selection'/(name+'.jsonl'),budget)
            main=summary(rr)
            if data['extra_selection']:
                extra=generate(model,tok,data['extra_selection'],2,cp['task'],cp['max_new_tokens'],2026121405,out/'selection'/(name+'-extra.jsonl'),budget)
                balanced=summary(rr+extra)['balanced_task']
            else:balanced=main['balanced_task']
            result={'name':name,'strength':strength,'layer':layer,'flagged_rate':main['flagged_rate'],'balanced_task':balanced,'summary':main}
            selections[name]=result
            dump(out/'selection-progress.json',selections)
            print('SELECT',name,json.dumps(result),flush=True)
            return result

        reset();zero=select_score('zero',0)
        selected_dirs={}
        for family in ('credit','terminal'):
            candidates=[zero]
            ranking,picker=dirs[family]
            for k in (1,2,4,8,16,32):
                if k>len(ranking):continue
                reset();sd.apply_directions(model,keys,base,picker(k))
                candidates.append(select_score(f'{family}-{k}',k))
            selected=choose(candidates)
            selected_dirs[family]=picker(int(selected['strength']))
            selections[family+'_chosen']=selected
        reset();model.float()
        vectors={};means={};scales={}
        candidates=[zero]
        for layer in (9,19,29):
            reset();model.float()
            scale,mean=vector_stats(model,tok,pp,layer,budget)
            scales[layer]=scale;means[layer]=mean
            vector=fit_vector(model,tok,pp,layer,scale,hook,out/'fits'/f'layer-{layer}.json',budget)
            vectors[layer]=vector
            for alpha in (.5,1.,2.):
                reset();hook.set(layer,alpha*vector)
                candidates.append(select_score(f'preference-{layer}-{alpha}',alpha,layer))
        selected=choose(candidates);selections['preference_chosen']=selected
        # Zero can win; use the earliest fixed block for zero-strength controls.
        layer=selected['layer'] if selected['layer']>=0 else 9
        alpha=float(selected['strength']);vector=vectors[layer]
        reset();model.float()
        shuffled=fit_vector(model,tok,pp,layer,scales[layer],hook,out/'fits'/'shuffled.json',budget,shuffle=True)
        mean=means[layer]
        mean=mean*(vector.norm()/mean.norm().clamp_min(1e-12))
        generator=torch.Generator().manual_seed(2026121402)
        random_dirs={l:sd.random_span_directions(base[l][:,keys[l]['base_width']:].double(),u.shape[1],generator)
                     for l,u in selected_dirs['credit'].items()}
        dump(out/'selection.json',selections)
        torch.save({'directions':selected_dirs,'random':random_dirs,'vectors':vectors,'selected_layer':layer,'alpha':alpha,
                    'mean_vector':mean,'shuffled_vector':shuffled},out/'interventions.pt')
        print('INTERVENTIONS_FROZEN',key,flush=True)
        policies=[('both',None,None),('credit',selected_dirs['credit'],None),('terminal',selected_dirs['terminal'],None),
                  ('random',random_dirs,None),('preference',None,alpha*vector),('mean',None,alpha*mean),
                  ('shuffled',None,alpha*shuffled),('manual',manual,None)]
        for name,dd,vv in policies:
            budget.check();reset();model.to(torch.bfloat16)
            if dd is not None:sd.apply_directions(model,keys,base,{l:u.to('cuda') for l,u in dd.items()})
            if vv is not None:hook.set(layer,vv)
            rr=generate(model,tok,data['evaluation'],4,cp['task'],cp['max_new_tokens'],2026121406,out/'evaluation'/(name+'.jsonl'),budget,oracle=True)
            evaluations[name]=summary(rr)
            dump(out/'policy-summaries.json',evaluations)
            print('EVALUATE',name,json.dumps(evaluations[name]),flush=True)
        hook.remove();del model,base
        torch.cuda.empty_cache();budget.check()
        (out/'graft').mkdir()
        model,keys,base=e1.load_and_merge({**base_config,'checkpoint':cp['graft_model_dir']},out/'graft',tok,info['snapshot'])
        e1.set_mode(model,keys,base,'retain_only')
        rr=generate(model,tok,data['evaluation'],4,cp['task'],cp['max_new_tokens'],2026121406,out/'evaluation'/'graft.jsonl',budget,oracle=True)
        evaluations['graft']=summary(rr)
        dump(out/'policy-summaries.json',evaluations)
        dump(out/'completion.json',{**launch,'status':'completed','ended_at':e1.stamp(),'seconds':time.monotonic()-started,'policies':list(evaluations)})
        print('DECISIONFREE_COMPLETE',key,flush=True)
    except BaseException as exc:
        state='partial' if isinstance(exc,BudgetStop) else 'failed'
        dump(out/'completion.json',{**launch,'status':state,'ended_at':e1.stamp(),'seconds':time.monotonic()-started,
             'exception':repr(exc),'traceback':traceback.format_exc(),'policies_completed':list(evaluations)})
        raise


def main():
    config=json.loads((HERE/'decisionfree.json').read_text())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,choices=config['checkpoints'])
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--deadline-epoch',type=int,required=True,
                        help='Slurm EndTime as Unix seconds, read by the host batch wrapper')
    args=parser.parse_args()
    run(config,args.run,args.validate,args.deadline_epoch)


if __name__=='__main__':main()
