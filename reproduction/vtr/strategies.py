"""Reference-free, bounded strategies. Input is a question string, never labels."""
import hashlib
import re
import time
from . import prompts as P
from .evaluation import vote


class Budget:
    def __init__(self,engine,config,seed):
        self.engine=engine; self.config=config; self.seed=seed
        self.calls=[]; self.used=0; self.counter=0; self.exhausted=False

    def cost(self,prompt,output):
        return len(self.engine.encode(prompt))+output

    def call(self,kind,prompt,cap,hold=0,temperature=None):
        return self.batch(kind,[prompt],cap,hold,temperature)[0] if self.can(prompt,cap,hold) else None

    def can(self,prompt,cap,hold=0):
        ok=self.used+self.cost(prompt,cap)+hold <= self.config['token_budget']
        ok=ok and len(self.engine.encode(prompt))+cap <= self.config['max_model_len']
        if not ok: self.exhausted=True
        return ok

    def batch(self,kind,prompts,cap,hold=0,temperature=None):
        req=[]; reserved=hold
        for prompt in prompts:
            c=self.cost(prompt,cap)
            if self.used+reserved+c > self.config['token_budget'] or c > self.config['max_model_len']:
                self.exhausted=True; break
            reserved+=c
            # Independent deterministic stream per call; stable across resumption.
            s=int(hashlib.sha256(f'{self.seed}/{self.counter}'.encode()).hexdigest()[:8],16) % (2**31)
            req.append((kind,prompt,cap,s)); self.counter+=1
        if not req:return []
        result=self.engine.generate(req,temperature=temperature)
        self.calls.extend(result)
        self.used+=sum(x['prompt_tokens']+x['output_tokens'] for x in result)
        assert self.used <= self.config['token_budget']
        return [r['text'] for r in result]


def run_strategy(engine,question,strategy,config,seed):
    start=time.perf_counter()
    b=Budget(engine,config,seed)
    candidates=[]; tree=[]
    solve=P.SOLVE.format(question=question)
    cap=config['answer_tokens']
    if strategy=='single_response':
        candidates=b.batch('answer',[solve],cap)
    elif strategy=='parallel_sampling':
        # Each wave shares no KV cache. Max four simultaneous requests.
        while len(candidates) < config['width_max']:
            n=min(config['max_num_seqs'],config['width_max']-len(candidates))
            new=b.batch('answer',[solve]*n,cap)
            if not new:break
            candidates.extend(new)
    elif strategy=='iterative_refinement':
        first=b.call('answer',solve,cap)
        if first is not None:candidates.append(first)
        for _ in range(config['refinement_rounds']):
            if not candidates:break
            draft=candidates[-1]
            critique_prompt=P.CRITIQUE.format(question=question,draft=draft)
            # Reserve enough for a rewrite with the maximum-sized critique.
            # Actual rewrite is checked again after tokenization.
            rewrite_base=P.REWRITE.format(question=question,draft=draft,critique='')
            hold=b.cost(rewrite_base,cap)+config['critique_tokens']+8
            critique=b.call('critique',critique_prompt,config['critique_tokens'],hold=hold)
            if critique is None:break
            rewrite=b.call('answer',P.REWRITE.format(question=question,draft=draft,critique=critique),cap)
            if rewrite is None:break
            candidates.append(rewrite)
    elif strategy=='bounded_tree_search':
        frontier=[dict(path='',score=0,node=0)]
        for depth in range(config['tree_depth']):
            children=[]
            for parent in frontier:
                for branch in range(config['tree_branch_width']):
                    step_prompt=P.STEP.format(question=question,path=parent['path'])
                    complete_base=P.COMPLETE.format(question=question,path=parent['path'])
                    score_base=P.SCORE.format(question=question,path=parent['path'])
                    # Reserve scorer + one terminal solution even at the budget boundary.
                    hold=b.cost(complete_base,cap)+b.cost(score_base,config['score_tokens'])+2*config['step_tokens']+16
                    step=b.call('step',step_prompt,config['step_tokens'],hold=hold)
                    if step is None:break
                    path=(parent['path']+'\n'+step).strip()
                    rating=b.call('score',P.SCORE.format(question=question,path=path),config['score_tokens'],
                                  hold=b.cost(P.COMPLETE.format(question=question,path=path),cap),temperature=0)
                    if rating is None:raise RuntimeError('Scorer reservation failed')
                    m=re.fullmatch(r'\s*([0-3])\s*',rating)
                    score=int(m.group(1)) if m else -1
                    child=dict(node=len(tree)+1,parent=parent['node'],depth=depth+1,branch=branch,
                               path=path,score=score,rating=rating)
                    tree.append(child); children.append(child)
            if not children:break
            # Keep distinct paths. Ties favor earlier generated nodes; no references.
            frontier=sorted(children,key=lambda n:-n['score'])[:config['tree_beam_width']]
        # Complete the best retained partial paths. Extra terminal samples use remaining budget.
        for i in range(config['tree_terminal_max']):
            node=frontier[i % len(frontier)]
            answer=b.call('answer',P.COMPLETE.format(question=question,path=node['path']),cap)
            if answer is None:break
            candidates.append(answer)
    else:
        raise ValueError(strategy)
    selection_start=time.perf_counter()
    answer=vote(candidates)
    selection_seconds=time.perf_counter()-selection_start
    elapsed=time.perf_counter()-start
    return dict(answer=answer,candidates=candidates,candidate_count=len(candidates),
                failure_reason='no_parseable_answer' if answer is None else None,
                calls=b.calls,tree=[{k:v for k,v in n.items() if k!='path'} for n in tree],token_cost=b.used,
                input_tokens=sum(r['prompt_tokens'] for r in b.calls),
                output_tokens=sum(r['output_tokens'] for r in b.calls),
                verifier_tokens=sum(r['prompt_tokens']+r['output_tokens'] for r in b.calls if r['kind']=='score'),
                critique_tokens=sum(r['prompt_tokens']+r['output_tokens'] for r in b.calls if r['kind']=='critique'),
                latency_seconds=elapsed, selection_seconds=selection_seconds,
                budget_limited=b.exhausted)
