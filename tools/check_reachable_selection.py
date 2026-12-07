"""Synthetic mechanism check, explicitly separate from real concrete results."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.design.reachable_calibration import reachable_indices,choose,source_score,calibrate

def main():
    # Enumeration checks include deterministic ties and negative surpluses.
    rng=np.random.default_rng(20261104)
    for _ in range(300):
        m=rng.uniform(25,60,20);s=rng.uniform(1,5,20);g=rng.integers(100,110,20).astype(float)
        front=set(reachable_indices(m,s,g,40));u=(m-40)/s
        edges=sorted(set([0.]+u[u>=0].tolist()))
        qs=edges+[(a+b)/2 for a,b in zip(edges[:-1],edges[1:])]+[max(edges)+1]
        observed={i for q in qs if (i:=choose(m,s,g,40,q)) is not None}
        assert front==observed
    rng=np.random.default_rng(20261104);budgets=[0,1,3,5,10];stats={}
    for k in budgets:
        for method in ['all_pool','reachable']:stats[k,method]=dict(issued=0,failed=0,selected_costs=[],q=[],front_sizes=[])
    n=2000
    for repetition in range(n):
        mu=rng.uniform(28,62,(20,30));sigma=rng.uniform(2,5,(20,30))
        bias=rng.normal(0,6,(20,1));y=mu+bias+rng.normal(0,2,(20,30))
        cost=120+3*mu+rng.normal(0,8,(20,30))
        order=np.array([rng.permutation(30) for _ in range(20)])
        for k in budgets:
            all_scores=[];front_scores=[];test=None
            for source in range(20):
                support=order[source,:k];ids=order[source,k:]
                correction=k/(k+4/36)*float((y[source,support]-mu[source,support]).mean()) if k else 0.
                m=mu[source,ids]+correction;s=sigma[source,ids];g=cost[source,ids];truth=y[source,ids]
                if source<19:
                    all_scores.append(source_score(m,s,g,truth,40,False))
                    front_scores.append(source_score(m,s,g,truth,40,True))
                else:test=(m,s,g,truth)
            qa=calibrate(all_scores);qf=calibrate(front_scores);assert qf<=qa+1e-12
            m,s,g,truth=test;ia=choose(m,s,g,40,qa);iff=choose(m,s,g,40,qf)
            if ia is not None:assert iff is not None and g[iff]<=g[ia]+1e-10
            for method,q,index in [('all_pool',qa,ia),('reachable',qf,iff)]:
                d=stats[k,method];d['q'].append(q);d['front_sizes'].append(len(reachable_indices(m,s,g,40)))
                if index is not None:d['issued']+=1;d['failed']+=int(truth[index]<40);d['selected_costs'].append(g[index])
    rows=[]
    for (k,method),d in stats.items():
        lo,hi=proportion_confint(d['failed'],n,alpha=.05,method='wilson')
        rows.append(dict(k=k,method=method,independent_simulated_experiments=n,issuance=d['issued']/n,
            joint_failure=d['failed']/n,joint_failure_CI_lower=lo,joint_failure_CI_upper=hi,
            conditional_failure=d['failed']/d['issued'] if d['issued'] else np.nan,
            mean_selected_synthetic_cost=float(np.mean(d['selected_costs'])) if d['issued'] else np.nan,
            mean_q=float(np.mean(d['q'])),mean_test_front_size=float(np.mean(d['front_sizes'])),
            scope='synthetic_only_not_concrete_GWP'))
    pd.DataFrame(rows).to_csv(R/'results/reachable_selection_synthetic.csv',index=False)
    (R/'results/reachable_selection_checks.json').write_text(json.dumps(dict(status='passed',
        frontier_enumeration_cases=300,paired_fixed_budget_dominance_checks=n*len(budgets),
        empirical_risk_not_asserted_or_seed_selected=True,real_design_labels_read=False,
        registration_sha256=hashlib.sha256((R/'prereg_reachable_selection_exploratory.md').read_bytes()).hexdigest()),indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
