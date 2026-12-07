"""Feature-only source plans and explicit authorisation for label access."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SourcePlan:
    held_source: str
    seed: int
    trial_budget: int
    fit_record_ids: tuple
    calibration_record_ids: tuple
    test_record_ids: tuple
    calibration_sources: tuple
    purged_record_ids: tuple
    finite_source_quantile_possible: bool


def make_source_plan(features, held_source, seed, trial_budget=0, common_k_population=False):
    test=features[features.source_block.eq(held_source)]
    if test.empty:raise ValueError('Unknown held source')
    held_mixes=set(test.mix_id)
    rest=features[~features.source_block.eq(held_source)]
    purge=rest.mix_id.isin(held_mixes)
    purged=tuple(rest.loc[purge,'record_id'])
    rest=rest[~purge]
    eligible=features.groupby('source_block').mix_id.nunique().ge(8)
    required=11 if common_k_population else trial_budget+1
    rest28=rest[rest.age_d.eq(28)].groupby('source_block').mix_id.nunique()
    calibration_pool=sorted(s for s,n in rest28.items() if n>=required and eligible.get(s,False))
    salt=int(hashlib.sha256(held_source.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng((int(seed)+salt)%(2**32))
    finite=len(calibration_pool)>=19
    calibration=tuple(sorted(rng.choice(calibration_pool,size=min(19,len(calibration_pool)),replace=False).tolist()))
    cal=rest[rest.source_block.isin(calibration)]
    fit=rest[~rest.source_block.isin(calibration)]
    return SourcePlan(held_source,int(seed),int(trial_budget),tuple(fit.record_id),tuple(cal.record_id),
                      tuple(test.record_id),calibration,purged,finite)


class LabelAccess:
    """Prevent accidental role mixing in modelling code; not a filesystem security boundary."""
    def __init__(self,label_path,plan,authorised_trial_ids=(),evaluation_enabled=False):
        self.path=Path(label_path)
        self.plan=plan
        trials=set(authorised_trial_ids)
        if len(trials)>plan.trial_budget or not trials.issubset(set(plan.test_record_ids)):
            raise PermissionError('Trial access exceeds budget or held-source membership')
        self.roles={'fit':set(plan.fit_record_ids),'calibration':set(plan.calibration_record_ids),
                    'trial':trials,'evaluation':set(plan.test_record_ids) if evaluation_enabled else set()}

    def read(self,role,record_ids):
        requested=list(record_ids)
        if role not in self.roles or not set(requested).issubset(self.roles[role]):
            raise PermissionError('Label role or record IDs are not authorised')
        # Filter at the Parquet reader, so forbidden outcome rows are not returned.
        data=pd.read_parquet(self.path,columns=['record_id','strength_mpa'],
                             filters=[('record_id','in',requested)])
        indexed=data.set_index('record_id')['strength_mpa']
        if not set(requested).issubset(indexed.index):raise KeyError('Missing authorised labels')
        return indexed.reindex(requested).to_numpy()
