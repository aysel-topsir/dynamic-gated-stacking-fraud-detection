from pathlib import Path
import pandas as pd,numpy as np,importlib.util
P=Path('.'); R=next((P/'old').iterdir());T=R/'supplementary_tables/corrected';D=R/'matched_pair_experiment/data';s=importlib.util.spec_from_file_location('s',P/'final/statistical_engine.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
meta=pd.read_csv(D/'matched_dataset_150_pairs.csv').merge(pd.read_csv(D/'accounting_values_and_manipulations_150_pairs.csv')[['Pair_ID','Canonical_Company_ID','Verified_Manipulation_Amount','Relative_Manipulation_Intensity']],on=['Pair_ID','Canonical_Company_ID']);p=m.build_pair_table(pd.read_csv(R/'matched_pair_experiment/results/02_complete_oof_predictions_corrected.csv').query('Suite=="Primary_7"'),meta)
ref=pd.read_csv(T/'S57a_WithinPair.csv').set_index(['Model','Scope']);models=m.PRIMARY_7_MODELS; scopes=['Repeat_1','Repeat_2','Combined_Both_Repeats','Combined_EqualCompanyPeriod_Weighted'];
cache={}
for model in models:
 for scope in scopes+['Common149']:
  sub=p[p.Model.eq(model)].sort_values(['Repeat','Pair_ID']); sub=sub[sub.Repeat.eq(int(scope[-1]))] if scope.startswith('Repeat_') else sub; sub=sub[sub.Pair_ID.ne('COMP_042')] if scope=='Common149' else sub
  ow=np.where(sub.Pair_ID.isin(['COMP_041','COMP_042']),.5,1.) if scope==scopes[-1] else np.ones(len(sub));f,gi=np.unique(sub.Canonical_Company_ID.astype(str),return_inverse=True);n=len(f); cache[(model,scope)]=(n,np.bincount(gi,weights=ow,minlength=n),np.bincount(gi,weights=ow*sub.Concordance,minlength=n))
for name,keys in [('scope-major',[(mod,sc) for sc in scopes for mod in models]),('model-major',[(mod,sc) for mod in models for sc in scopes]),('model-major+common',[(mod,sc) for mod in models for sc in scopes+['Common149']]),('reset-each',[(mod,sc) for sc in scopes for mod in models])]:
 rng=np.random.default_rng(21);match=0; diffs=[]
 for k in keys:
  n,cw,cc=cache[k]; bw=(np.random.default_rng(21) if name=='reset-each' else rng).multinomial(n,np.full(n,1/n),size=10000);lo,hi=np.quantile((bw@cc)/(bw@cw),[.025,.975]);
  if k not in ref.index:continue
  r=ref.loc[k];d=max(abs(lo-r.Concordance_CI_Lo),abs(hi-r.Concordance_CI_Hi));match+=d<1e-10;diffs.append(d)
 print(name,match,'max',max(diffs))
