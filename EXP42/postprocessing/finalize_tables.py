from pathlib import Path
import pandas as pd,numpy as np,importlib.util,hashlib,sys,json
P=Path(__file__).resolve().parent;OUT=P/'final';R=next((P/'old').iterdir());T=R/'supplementary_tables/corrected';D=R/'matched_pair_experiment/data';O=P/'new/results'
# Reference intensity audit using the actual archived paired predictions.
s=importlib.util.spec_from_file_location('s',OUT/'statistical_engine.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
meta=pd.read_csv(D/'matched_dataset_150_pairs.csv').merge(pd.read_csv(D/'accounting_values_and_manipulations_150_pairs.csv')[['Pair_ID','Canonical_Company_ID','Verified_Manipulation_Amount','Relative_Manipulation_Intensity']],on=['Pair_ID','Canonical_Company_ID'],validate='many_to_one')
ref=pd.read_csv(R/'matched_pair_experiment/results/02_complete_oof_predictions_corrected.csv').query('Suite=="Primary_7"');p=m.build_pair_table(ref,meta)
labels=['<=1%','1%-5%','5%-20%','20%-82.09%','>82.09% (Extreme)'];p['Intensity_Band']=pd.cut(100*p.Relative_Manipulation_Intensity.abs(),[-np.inf,1,5,20,82.09,np.inf],labels=labels);rr=[]
for band in labels:
 for model in m.PRIMARY_7_MODELS:
  z=p[(p.Intensity_Band==band)&(p.Model==model)];rr.append(dict(Intensity_Band=band,N_Unique_Pairs=z.Pair_ID.nunique(),N_Pair_Evals=len(z),Model=model,Concordance=z.Concordance.mean(),Pct_DeltaP_Pos=100*z.Is_Pos.mean(),Mean_DeltaP=z.Delta_P.mean(),Median_DeltaP=z.Delta_P.median()))
rr=pd.DataFrame(rr);old=pd.read_csv(T/'S57b_Intensity.csv');k=['Intensity_Band','Model'];j=old.merge(rr,on=k,suffixes=('_archived','_recalculated'),validate='one_to_one'); rows=[]
for col in old.select_dtypes('number').columns:
 delta=(j[col+'_archived']-j[col+'_recalculated']).abs();rows.append(dict(Table='S57b_Intensity',Column=col,Max_Absolute_Difference=delta.max(),N_Different_1e_10=int((delta>1e-10).sum())))
print(pd.DataFrame(rows).to_string(index=False)); assert all(x['N_Different_1e_10']==0 for x in rows)
rr.to_csv(OUT/'reference_recomputed_S57b_Intensity.csv',index=False);pd.DataFrame(rows).to_csv(OUT/'reference_intensity_audit.csv',index=False)
# Reference and EXP42 performance checks: every numerical field against archive / training workbook.
perf=pd.read_csv(OUT/'all_9_policies_pooled.csv');rp=pd.read_csv(OUT/'reference_all_9_policies.csv');aud=[]
for name,suite,sh in [('S54a_Classif_Perf','Primary_7','Primary_7_Pooled'),('S56a_Ablation_Fixed','FixedAbl','FixedAbl_Pooled'),('S56b_Ablation_Opt','OptAbl','OptAbl_Pooled')]:
 k=['Dataset','Eval_Set','Model','Policy'];a=pd.read_csv(T/(name+'.csv'));b=rp.query('Suite==@suite');j=a.merge(b,on=k,suffixes=('_old','_new'),validate='one_to_one');assert len(j)==len(a)
 for c in a.select_dtypes('number').columns:
  dd=(j[c+'_old']-j[c+'_new']).abs();aud.append(dict(Table=name,Column=c,Max_Absolute_Difference=dd.max(),N_Different_1e_10=int((dd>1e-10).sum())))
 # EXP42 training metrics recomputed from OOF compared to archived comparison CSV (independent of workbook formatting).
 x=pd.read_csv(O/'EXP42_metric_comparison.csv');x=x[x.Suite.eq(suite)];q=perf[(perf.Suite.eq(suite))&(perf.Policy.eq('Fixed_0.500'))].merge(x,on=['Suite','Model'],validate='one_to_one');assert len(q)==len(x)
 for c in ['ROC_AUC','AP','Brier','LogLoss']:
  assert np.allclose(q['Pooled_'+c],q[c+'_Reproduced'],atol=1e-12,rtol=0)
pd.DataFrame(aud).to_csv(OUT/'reference_performance_audit.csv',index=False);assert all(x['N_Different_1e_10']==0 for x in aud)
# Publication-aligned compact views, no manual rounding at calculation stage.
models=m.PRIMARY_7_MODELS; order={v:i for i,v in enumerate(models)}
policies=['Fixed_0.500','Fixed_0.333','Inner_Accuracy','Inner_FPR25','Inner_F1','Inner_Balanced'];porder={v:i for i,v in enumerate(policies)}
z=pd.read_csv(OUT/'S54_manuscript_six_policies.csv');z=z.assign(_p=z.Policy.map(porder),_m=z.Model.map(order)).sort_values(['_p','_m']); v=z[['Policy','Model']].copy()
for col,metric in [('ACC (%)','Accuracy'),('W-F1 (%)','Weighted_F1'),('Prec1 (%)','Precision'),('Recall1 (%)','Recall'),('F1_1 (%)','F1'),('Spec (%)','Specificity')]:v[col]=100*z['FoldMean_'+metric].to_numpy()
v['MCC']=z.FoldMean_MCC.to_numpy();v.to_csv(OUT/'S54_Publication.csv',index=False)
s=pd.read_csv(OUT/'S55_Paired_Stats.csv');s[['Reference','Metric','Diff_M18_minus_Ref','Unadj_CI95_Lo','Unadj_CI95_Hi','Perm_P_Raw','Perm_P_Holm_All30','Sig_Holm_All30_05']].to_csv(OUT/'S55_Publication.csv',index=False)
views=[]
for suite,name,alpha,static in [('FixedAbl','S56a_Ablation_Fixed','Static_Weighted_FixedAlpha','Static_Weighted_Unconstrained'),('OptAbl','S56b_Ablation_Opt','Static_Weighted_TunedAlpha','Static_Weighted')]:
 a=pd.read_csv(OUT/(name+'.csv')).query('Policy=="Fixed_0.500"').set_index('Model'); seq=['M18_Hybrid','Without_TabPFN','Without_XGBoost','Without_RF','Without_BT','Without_Meta_FS','Without_Weight_Constraint',alpha,static,'Equal_Voting']; a=a.loc[seq].reset_index();v=pd.DataFrame({'Regime':suite,'Model':a.Model});
 for col,metric in [('ACC (%)','Accuracy'),('Recall1 (%)','Recall'),('F1_1 (%)','F1'),('Spec (%)','Specificity')]:v[col]=100*a['FoldMean_'+metric]
 for col in ['ROC_AUC','AP','Brier','LogLoss']:v[col]=a['Pooled_'+col]
 views.append(v)
pd.concat(views,ignore_index=True).to_csv(OUT/'S56_Publication.csv',index=False)
w=pd.read_csv(OUT/'S57a_WithinPair.csv').query('Scope=="Combined_Both_Repeats"').set_index('Model').loc[models].reset_index();v=w[['Model','Pct_DeltaP_Pos','Pct_Ties','Pct_DeltaP_Neg','Mean_DeltaP','Median_DeltaP']].copy();v.insert(4,'WPC (%)',100*w.Concordance);v.insert(5,'WPC CI lower (%)',100*w.Concordance_CI_Lo);v.insert(6,'WPC CI upper (%)',100*w.Concordance_CI_Hi);v.to_csv(OUT/'S57_Publication.csv',index=False)
a=pd.read_csv(OUT/'S54b_Cluster_CIs.csv').pivot(index='Model',columns='Metric',values='Estimate_Pooled').loc[models].reset_index();a['Within_Pair_Concordance']*=100;a.to_csv(OUT/'Table9_Publication.csv',index=False)
# Numeric changes for every field of each original corrected table.
keymap={'S54a_Classif_Perf':['Dataset','Eval_Set','Model','Policy'],'S54b_Cluster_CIs':['Dataset','Model','Metric'],'S54d_Calibration':['Dataset','Model'],'S55_Paired_Stats':['Dataset','Comparison','Metric'],'S56a_Ablation_Fixed':['Dataset','Eval_Set','Model','Policy'],'S56b_Ablation_Opt':['Dataset','Eval_Set','Model','Policy'],'S57a_WithinPair':['Dataset','Scope','Model'],'S57b_Intensity':['Intensity_Band','Model']}
changes=[]; summaries=[]
for name,keys in keymap.items():
 old=pd.read_csv(T/(name+'.csv'));new=pd.read_csv(OUT/(name+'.csv'));assert len(new)==len(old);j=old.merge(new,on=keys,suffixes=('_old','_new'),validate='one_to_one');assert len(j)==len(old)
 nc=0;total=0
 for col in old.select_dtypes('number').columns:
  delta=j[col+'_new']-j[col+'_old'];total+=len(delta);mask=delta.abs()>1e-10;nc+=mask.sum()
  for i in j.index[mask]:changes.append(dict(Table=name,Key=' | '.join(str(j.loc[i,k]) for k in keys),Field=col,Reference=j.loc[i,col+'_old'],EXP42=j.loc[i,col+'_new'],Difference=delta.loc[i]))
 summaries.append(dict(Table=name,Rows=len(new),Numeric_Cells=total,Changed_Numeric_Cells=int(nc)))
pd.DataFrame(changes).to_csv(OUT/'numeric_changes_all_tables.csv',index=False);pd.DataFrame(summaries).to_csv(OUT/'table_change_summary.csv',index=False)
# Exact model-level comparisons and changed statistical decisions.
old=pd.read_csv(T/'S55_Paired_Stats.csv'); new=pd.read_csv(OUT/'S55_Paired_Stats.csv');k=['Reference','Metric'];j=old.merge(new,on=k,suffixes=('_Reference','_EXP42'),validate='one_to_one');j[['Reference','Metric','Diff_M18_minus_Ref_Reference','Diff_M18_minus_Ref_EXP42','Perm_P_Holm_All30_Reference','Perm_P_Holm_All30_EXP42','Sig_Holm_All30_05_Reference','Sig_Holm_All30_05_EXP42']].to_csv(OUT/'S55_significance_comparison.csv',index=False)
comp=pd.read_csv(O/'EXP42_metric_comparison.csv').query('Suite=="Primary_7"').copy();comp.to_csv(OUT/'primary_model_comparison.csv',index=False)
print('Final table views and audits generated',flush=True)
