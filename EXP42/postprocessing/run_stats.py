from pathlib import Path
import ast, importlib.util, numpy as np, pandas as pd
from sklearn.metrics import *
P=Path(__file__).resolve().parent; R=next((P/'old').iterdir()); T=R/'supplementary_tables/corrected'; D=R/'matched_pair_experiment/data'; O=P/'new/results'; OUT=P/'final'; OUT.mkdir(exist_ok=True)
source=next(R.rglob('04_within_pair_stats_calibration.py')).read_text(); source=source.replace('[("C149", pairs_149), ("C150", pairs_150)]','[("C150", pairs_150)]').replace('p149_comb = pairs_149.copy()','p149_comb = pairs_150.copy()').replace('for ds in ("C149", "C150"):', 'for ds in ("C150",):')
# The corrected publication tables iterate scope-first, then model.
# This was independently reconstructed by reproducing all 28 reference WPC CIs.
start = source.index('    for ds_label, p_df in [("C150", pairs_150)]:')
end = source.index('    df_wp_sum = pd.DataFrame(summary_rows)', start)
source = source[:start] + """    for scope_label in ["Repeat_1", "Repeat_2", "Combined_Both_Repeats", "Combined_EqualCompanyPeriod_Weighted"]:
        for model in PRIMARY_7_MODELS:
            msub = pairs_150[pairs_150["Model"] == model].sort_values(["Repeat", "Pair_ID"]).reset_index(drop=True)
            base_weights = None
            if scope_label.startswith("Repeat_"):
                msub = msub[msub["Repeat"] == int(scope_label[-1])].reset_index(drop=True)
            elif scope_label == "Combined_EqualCompanyPeriod_Weighted":
                base_weights = np.where(msub["Pair_ID"].isin(["COMP_041", "COMP_042"]), 0.5, 1.0)
            summary_rows.append(analyze_subset(msub, "C150", scope_label, base_weights=base_weights))

""" + source[end:]
(OUT/'statistical_engine.py').write_text(source)
spec=importlib.util.spec_from_file_location('stats_engine',OUT/'statistical_engine.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
# Disable obsolete spreadsheet writes in historical script; export CSV instead.
class NullWriter:
 def __init__(self,*a,**kw): pass
 def __enter__(self):return self
 def __exit__(self,*a):pass
orig_writer=pd.ExcelWriter; orig_toexcel=pd.DataFrame.to_excel
pd.ExcelWriter=NullWriter; pd.DataFrame.to_excel=lambda *a,**kw:None
m.OUT=OUT
meta=pd.read_csv(D/'matched_dataset_150_pairs.csv'); a=pd.read_csv(D/'accounting_values_and_manipulations_150_pairs.csv'); meta=meta.merge(a[['Pair_ID','Canonical_Company_ID','Verified_Manipulation_Amount','Relative_Manipulation_Intensity']],on=['Pair_ID','Canonical_Company_ID'],validate='many_to_one'); assert len(meta)==300 and meta.Pair_ID.nunique()==150 and meta.Canonical_Company_ID.nunique()==144 and meta.Relative_Manipulation_Intensity.notna().all()
ref=pd.read_csv(R/'matched_pair_experiment/results/02_complete_oof_predictions_corrected.csv'); new=pd.read_csv(O/'EXP42_reproduced_oof.csv'); keys=['Dataset','Suite','Model','Repeat','Fold','Row_ID']; assert not new.duplicated(keys).any() and not ref.duplicated(keys).any(); assert new[keys].sort_values(keys).reset_index(drop=True).equals(ref[keys].sort_values(keys).reset_index(drop=True)); p7=new.query('Suite=="Primary_7"').copy(); rp7=ref.query('Suite=="Primary_7"').copy(); assert len(p7)==4200 and p7.Probability.between(0,1).all(); j=p7.merge(meta[['Row_ID','Pair_ID','Canonical_Company_ID','Class']],on='Row_ID',suffixes=('','_data')); assert (j.Pair_ID==j.Pair_ID_data).all() and (j.Canonical_Company_ID==j.Canonical_Company_ID_data).all() and (j.Actual==j.Class).all()
print('REFERENCE inference',flush=True); rpair=m.build_pair_table(rp7,meta); rci,rstat=m.paired_cluster_inference_block(rp7,rpair,'C150');
# Optional local resume of statistical checkpoint, with no change to estimators.
import sys
resume = '--resume' in sys.argv
pairs=m.build_pair_table(p7,meta)
if resume:
 ci=pd.read_csv(OUT/'ci_checkpoint.csv'); stat=pd.read_csv(OUT/'stat_checkpoint.csv'); wp=pd.read_csv(OUT/'wp_checkpoint.csv'); cal=pd.read_csv(OUT/'calibration_checkpoint.csv')
 binframes=[]
 for model in m.PRIMARY_7_MODELS:
  z=p7[p7.Model.eq(model)].sort_values(['Repeat','Pair_ID','Actual']).reset_index(drop=True)
  for strategy in ['quantile','uniform']:
   b,*_=m.calibration_bins(z.Actual.to_numpy(int),z.Probability.to_numpy(float),strategy=strategy);b['Dataset']='C150';b['Model']=model;binframes.append(b)
 bins=pd.concat(binframes,ignore_index=True)
else:
 print('NEW inference',flush=True); ci,stat=m.paired_cluster_inference_block(p7,pairs,'C150')
 print('WITHIN PAIR',flush=True); all_pairs,wp=m.compute_within_pair_analysis(p7,meta,meta); wp=wp.query('Scope != "Combined_Common149_Only"').copy()
 print('CALIBRATION',flush=True); cal,bins=m.compute_calibration_analysis(p7)
pd.ExcelWriter=orig_writer;pd.DataFrame.to_excel=orig_toexcel
for i,r in wp.iterrows():
 s=pairs[pairs.Model.eq(r.Model)]; s=s[s.Repeat.eq(int(r.Scope[-1]))] if r.Scope.startswith('Repeat_') else s; wp.loc[i,'Min_DeltaP']=s.Delta_P.min();wp.loc[i,'Max_DeltaP']=s.Delta_P.max()
labels=['<=1%','1%-5%','5%-20%','20%-82.09%','>82.09% (Extreme)'];pairs['Intensity_Band']=pd.cut(100*pairs.Relative_Manipulation_Intensity.abs(),[-np.inf,1,5,20,82.09,np.inf],labels=labels);strat=[]
for band in labels:
 for model in m.PRIMARY_7_MODELS:
  z=pairs[(pairs.Intensity_Band==band)&(pairs.Model==model)];strat.append(dict(Intensity_Band=band,N_Unique_Pairs=z.Pair_ID.nunique(),N_Pair_Evals=len(z),Model=model,Concordance=z.Concordance.mean(),Pct_DeltaP_Pos=100*z.Is_Pos.mean(),Mean_DeltaP=z.Delta_P.mean(),Median_DeltaP=z.Delta_P.median()))
strat=pd.DataFrame(strat); assert strat.groupby('Model').N_Unique_Pairs.sum().eq(150).all()
# Reuse pure original statistical functions without importing training dependencies.
at=ast.parse((P/'new/code/EXP42_adapted_matched_model.py').read_text()); fn=[n for n in at.body if isinstance(n,ast.FunctionDef) and n.name in ('eval_fold_metrics','summarize_suite')]; assert len(fn)==2
ns=dict(np=np,pd=pd,EPS=1e-8,REPORT_POLICIES=[c[4:] for c in new.columns if c.startswith('Thr_')]); ns.update({k:v for k,v in globals().items() if k.endswith('_score') or k in ['confusion_matrix','log_loss','matthews_corrcoef','brier_score_loss']}); exec(compile(ast.Module(body=fn,type_ignores=[]),'<original metric functions>','exec'),ns); summarize=ns['summarize_suite']
tables={}; all_perf=[]; all_fold=[]; ref_perf=[]
for name,suite in [('S54a_Classif_Perf','Primary_7'),('S56a_Ablation_Fixed','FixedAbl'),('S56b_Ablation_Opt','OptAbl')]:
 x,f=summarize(new,suite); rx,rf=summarize(ref,suite);
 if suite!='Primary_7':
  common=['Equal_Voting','M18_Hybrid']+(['Static_Weighted'] if suite=='OptAbl' else []); xx,ff=summarize(new,'Primary_7'); rxx,rff=summarize(ref,'Primary_7'); x=pd.concat([x,xx[xx.Model.isin(common)]],ignore_index=True); f=pd.concat([f,ff[ff.Model.isin(common)]],ignore_index=True); rx=pd.concat([rx,rxx[rxx.Model.isin(common)]],ignore_index=True);
 all_perf.append(x.assign(Suite=suite));all_fold.append(f.assign(Suite=suite));ref_perf.append(rx.assign(Suite=suite));old=pd.read_csv(T/(name+'.csv')); k=['Dataset','Eval_Set','Model','Policy']; tables[name]=old[k].merge(x,on=k,validate='one_to_one')[old.columns]; assert len(tables[name])==len(old)
perf=pd.concat(all_perf,ignore_index=True); perf.to_csv(OUT/'all_9_policies_pooled.csv',index=False);pd.concat(all_fold).to_csv(OUT/'all_9_policies_fold.csv',index=False);pd.concat(ref_perf).to_csv(OUT/'reference_all_9_policies.csv',index=False)
policies=['Fixed_0.500','Fixed_0.333','Inner_Accuracy','Inner_FPR25','Inner_F1','Inner_Balanced']; s54=perf[(perf.Suite=='Primary_7')&perf.Policy.isin(policies)].copy(); assert len(s54)==42; s54.to_csv(OUT/'S54_manuscript_six_policies.csv',index=False)
tables.update(S54b_Cluster_CIs=ci,S54d_Calibration=cal,S55_Paired_Stats=stat,S57a_WithinPair=wp,S57b_Intensity=strat)
for name,x in tables.items():
 old=pd.read_csv(T/(name+'.csv')); assert set(old.columns)<=set(x.columns), (name,set(old.columns)-set(x.columns)); assert len(x)==len(old),(name,len(x),len(old)); x=x[old.columns];tables[name]=x;x.to_csv(OUT/(name+'.csv'),index=False)
rows=[]
for model in m.PRIMARY_7_MODELS:
 c=ci[ci.Model==model].set_index('Metric'); p=tables['S54a_Classif_Perf'].query('Model==@model').set_index('Policy'); ca=cal.query('Model==@model').iloc[0]; w=wp.query('Model==@model').set_index('Scope'); f=p.loc['Inner_Accuracy'];g=p.loc['Inner_FPR25'];
 def ci_fmt(metric):
  q=c.loc[metric];return f'{q.Estimate_Pooled:.4f} [{q.Cluster_CI95_Lo:.4f}, {q.Cluster_CI95_Hi:.4f}]'
 q=c.loc['Within_Pair_Concordance']; wpc=w.loc['Combined_Both_Repeats']; rows.append(dict(Model=model,Pooled_ROC_AUC_95CI=ci_fmt('ROC_AUC'),FoldMean_ROC_AUC_SD=f'{f.FoldMean_ROC_AUC:.4f} ± {f.FoldSD_ROC_AUC:.4f}',Pooled_AP_95CI=ci_fmt('AP'),Pooled_Brier_95CI=ci_fmt('Brier'),Pooled_LogLoss_95CI=ci_fmt('LogLoss'),Calib_Slope_95CI=f'{ca.Calibration_Slope_Beta:.4f} [{ca.Slope_CI95_Lo:.4f}, {ca.Slope_CI95_Hi:.4f}]',ECE_Quantile10=round(ca.ECE_Quantile_10,4),InnerAcc_Accuracy_Pct=f'{100*f.FoldMean_Accuracy:.2f}% ± {100*f.FoldSD_Accuracy:.2f}%',InnerAcc_Recall_Pct=f'{100*f.FoldMean_Recall:.2f}%',InnerAcc_FPR_Pct=f'{100*f.FoldMean_FPR:.2f}%',InnerFPR25_Recall_Pct=f'{100*g.FoldMean_Recall:.2f}%',InnerFPR25_FPR_Pct=f'{100*g.FoldMean_FPR:.2f}%',WithinPair_Concordance_95CI=f'{100*q.Estimate_Pooled:.2f}% [{100*wpc.Concordance_CI_Lo:.2f}%, {100*wpc.Concordance_CI_Hi:.2f}%]',WithinPair_Concordance_EqCP_Pct=f'{100*w.loc["Combined_EqualCompanyPeriod_Weighted","Concordance"]:.2f}%'))
tables['Table_09_Main']=pd.DataFrame(rows);tables['Table_09_Main'].to_csv(OUT/'Table_09_Main.csv',index=False);pairs.to_csv(OUT/'pair_level_delta.csv',index=False);bins.to_csv(OUT/'calibration_bins.csv',index=False)
checks=[]
for name,df,k in [('S54b_Cluster_CIs',rci,['Dataset','Model','Metric']),('S55_Paired_Stats',rstat,['Dataset','Comparison','Metric'])]:
 old=pd.read_csv(T/(name+'.csv'));j=old.merge(df,on=k,suffixes=('_archived','_recalculated'),validate='one_to_one');df.to_csv(OUT/('reference_recomputed_'+name+'.csv'),index=False)
 for c in df.select_dtypes('number').columns:
  if c in k or c not in old:continue
  diff=(j[c+'_archived']-j[c+'_recalculated']).abs();checks.append(dict(Table=name,Column=c,Max_Absolute_Difference=diff.max(),N_Different_1e_10=int((diff>1e-10).sum())))
pd.DataFrame(checks).to_csv(OUT/'reference_inference_audit.csv',index=False)
for name,x in tables.items(): print(name,len(x),flush=True)
print('HOLM significant',stat[stat.Sig_Holm_All30_05][['Reference','Metric','Diff_M18_minus_Ref','Perm_P_Holm_All30']].to_string(index=False),flush=True); print(tables['Table_09_Main'].to_string(index=False),flush=True);print('DONE',flush=True)
