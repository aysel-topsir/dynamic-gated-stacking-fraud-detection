from pathlib import Path
import pandas as pd, numpy as np
s=Path('run_stats.py').read_text(); exec(s[:s.index("print('REFERENCE inference'")]);
print('RECOMPUTE REFERENCE S57',flush=True)
_,rw=m.compute_within_pair_analysis(rp7,meta,meta);print('RECOMPUTE EXP42 S57',flush=True)
pairs,wp=m.compute_within_pair_analysis(p7,meta,meta)
pd.ExcelWriter=orig_writer;pd.DataFrame.to_excel=orig_toexcel
for data,frame in [(rp7,rw),(p7,wp)]:
 q=m.build_pair_table(data,meta)
 for i,r in frame.iterrows():
  z=q[q.Model.eq(r.Model)];z=z[z.Repeat.eq(int(r.Scope[-1]))] if r.Scope.startswith('Repeat_') else z
  frame.loc[i,'Min_DeltaP']=z.Delta_P.min();frame.loc[i,'Max_DeltaP']=z.Delta_P.max()
old=pd.read_csv(T/'S57a_WithinPair.csv');keys=['Dataset','Scope','Model']; merged=old.merge(rw,on=keys,suffixes=('_archived','_recalculated'),validate='one_to_one');
rows=[]
for col in old.select_dtypes('number').columns:
 delta=(merged[col+'_archived']-merged[col+'_recalculated']).abs(); rows.append({'Table':'S57a_WithinPair','Column':col,'Max_Absolute_Difference':delta.max(),'N_Different_1e_10':int((delta>1e-10).sum())})
print(pd.DataFrame(rows).to_string(index=False)); assert all(x['N_Different_1e_10']==0 for x in rows)
rw[old.columns].to_csv(OUT/'reference_recomputed_S57a_WithinPair.csv',index=False)
wp=wp[old.columns];wp.to_csv(OUT/'S57a_WithinPair.csv',index=False)
wp.to_csv(OUT/'wp_checkpoint.csv',index=False)
tab=pd.read_csv(OUT/'Table_09_Main.csv');w=wp.query('Scope=="Combined_Both_Repeats"').set_index('Model');
for i,r in tab.iterrows():
 a=w.loc[r.Model];tab.loc[i,'WithinPair_Concordance_95CI']=f'{100*a.Concordance:.2f}% [{100*a.Concordance_CI_Lo:.2f}%, {100*a.Concordance_CI_Hi:.2f}%]'
tab.to_csv(OUT/'Table_09_Main.csv',index=False)
audit=pd.read_csv(OUT/'reference_inference_audit.csv'); pd.concat([audit,pd.DataFrame(rows)],ignore_index=True).to_csv(OUT/'reference_inference_audit.csv',index=False)
print('NEW TABLE 9 WPC',tab[['Model','WithinPair_Concordance_95CI']].to_string(index=False))
