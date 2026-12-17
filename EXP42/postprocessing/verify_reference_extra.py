from pathlib import Path
import pandas as pd,numpy as np
s=Path('run_stats.py').read_text(); exec(s[:s.index("print('REFERENCE inference'")])
# Archived calibration table reproduced without using its values as targets.
cal,bins=m.compute_calibration_analysis(rp7); pd.ExcelWriter=orig_writer;pd.DataFrame.to_excel=orig_toexcel
old=pd.read_csv(T/'S54d_Calibration.csv'); k=['Dataset','Model']; j=old.merge(cal,on=k,suffixes=('_archived','_recalculated'),validate='one_to_one');rows=[]
for col in old.select_dtypes('number').columns:
 delta=(j[col+'_archived']-j[col+'_recalculated']).abs();rows.append(dict(Table='S54d_Calibration',Column=col,Max_Absolute_Difference=delta.max(),N_Different_1e_10=int((delta>1e-10).sum())))
cal[old.columns].to_csv(OUT/'reference_recomputed_S54d_Calibration.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'reference_calibration_audit.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
