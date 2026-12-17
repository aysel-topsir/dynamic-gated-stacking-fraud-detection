from pathlib import Path
import csv,math,sys
from artifact_tool import Workbook,SpreadsheetFile
P=Path(__file__).resolve().parent; F=P/'final'; out=Path(sys.argv[1]) if len(sys.argv)>1 else F/'EXP42_Table9_S54_S57.xlsx'
wb=Workbook.create()
def parse(v):
 if v=='': return None
 if v in ('True','False'):return v=='True'
 try:
  if v.strip().lstrip('-').isdigit():return int(v)
  n=float(v);return n if math.isfinite(n) else None
 except (ValueError,TypeError):return v

def add_csv(name,fn):
 with (F/fn).open(newline='',encoding='utf-8') as f:rows=list(csv.reader(f))
 head=rows[0]; data=[[parse(v) for v in r] for r in rows[1:]]
 sh=wb.worksheets.add(name); n=len(rows);c=len(head)
 sh.get_range_by_indexes(0,0,n,c).values=[head]+data
 hr=sh.get_range_by_indexes(0,0,1,c);hr.format={'fill':'#193B4F','font':{'bold':True,'color':'#FFFFFF'},'wrap_text':True,'vertical_alignment':'center','row_height':44}
 sh.freeze_panes.freeze_rows(1)
 for k,h in enumerate(head):
  vals=[r[k] for r in data if r[k] is not None]; numeric=bool(vals) and all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in vals)
  col=sh.get_range_by_indexes(0,k,n,1)
  if numeric:
   col.format.column_width=19 if len(h)>18 else 15
   body=sh.get_range_by_indexes(1,k,n-1,1)
   body.set_number_format('0' if all(isinstance(v,int) for v in vals) else ('0.000000' if 'p_' in h.lower() or 'difference' in h.lower() else '0.0000'))
  else:
   length=max([len(str(v)) for v in vals]+[len(h)]);col.format.column_width=max(15,min(42,length+2))
 return sh

sh=wb.worksheets.add('Overview')
summary=[['EXP42 | Statistical reconstruction','Status / value'],['Scope','C150 matched-pair experiment; 300 observations, 150 pairs, 144 companies'],['OOF','600 predictions per model, 300 paired evaluations; two repeats'],['Bootstrap / permutation','10,000 / 10,000; company clustering; seed 21'],['Calibration bootstrap','2,000; company clustering; seed 223'],['Primary seven models','Complete; nine decision policies available'],['Archived table formats','S54a/b/d, S55, S56a/b, S57a/b; 243 rows'],['Manuscript S54','42 rows (six policies), including two omitted from archived S54a CSV'],['Archived S54b / S55 / S57a validation','Reproduced to floating-point tolerance'],['Archived S54 / S56 / S57b validation','Reproduced to floating-point tolerance'],['Archived calibration validation','Largest numerical difference ~1.58e-7; optimizer-level precision'],['S55 significance','6/30 Holm-30 significant; 6 favor M18'],['M18 pooled ROC-AUC',0.6762],['M18 within-pair concordance',0.74],['M18 Brier',0.2061918144284199],['M18 Log Loss',0.5803346484363536],['M18 quantile ECE',0.0477251599854423],['Status','Statistical tables complete; not a final Zenodo release'],['Remaining','S58 final cross-check, manuscript synchronization, 450-observation grouping disclosure, raw KAP provenance']]
sh.get_range_by_indexes(0,0,len(summary),2).values=summary;sh.get_range('A1:B1').format={'fill':'#193B4F','font':{'bold':True,'color':'#FFFFFF'},'row_height':26};sh.get_range('A1:A19').format.column_width=43;sh.get_range('B1:B19').format.column_width=90;sh.get_range('B2:B19').format.wrap_text=True;sh.get_range('A2:B19').format.row_height=28;sh.get_range('B13:B17').set_number_format('0.0000');sh.get_range('B14').set_number_format('0.00%');sh.freeze_panes.freeze_rows(1)
# Main manuscript-aligned views first; full exact numerical tables after.
for name,fn in [('Table9','Table9_Publication.csv'),('Table9_full','Table_09_Main.csv'),('S54_manuscript','S54_Publication.csv'),('S55_manuscript','S55_Publication.csv'),('S56_manuscript','S56_Publication.csv'),('S57_manuscript','S57_Publication.csv'),('S57_intensity','S57b_Intensity.csv'),('S54a_full','S54a_Classif_Perf.csv'),('S54b_CI','S54b_Cluster_CIs.csv'),('S54d_calibration','S54d_Calibration.csv'),('S55_full','S55_Paired_Stats.csv'),('S56a_fixed','S56a_Ablation_Fixed.csv'),('S56b_optimized','S56b_Ablation_Opt.csv'),('S57a_full','S57a_WithinPair.csv'),('S54_all9_policies','all_9_policies_pooled.csv'),('S55_old_vs_new','S55_significance_comparison.csv'),('Primary_old_vs_new','primary_model_comparison.csv'),('Table_change_audit','table_change_summary.csv'),('Ref_inference_audit','reference_inference_audit.csv'),('Ref_calibration_audit','reference_calibration_audit.csv'),('Ref_performance_audit','reference_performance_audit.csv'),('Ref_intensity_audit','reference_intensity_audit.csv')]:
 add_csv(name,fn)
SpreadsheetFile.export_xlsx(wb).save(str(out));print('Workbook:',out,flush=True)
print(wb.inspect({'kind':'region','sheet_id':'Table9','range':'A1:F8','max_chars':2500,'table_max_rows':8,'table_max_cols':6}).ndjson,flush=True)
