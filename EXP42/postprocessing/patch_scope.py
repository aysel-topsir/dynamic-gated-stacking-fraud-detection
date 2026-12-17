from pathlib import Path
p=Path('run_stats.py'); s=p.read_text(); marker="(OUT/'statistical_engine.py').write_text(source)"; assert marker in s
replacement='''# The corrected publication tables iterate scope-first, then model.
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
(OUT/'statistical_engine.py').write_text(source)'''
# Split previous one-line source generator so patch is a normal statement.
s=s.replace('; '+marker,'\n'+replacement,1);p.write_text(s)
