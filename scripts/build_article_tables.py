"""Create the three historical TeX inputs and the three rotation and iteration tables from CSVs."""
from pathlib import Path
import argparse
import csv
from statistics import median

def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def emit(path,lines):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main(root, out, refit_panels=None):
    emp=root/"empirical"
    dest=out/"empirical"
    M={(r["panel"],r["method"]):r for r in rows(emp/"grid_metrics.csv")}
    CI={(r["panel"],r["compared"],r["reference"],int(r["block_months"])):r for r in rows(emp/"paired_intervals.csv")}
    us,g=ps=("us375","global500")
    blend="hard_1_blend_0.05"
    cp="hard_1_projection_0.05"
    def pct(v):return f"{v:.2f}"+r"\%"
    def metric(p,m,k):return float(M[p,m][k])
    def vol(p,m):return metric(p,m,"annualized_volatility_pct")
    def turn(p,m):return metric(p,m,"mean_monthly_one_way_turnover_pct")
    def eligible(p,m):return int(M[p,m]["eligible_months"])
    def change(p,m):return pct(100*metric(p,m,"median_relative_correlation_change"))
    def density(p):return pct(100*metric(p,"soft_3_raw","median_residual_density"))
    def diff(p,r):
        z=CI[p,cp,r,3]
        return "$"+format(float(z['difference_pp']),'+.3f')+r"$ ($["+format(float(z['low_pp']),'.3f')+", "+format(float(z['high_pp']),'.3f')+"]$)"
    total=int(M[us,'soft_3_raw']['months'])
    assert total==312 and all(int(r['months'])==total for r in M.values())
    assert all(eligible(p,m)==0 for p,m in M if m.startswith('hard_') and m.endswith('_raw'))
    for p in ps:
        assert eligible(p,'soft_3_raw')==total
        assert metric(p,'hard_3_raw','median_residual_density')==metric(p,'soft_3_raw','median_residual_density')
    controls={r["case"]:r for r in rows(emp/"prior_single_family_controls.csv") if r["period"]=="all" and r["method"]=="poet"}
    nested=[r for r in rows(emp/"prior_nested_dimension_summary.csv") if r["period"]=="all" and r["method"]=="poet"]
    assert all(float(r["eligible_months_maximum"])==0 for r in nested)
    n100=next(r['panels'] for r in nested if int(r["p"])==100)
    nall=sum(int(r['panels']) for r in nested)
    ninv=controls["control_investment_p100"]["eligible_months"]
    nprof=controls["control_profitability_p100"]["eligible_months"]
    findings=[
    rf"Figure~\ref{{fig:threshold-eligibility}} shows that hard thresholding failed the eigenvalue test in every window at every tested multiplier. Soft thresholding at multiplier two passed in {eligible(us,'soft_2_raw')} of {total} US windows and {eligible(g,'soft_2_raw')} of {total} global windows. At multiplier three it passed in all {total} windows of each panel. At this multiplier both rules retained the same median share of off-diagonal residual pairs, {density(us)} in US 375 and {density(g)} in Global 500. At a common cutoff the two rules select the same pairs except for ties. Soft thresholding also reduces the magnitude of each retained covariance. The retained share alone therefore gives little guidance about positive definiteness.",
    rf"Composition also mattered. At hard multiplier one, all {nall} mixed-family US panels failed throughout. At dimension 100, the size--investment and size--operating-profitability controls passed in {ninv} and {nprof} months, respectively. All {n100} mixed-family draws of that dimension failed in every month. These draws share series and dates.",
    rf"Both repairs attained all tested floors. In each window we divided the Frobenius distance between the original and repaired correlation matrices by the Frobenius norm of the original. At hard multiplier one and floor $0.05$, the median of this ratio was {change(us,blend)} for shrinkage towards the identity and {change(us,cp)} for nearest-correlation repair in US 375. The corresponding changes in Global 500 were {change(g,blend)} and {change(g,cp)}. These distances measure how much the repair alters the estimate. The population correlation matrix is unobserved.",
    rf"Table~\ref{{tab:historical-risk}} gives gross annualised volatility and turnover. The volatility differences in percentage points (nearest-correlation projection minus shrinkage towards the identity) were {diff(g,blend)} in Global 500 and {diff(us,blend)} in US 375. Compared with the sample covariance, nearest-correlation repair gave higher volatility in both panels, {diff(g,'sample')} in Global 500 and {diff(us,'sample')} in US 375. Relative to linear shrinkage, the differences were {diff(g,'linear')} and {diff(us,'linear')}, respectively.",
    r"The $95\%$ percentile intervals use paired resampling of three-month blocks of fitted strategy returns. They are exploratory and unadjusted for multiple comparisons. Returns exclude transaction costs. Supplement Section~D.5 gives the six-month intervals, the sensitivity to the correlation floor and the turnover comparisons. All historical calculations are classical."]
    emit(dest/'final_findings.tex',['\n\n'.join(findings)])
    table=[r"\begin{table}[t]",r"\caption{Annualised gross realised volatility and mean monthly one-way turnover (percent). Both repairs use hard thresholding at multiplier one and floor $0.05$. DB denotes shrinkage towards the identity and CP denotes nearest-correlation projection.}\label{tab:historical-risk}",
    r"\centering\small\setlength{\tabcolsep}{3pt}",r"\begin{tabularx}{\linewidth}{@{}Yrrrr@{}}",r"\toprule",
    r" & \multicolumn{2}{c}{US 375} & \multicolumn{2}{c}{Global 500} \\",r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",r"Strategy & Volatility & Turnover & Volatility & Turnover \\",r"\midrule"]
    for label,m in (("Sample covariance","sample"),("Linear shrinkage","linear"),("Diagonal residuals","diagonal"),("Hard 1, DB",blend),("Hard 1, CP",cp),("Soft 3, unrepaired","soft_3_raw")):
        table.append(" & ".join([label]+[f"{f(p,m):.2f}" for p in ps for f in (vol,turn)])+r" \\")
    emit(dest/'panel_repair_results.tex',table+[r"\bottomrule",r"\end{tabularx}",r"\end{table}"])
    floor=[r"\begin{table}[t]",r"\caption{Annualised realised volatility (percent) by correlation floor at hard multiplier one. DB denotes shrinkage towards the identity and CP denotes nearest-correlation projection. All displayed estimates meet their floor.}\label{tab:hist-floors}",r"\centering\small",r"\begin{tabular}{@{}rrrrr@{}}",*table[4:7],r"Floor & DB & CP & DB & CP \\",r"\midrule"]
    for f in ("0.001","0.01","0.05","0.1"):
        floor.append(" & ".join([f]+[f"{vol(p,'hard_1_'+kind+'_'+f):.3f}" for p in ps for kind in ("blend","projection")])+r" \\")
    emit(dest/'panel_grid_table.tex',floor+[r"\bottomrule",r"\end{tabular}",r"\end{table}","",r"The archived grid gives the proportion passing the eigenvalue test, the magnitude of each repair, realised volatility and turnover for every threshold and floor combination."])
    rdata=rows(root/'supplement/rotation_residual_panels.csv')
    refits = rows(root / 'supplement/refit_panels.csv')
    tab = [r"\begin{table}[t]",
           r"\caption{Concentrated rotations on 100 panels at $c_P=c_\tau=1$. We compare each thresholded residual with that of exact sample POET. The columns give the median number of unordered pairs that change retention status, the number of panels with identical support and the median paired percentage increase in relative Frobenius loss.}\label{tab:rotation-residuals}",
           r"\centering\small\setlength{\tabcolsep}{3.6pt}",
           r"\begin{tabularx}{\linewidth}{@{}Yrrr@{}}",r"\toprule",
           r"Method & \shortstack[r]{Changed\\pairs} & \shortstack[r]{Same support\\(panels)} & \shortstack[r]{Excess\\loss (\%)} \\",
           r"\midrule",r"\multicolumn{4}{@{}l}{\emph{Common covariance held fixed}} \\"]
    methods = (("subtractive", "Subtractive"), ("projected", "Projected"),
               ("projected_subtractive_diagonal", "Hybrid"),
               ("least_squares", "Least squares"), ("one_more_update", "Extra update"))
    for m, label in methods:
        if m == "least_squares":
            tab.extend([r"\addlinespace[3pt]",r"\multicolumn{4}{@{}l}{\emph{Common covariance re-estimated}} \\"])
        changed_fit = m in ("least_squares", "one_more_update")
        if changed_fit:
            ids = [z for z in refits if z["cohort"] == "archived_selection"
                   and z["shape"] == "concentrated" and z["method"] == m]
        else:
            ids = [z for z in rdata if z["cohort"] == "archived_selection"
                   and z["shape"] == "concentrated" and z["residual"] == m
                   and z["threshold"] == "hard" and float(z["multiplier"]) == 1]
        assert len(ids) == len(set(z['rep'] for z in ids)) == 100
        counts = [int(z["changed_unordered_pairs"]) for z in ids]
        loss = median(float(z['excess_loss_pct']) for z in ids)
        value = f"{loss:.6f}" if changed_fit else f"{loss:.2f}"
        tab.append(f"{label} & {median(counts):g} & {counts.count(0)} & {value}"+r" \\")
    emit(out/'tables/rotation_support.tex', tab+[r"\bottomrule",r"\end{tabularx}",r"\end{table}"])

    it = [r"\begin{table*}[t]",
          r"\caption{Direct reconstruction and least-squares refitting after $m$ block updates from a Gaussian start. At each strength $s$, the same 100 panels enter every row. Entry counts common covariances within $b$ of $C_k$ in maximum-entry norm. PD counts assembled estimates with minimum eigenvalue above $10^{-8}$. Loss is the median paired percentage increase in relative Frobenius loss over exact sample POET, including indefinite estimates. We use hard thresholding at $c_\tau=1$.}\label{tab:refit-iterations}",
          r"\centering\small\setlength{\tabcolsep}{4.5pt}",
          r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rlrrrrrrrrr@{}}",
          r"\toprule",
          r"& & \multicolumn{3}{c}{$s=1$} & \multicolumn{3}{c}{$s=0.75$} & \multicolumn{3}{c}{$s=0.5$} \\",
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
          r"$m$ & Fit & Entry & PD & Loss (\%) & Entry & PD & Loss (\%) & Entry & PD & Loss (\%) \\",
          r"\midrule"]
    for m in range(4):
        if m:
            it.append(r"\addlinespace[2pt]")
        for method, name in (("direct", "Direct"), ("least_squares", "Refit")):
            line = [str(m) if method == "direct" else "", name]
            for strength in (1., .75, .5):
                ids = [z for z in refits if z["shape"] == "block" and z["method"] == method
                       and int(z["updates"]) == m and float(z["strength"]) == strength]
                assert len(ids) == len(set(z["rep"] for z in ids)) == 100
                loss = median(float(z["excess_loss_pct"]) for z in ids)
                loss_str = f"{loss:.2f}" if abs(loss) >= .1 else f"{loss:.6f}".rstrip("0")
                line += [str(sum(float(z["entry_in_b"]) <= 1 for z in ids)),
                         str(sum(int(z["eligible"]) for z in ids)), loss_str]
            it.append(" & ".join(line)+r" \\")
    emit(out/'tables/refit_iterations.tex', it+[r"\bottomrule",r"\end{tabular*}",r"\end{table*}"])
    fresh=[r"\begin{table}[t]",r"\caption{Fraction of assembled estimates passing the eigenvalue test for concentrated rotations at $c_P=1$ in two new samples. Each within-panel comparison holds the factor estimate and rotation fixed. The column headings give the threshold rule and multiplier.}\label{tab:rotation-fresh-thresholds}",r"\centering\small\setlength{\tabcolsep}{3pt}",r"\begin{tabularx}{\linewidth}{@{}Yrrr@{}}",r"\toprule",r"Cohort and residual & Hard 1 & Hard 1.5 & Soft 1 \\",r"\midrule"]
    for cohort,n in (('fresh_30_seed_7',30),('fresh_100',100)):
        if n==100:
            fresh.append(r"\addlinespace")
        for method in ("subtractive","projected"):
            line=[f"{n} panels, {method}"]
            for rule,c in (("hard",1),("hard",1.5),("soft",1)):
                sub=[z for z in rdata if z["cohort"]==cohort and z["residual"]==method and z["shape"]=="concentrated" and z["threshold"]==rule and float(z["multiplier"])==c]
                assert len(sub)==len(set(z["rep"] for z in sub))==n
                line.append(f"{sum(int(z['eligible']) for z in sub)}/{n}")
            fresh.append(" & ".join(line)+r" \\")
    emit(out/'tables/rotation_residual_fresh.tex',fresh+[r"\bottomrule",r"\end{tabularx}",r"\end{table}"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--out",type=Path,default=Path('outputs/article'))
    p.add_argument("--refit-panels", type=Path, help="Use a regenerated refit_panels.csv in place of the archived panels.")
    args=p.parse_args()
    main(args.root, args.out, args.refit_panels)
