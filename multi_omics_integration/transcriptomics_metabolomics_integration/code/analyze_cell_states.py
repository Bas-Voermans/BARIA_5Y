"""Test focused liver-cell-state hypotheses using stored donor pseudobulks.

This analysis consumes the previously exported per-donor, per-population gene
summaries. It does not reload the single-nucleus atlas or treat nuclei as
independent participants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests


HSC_QUIESCENT = "C05: Quiescent HSCs"
HSC_ACTIVATED = "C07: Activated HSCs"
HSC_TRANSITIONAL = "C27: Transitional HSCs"
LSEC = "C02: LSECs"
TRANSIENT_LSEC = "C12: Transient LSECs"
CENTRAL_VEIN_EC = "C18: Central Vein ECs"
CHOLANGIOCYTES = "C04: KRT19+ PKHD1+ Cholangiocytes (non-inflammatory)"

HSC_GENES = ["VIPR1", "PTGIR", "TBXA2R"]
GENE_POPULATIONS = {
    "VIPR1": [HSC_QUIESCENT, HSC_ACTIVATED],
    "PTGIR": [HSC_QUIESCENT, HSC_ACTIVATED],
    "TBXA2R": [HSC_QUIESCENT, HSC_ACTIVATED],
    "SMAD6": [LSEC, TRANSIENT_LSEC, CENTRAL_VEIN_EC],
    "MTCL1": [CHOLANGIOCYTES, LSEC, CENTRAL_VEIN_EC],
}

FOCUSED_METABOLITES = {
    "PTGIR": ["3-(4-hydroxyphenyl)lactate", "phenyllactate (PLA)"],
    "SMAD6": ["N-acetyltryptophan"],
    "MTCL1": ["linoleoyl-linoleoyl-glycerol (18:2/18:2) [1]"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spearman(frame: pd.DataFrame, x: str, y: str) -> dict[str, float]:
    valid = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(valid) < 8 or valid[x].nunique() < 3 or valid[y].nunique() < 3:
        return {"n": len(valid), "rho": np.nan, "p": np.nan}
    result = spearmanr(valid[x], valid[y])
    return {"n": len(valid), "rho": float(result.statistic), "p": float(result.pvalue)}


def loo_range(frame: pd.DataFrame, x: str, y: str) -> dict[str, float]:
    valid = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(valid) < 9:
        return {"rho_loo_min": np.nan, "rho_loo_max": np.nan}
    values = []
    for i in range(len(valid)):
        subset = valid.drop(valid.index[i])
        values.append(float(spearmanr(subset[x], subset[y]).statistic))
    return {"rho_loo_min": min(values), "rho_loo_max": max(values)}


def fdr(table: pd.DataFrame, source: str = "p", output: str = "q") -> pd.DataFrame:
    table[output] = np.nan
    mask = table[source].notna()
    if mask.any():
        table.loc[mask, output] = multipletests(table.loc[mask, source], method="fdr_bh")[1]
    return table


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fine-summary", type=Path,
                        default=project / "analysis/20261008_celltypes/population_subject_gene.json")
    parser.add_argument("--baseline-zip", type=Path, default=project / "export_sets.zip")
    parser.add_argument("--outdir", type=Path, default=project / "analysis/20261009_cell_states")
    args = parser.parse_args()
    for path in (args.fine_summary, args.baseline_zip):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.outdir.mkdir(parents=True, exist_ok=True)

    fine = pd.DataFrame(json.loads(args.fine_summary.read_text()))
    fine.subject_id = fine.subject_id.astype(str).str.strip()
    if fine.duplicated(["subject_id", "cell_type", "gene"]).any():
        raise ValueError("Fine atlas summary has duplicated donor-population-gene rows")
    if fine.groupby(["subject_id", "cell_type"]).n_nuclei.nunique().max() != 1:
        raise ValueError("Nucleus counts disagree between genes in one donor-population")
    fine["log2_cpm_plus1"] = np.log2(1 + fine.pseudobulk_cpm)
    with zipfile.ZipFile(args.baseline_zip) as archive:
        baseline = pd.read_csv(archive.open("df_baseline.csv"), dtype={"Unnamed: 0": str})
        metabolites = pd.read_csv(archive.open("df_metabolites_overlap.csv"), dtype={"Subject_ID": str})
    baseline = baseline.rename(columns={"Unnamed: 0": "subject_id"})
    baseline.subject_id = baseline.subject_id.str.strip()
    metabolites = metabolites.rename(columns={"Subject_ID": "subject_id"})
    metabolites.subject_id = metabolites.subject_id.str.strip()
    if baseline.subject_id.duplicated().any() or metabolites.subject_id.duplicated().any():
        raise ValueError("Duplicate participant ID in Bas metadata")
    metabolite_cols = {col.rstrip("*").strip().casefold(): col for col in metabolites.columns}
    focused = sorted({name for names in FOCUSED_METABOLITES.values() for name in names})
    met_cols = {}
    for name in focused:
        if name.casefold() not in metabolite_cols:
            raise ValueError(f"Metabolite column not found: {name}")
        met_cols[name] = metabolite_cols[name.casefold()]
    metabolites = metabolites[["subject_id", *met_cols.values()]].rename(columns={
        source: f"met__{name}" for name, source in met_cols.items()})
    joined = fine.merge(baseline, on="subject_id", how="left", validate="many_to_one")
    joined = joined.merge(metabolites, on="subject_id", how="left", validate="many_to_one")

    state_summary = []
    for gene in HSC_GENES:
        for population in (HSC_QUIESCENT, HSC_ACTIVATED, HSC_TRANSITIONAL):
            group = fine[fine.gene.eq(gene) & fine.cell_type.eq(population) & fine.n_nuclei.ge(10)]
            state_summary.append({
                "gene": gene, "population": population, "eligible_donors": group.subject_id.nunique(),
                "median_nuclei": float(group.n_nuclei.median()) if len(group) else np.nan,
                "median_cpm": float(group.pseudobulk_cpm.median()) if len(group) else np.nan,
                "detected_donors": int(group.n_detected.gt(0).sum()),
            })
    pd.DataFrame(state_summary).to_csv(args.outdir / "hsc_state_expression.tsv", sep="\t", index=False)

    hsc_contrast = []
    for gene in HSC_GENES:
        subset = fine[fine.gene.eq(gene) & fine.cell_type.isin([HSC_QUIESCENT, HSC_ACTIVATED])
                      & fine.n_nuclei.ge(10)]
        paired = subset.pivot(index="subject_id", columns="cell_type", values="log2_cpm_plus1").dropna()
        delta = paired[HSC_QUIESCENT] - paired[HSC_ACTIVATED]
        test = wilcoxon(delta) if delta.ne(0).any() else None
        hsc_contrast.append({
            "gene": gene, "n_paired": len(paired),
            "median_q_minus_a_log2_cpm": float(delta.median()),
            "q_higher_donors": int(delta.gt(0).sum()),
            "a_higher_donors": int(delta.lt(0).sum()),
            "p": float(test.pvalue) if test else 1.0,
        })
    hsc_contrast = fdr(pd.DataFrame(hsc_contrast))
    hsc_contrast.to_csv(args.outdir / "hsc_q_vs_a.tsv", sep="\t", index=False)

    states = fine[fine.gene.eq("VIPR1") & fine.cell_type.isin(
        [HSC_QUIESCENT, HSC_ACTIVATED, HSC_TRANSITIONAL])]
    counts = states.pivot(index="subject_id", columns="cell_type", values="n_nuclei").fillna(0)
    counts = counts.reindex(columns=[HSC_QUIESCENT, HSC_ACTIVATED, HSC_TRANSITIONAL], fill_value=0)
    if counts.index.nunique() != fine.subject_id.nunique():
        raise ValueError("At least one donor has no HSC-state count")
    fractions = counts.div(counts.sum(axis=1), axis=0)
    fractions = fractions.join(baseline.set_index("subject_id")[["twl"]], how="left")
    fraction_twl = []
    for population in [HSC_QUIESCENT, HSC_ACTIVATED, HSC_TRANSITIONAL]:
        fraction_twl.append({"population": population,
                             **spearman(fractions, population, "twl")})
    fraction_twl = fdr(pd.DataFrame(fraction_twl))
    fraction_twl.to_csv(args.outdir / "sampled_hsc_fraction_twl.tsv", sep="\t", index=False)

    gene_twl = []
    focused_metabolite = []
    for gene, populations in GENE_POPULATIONS.items():
        for population in populations:
            subset = joined[joined.gene.eq(gene) & joined.cell_type.eq(population)
                            & joined.n_nuclei.ge(10)]
            gene_twl.append({"gene": gene, "population": population,
                             **spearman(subset, "log2_cpm_plus1", "twl")})
            for metabolite in FOCUSED_METABOLITES.get(gene, []):
                x, y = "log2_cpm_plus1", f"met__{metabolite}"
                focused_metabolite.append({"gene": gene, "population": population,
                                           "metabolite": metabolite,
                                           **spearman(subset, x, y),
                                           **loo_range(subset, x, y)})
    gene_twl = fdr(pd.DataFrame(gene_twl))
    gene_twl.to_csv(args.outdir / "fine_gene_twl.tsv", sep="\t", index=False)
    focused_metabolite = fdr(pd.DataFrame(focused_metabolite))
    focused_metabolite.to_csv(args.outdir / "fine_gene_metabolite.tsv", sep="\t", index=False)

    audit = {
        "inputs": {
            "fine_donor_summary": {"filename": args.fine_summary.name, "sha256": sha256(args.fine_summary)},
            "bas_metadata": {"filename": args.baseline_zip.name, "sha256": sha256(args.baseline_zip)},
        },
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "statsmodels": statsmodels.__version__},
        "atlas_donors": int(fine.subject_id.nunique()),
        "atlas_donors_with_twl": int(joined.loc[joined.twl.notna(), "subject_id"].nunique()),
        "atlas_donors_with_metabolites": int(joined.loc[
            joined[f"met__{focused[0]}"].notna(), "subject_id"].nunique()),
        "minimum_nuclei_per_donor_population": 10,
        "focused_metabolite_columns": met_cols,
        "limitations": [
            "Atlas cell-state counts are recovered nuclei, not histological abundances.",
            "The HSC state comparison is within donors but uses nuclei-derived annotations.",
            "The TWL and metabolite links have only 18-20 eligible participants.",
        ],
    }
    (args.outdir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"atlas_donors": audit["atlas_donors"],
                      "with_twl": audit["atlas_donors_with_twl"],
                      "with_metabolites": audit["atlas_donors_with_metabolites"]}, indent=2))


if __name__ == "__main__":
    main()
