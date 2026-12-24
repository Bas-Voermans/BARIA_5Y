"""Link five-year weight loss, liver RNA, inferred cell fractions and metabolites.

The script uses only participant-level summaries. It does not load an AnnData
archive or treat nuclei as independent observations. All output tables contain
aggregate statistics, not individual-level measurements.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import zipfile
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, rankdata, spearmanr, t as t_dist
import statsmodels
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


GENES = [
    "SMIM30", "KRR1", "CLIC4", "RAB2A", "VIPR1", "GNB1L", "CRNKL1",
    "SPATA5L1", "UPRT", "RNF219", "LYRM7", "RAB21", "SUB1", "TBXA2R",
    "PTGIR", "P3H3", "DCAF10", "SRSF1", "SMAD6", "MTCL1",
]

METABOLITES = [
    "erythronate", "glycochenodeoxycholate glucuronide (1)",
    "phenyllactate (PLA)", "dimethylarginine (SDMA + ADMA)",
    "1-palmitoyl-2-oleoyl-GPE (16:0/18:1)", "erythritol",
    "alpha-ketoglutaramate", "prolylglycine", "creatinine",
    "1-palmitoyl-2-docosahexaenoyl-GPE (16:0/22:6)",
    "deoxycholic acid glucuronide", "1-stearoyl-2-oleoyl-GPE (18:0/18:1)",
    "linoleoyl-linoleoyl-glycerol (18:2/18:2) [1]", "glucuronate",
    "1-stearoyl-2-docosahexaenoyl-GPE (18:0/22:6)", "7-methylguanine",
    "N-acetyltryptophan", "1-palmitoyl-2-arachidonoyl-GPE (16:0/20:4)",
    "N-acetylcarnosine", "gamma-glutamylleucine", "glutamine_degradant",
    "arabitol/xylitol", "3-(4-hydroxyphenyl)lactate",
]

# Nominated from the previous population-normalized atlas expression analysis.
CANDIDATE_POPULATIONS = {
    "VIPR1": "C02: Hepatic stellate cells",
    "PTGIR": "C02: Hepatic stellate cells",
    "TBXA2R": "C02: Hepatic stellate cells",
    "SMAD6": "C01: LSECs",
    "MTCL1": "C03: Cholangiocytes",
}

COVARIATES = ["sex", "Age", "bmi", "dm"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_bas_data(archive: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    with zipfile.ZipFile(archive) as zf:
        baseline = pd.read_csv(zf.open("df_baseline.csv"), dtype={"Unnamed: 0": str})
        metabolites = pd.read_csv(zf.open("df_metabolites_overlap.csv"), dtype={"Subject_ID": str})
    baseline = baseline.rename(columns={"Unnamed: 0": "subject_id"})
    baseline["subject_id"] = baseline["subject_id"].str.strip()
    metabolites["Subject_ID"] = metabolites["Subject_ID"].str.strip()
    if baseline.subject_id.duplicated().any() or metabolites.Subject_ID.duplicated().any():
        raise ValueError("Bas tables have duplicate participant identifiers")
    if not set(metabolites.Subject_ID).issubset(set(baseline.subject_id)):
        raise ValueError("Metabolite participants are not all in the baseline table")

    normalized = {column.rstrip("*").strip().casefold(): column for column in metabolites.columns}
    mapping = {}
    for name in METABOLITES:
        if name.casefold() not in normalized:
            raise ValueError(f"Metabolite column not found: {name}")
        mapping[name] = normalized[name.casefold()]
    selected = metabolites[["Subject_ID", *mapping.values()]].copy()
    selected = selected.rename(columns={"Subject_ID": "subject_id", **{
        original: f"met__{name}" for name, original in mapping.items()
    }})
    return baseline, selected, mapping


def read_target_bulk_counts(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if header[0] != "gene_symbol":
            raise ValueError("Bulk matrix first column is not gene_symbol")
        sample_ids = header[1:]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Duplicate bulk sample identifiers")
        library_sizes = np.zeros(len(sample_ids), dtype=np.float64)
        target_counts = {}
        genes_seen = 0
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Bulk row has {len(row)} columns; expected {len(header)}")
            values = np.asarray(row[1:], dtype=np.float64)
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f"Invalid counts in bulk gene {row[0]}")
            library_sizes += values
            genes_seen += 1
            if row[0] in GENES:
                if row[0] in target_counts:
                    raise ValueError(f"Duplicate target gene: {row[0]}")
                target_counts[row[0]] = values
    if np.any(library_sizes <= 0):
        raise ValueError("At least one bulk sample has zero library size")
    expression = pd.DataFrame({"sample_id": sample_ids})
    for gene, counts in target_counts.items():
        expression[f"gene__{gene}"] = np.log2(1 + counts * 1e6 / library_sizes)
    return expression, {
        "bulk_samples": len(sample_ids), "bulk_gene_rows": genes_seen,
        "genes_present": sorted(target_counts),
        "genes_absent": sorted(set(GENES) - set(target_counts)),
        "library_size_min": float(library_sizes.min()),
        "library_size_max": float(library_sizes.max()),
    }


def checked_merge(left: pd.DataFrame, right: pd.DataFrame, on: str, how: str,
                  validate: str = "one_to_one") -> pd.DataFrame:
    if right[on].duplicated().any():
        raise ValueError(f"Duplicate right-side join key: {on}")
    return left.merge(right, on=on, how=how, validate=validate)


def pairwise_spearman(frame: pd.DataFrame, x: str, y: str) -> dict[str, float]:
    valid = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(valid)
    if n < 6 or valid[x].nunique() < 3 or valid[y].nunique() < 3:
        return {"n": n, "rho": np.nan, "p": np.nan}
    result = spearmanr(valid[x], valid[y])
    return {"n": n, "rho": float(result.statistic), "p": float(result.pvalue)}


def leave_one_out_range(frame: pd.DataFrame, x: str, y: str) -> dict[str, float]:
    valid = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(valid) < 8:
        return {"rho_loo_min": np.nan, "rho_loo_max": np.nan}
    coefficients = []
    for position in range(len(valid)):
        subset = valid.drop(valid.index[position])
        coefficients.append(float(spearmanr(subset[x], subset[y]).statistic))
    return {"rho_loo_min": float(min(coefficients)),
            "rho_loo_max": float(max(coefficients))}


def partial_rank_correlation(frame: pd.DataFrame, x: str, y: str,
                             covariates: list[str] | None = None) -> dict[str, float]:
    covariates = COVARIATES if covariates is None else covariates
    columns = [x, y, *covariates]
    valid = frame[columns].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(valid)
    if n < 12 or valid[x].nunique() < 3 or valid[y].nunique() < 3:
        return {"partial_n": n, "partial_rho": np.nan, "partial_p": np.nan}
    design = sm.add_constant(valid[covariates].to_numpy(dtype=float), has_constant="add")
    design_rank = np.linalg.matrix_rank(design)
    rx = rankdata(valid[x].to_numpy(dtype=float))
    ry = rankdata(valid[y].to_numpy(dtype=float))
    residual_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    residual_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.std(residual_x) == 0 or np.std(residual_y) == 0:
        return {"partial_n": n, "partial_rho": np.nan, "partial_p": np.nan}
    rho = float(pearsonr(residual_x, residual_y).statistic)
    df = n - design_rank - 1
    t_stat = rho * np.sqrt(df / max(1e-15, 1 - rho * rho))
    return {"partial_n": n, "partial_rho": rho,
            "partial_p": float(2 * t_dist.sf(abs(t_stat), df))}


def twl_ols(frame: pd.DataFrame, x: str, extra: str | None = None,
            covariates: list[str] | None = None) -> dict[str, float]:
    covariates = COVARIATES if covariates is None else covariates
    columns = ["twl", x, *covariates] + ([extra] if extra else [])
    valid = frame[columns].apply(pd.to_numeric, errors="coerce").dropna()
    result = {"model_n": len(valid), "beta_twl_pp_per_sd": np.nan,
              "ci_low": np.nan, "ci_high": np.nan, "model_p": np.nan}
    if len(valid) < 15 or valid[x].std() == 0:
        return result
    design = valid[covariates].copy()
    design[x] = (valid[x] - valid[x].mean()) / valid[x].std(ddof=0)
    if extra:
        if valid[extra].std() == 0:
            return result
        design[extra] = (valid[extra] - valid[extra].mean()) / valid[extra].std(ddof=0)
    design = sm.add_constant(design, has_constant="add")
    fit = sm.OLS(valid["twl"], design).fit(cov_type="HC3")
    ci = fit.conf_int().loc[x]
    result.update({"beta_twl_pp_per_sd": float(fit.params[x]),
                   "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
                   "model_p": float(fit.pvalues[x])})
    return result


def add_fdr(table: pd.DataFrame, p_column: str, q_column: str) -> pd.DataFrame:
    if table.empty:
        table[q_column] = pd.Series(dtype=float)
        return table
    table[q_column] = np.nan
    mask = table[p_column].notna()
    if mask.any():
        table.loc[mask, q_column] = multipletests(table.loc[mask, p_column], method="fdr_bh")[1]
    return table


def main() -> None:
    project = Path(__file__).resolve().parent
    root = project.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-zip", type=Path, default=project / "export_sets.zip")
    parser.add_argument("--counts", type=Path, default=root / "deconvolution iman/data/bulk_module_inputs/liver_counts_music_setC_samples.tsv.gz")
    parser.add_argument("--bulk-map", type=Path, default=root / "ethanol-metabolites/handoff/inputs/bulk_sample_metadata.tsv")
    parser.add_argument("--deconv", type=Path, default=root / "deconvolution iman/data/deconv_koen/liver/cell_proportions/proportions_music_setC.tsv")
    parser.add_argument("--atlas-summary", type=Path, default=project / "analysis/20261008_celltypes/archetype_subject_gene.json")
    parser.add_argument("--outdir", type=Path, default=project / "analysis/20261009_twl_links")
    args = parser.parse_args()
    for path in (args.baseline_zip, args.counts, args.bulk_map, args.deconv, args.atlas_summary):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.outdir.mkdir(parents=True, exist_ok=True)

    baseline, metabolites, metabolite_columns = load_bas_data(args.baseline_zip)
    expression, counts_qc = read_target_bulk_counts(args.counts)
    present_genes = [gene for gene in GENES if gene in counts_qc["genes_present"]]
    bulk_map = pd.read_csv(args.bulk_map, sep="\t", dtype={"canonical_subject_id": str})
    bulk_map = bulk_map.loc[bulk_map.tissue.eq("liver"),
                            ["sample_id", "canonical_subject_id", "sex"]].copy()
    bulk_map = bulk_map.rename(columns={"canonical_subject_id": "subject_id", "sex": "map_sex"})
    if bulk_map.sample_id.duplicated().any() or bulk_map.subject_id.duplicated().any():
        raise ValueError("Liver bulk map is not one-to-one")
    deconv = pd.read_csv(args.deconv, sep="\t")
    proportions = list(deconv.columns.drop("sample_id"))
    if deconv.sample_id.duplicated().any():
        raise ValueError("Duplicate deconvolution sample identifiers")
    if set(expression.sample_id) != set(bulk_map.sample_id) or set(expression.sample_id) != set(deconv.sample_id):
        raise ValueError("Bulk counts, canonical map and deconvolution samples differ")
    if not np.allclose(deconv[proportions].sum(axis=1), 1, atol=1e-6):
        raise ValueError("MuSiC proportions do not sum to one")
    bulk = checked_merge(expression, bulk_map, "sample_id", "inner")
    bulk = checked_merge(bulk, deconv, "sample_id", "inner")
    bulk = checked_merge(bulk, baseline, "subject_id", "left")
    bulk = checked_merge(bulk, metabolites, "subject_id", "left")
    sex_check = bulk.loc[bulk.sex.notna(), ["sex", "map_sex"]]
    if not ((sex_check.sex.eq(1) & sex_check.map_sex.eq("female")) |
            (sex_check.sex.eq(0) & sex_check.map_sex.eq("male"))).all():
        raise ValueError("Bas sex codes do not match canonical bulk sex")

    outcome = bulk[bulk.twl.notna()].copy()
    with_metabolites = bulk[bulk[f"met__{METABOLITES[0]}"].notna()].copy()
    gene_twl = []
    for gene in present_genes:
        x = f"gene__{gene}"
        steat_model = twl_ols(outcome, x, covariates=[*COVARIATES, "steatosis_grade"])
        row = {"gene": gene, **pairwise_spearman(outcome, x, "twl"), **twl_ols(outcome, x),
               **{f"steat_{key}": value for key, value in steat_model.items()}}
        gene_twl.append(row)
    gene_twl = add_fdr(pd.DataFrame(gene_twl), "p", "q_19_genes")
    gene_twl.to_csv(args.outdir / "bulk_gene_twl.tsv", sep="\t", index=False)

    proportion_twl = []
    for population in proportions:
        proportion_twl.append({"population": population,
                               **pairwise_spearman(outcome, population, "twl"),
                               **twl_ols(outcome, population)})
    proportion_twl = add_fdr(pd.DataFrame(proportion_twl), "p", "q_8_populations")
    proportion_twl.to_csv(args.outdir / "deconv_twl.tsv", sep="\t", index=False)

    metabolite_twl = []
    for metabolite in METABOLITES:
        x = f"met__{metabolite}"
        metabolite_twl.append({"metabolite": metabolite,
                               **pairwise_spearman(with_metabolites, x, "twl"),
                               **twl_ols(with_metabolites, x)})
    metabolite_twl = add_fdr(pd.DataFrame(metabolite_twl), "p", "q_23_metabolites")
    metabolite_twl.to_csv(args.outdir / "metabolite_twl.tsv", sep="\t", index=False)

    gene_proportion = []
    for cohort_name, cohort in (("all296", bulk), ("outcome160", outcome)):
        for gene in present_genes:
            for population in proportions:
                gene_proportion.append({"cohort": cohort_name, "gene": gene,
                                        "population": population,
                                        **pairwise_spearman(cohort, f"gene__{gene}", population)})
    gene_proportion = pd.DataFrame(gene_proportion)
    for cohort_name in gene_proportion.cohort.unique():
        mask = gene_proportion.cohort.eq(cohort_name) & gene_proportion.p.notna()
        gene_proportion.loc[mask, "q_within_cohort"] = multipletests(
            gene_proportion.loc[mask, "p"], method="fdr_bh")[1]
    gene_proportion.to_csv(args.outdir / "bulk_gene_deconv.tsv", sep="\t", index=False)

    gene_metabolite = []
    for gene in present_genes:
        for metabolite in METABOLITES:
            x, y = f"gene__{gene}", f"met__{metabolite}"
            steat_partial = partial_rank_correlation(
                with_metabolites, x, y, [*COVARIATES, "steatosis_grade"])
            gene_metabolite.append({"gene": gene, "metabolite": metabolite,
                                    **pairwise_spearman(with_metabolites, x, y),
                                    **partial_rank_correlation(with_metabolites, x, y),
                                    **{f"steat_{key}": value for key, value in steat_partial.items()}})
    gene_metabolite = add_fdr(pd.DataFrame(gene_metabolite), "p", "q_all_pairs")
    gene_metabolite = add_fdr(gene_metabolite, "partial_p", "partial_q_all_pairs")
    gene_metabolite = add_fdr(gene_metabolite, "steat_partial_p", "steat_partial_q_all_pairs")
    gene_metabolite.to_csv(args.outdir / "bulk_gene_metabolite.tsv", sep="\t", index=False)

    matched_axes = []
    for gene, population in CANDIDATE_POPULATIONS.items():
        if gene not in present_genes:
            continue
        x = f"gene__{gene}"
        matched_axes.append({
            "gene": gene, "population": population,
            "gene_twl_rho": pairwise_spearman(outcome, x, "twl")["rho"],
            "population_twl_rho": pairwise_spearman(outcome, population, "twl")["rho"],
            "gene_population_rho": pairwise_spearman(outcome, x, population)["rho"],
            "beta_gene_basic": twl_ols(outcome, x)["beta_twl_pp_per_sd"],
            "beta_gene_plus_population": twl_ols(outcome, x, population)["beta_twl_pp_per_sd"],
            "n": len(outcome[[x, population, "twl", *COVARIATES]].dropna()),
        })
    pd.DataFrame(matched_axes).to_csv(args.outdir / "matched_axes.tsv", sep="\t", index=False)

    atlas = pd.DataFrame(json.loads(args.atlas_summary.read_text()))
    atlas.subject_id = atlas.subject_id.astype(str).str.strip()
    atlas_candidates = atlas[
        atlas.apply(lambda r: CANDIDATE_POPULATIONS.get(r.gene) == r.cell_type, axis=1)
        & atlas.n_nuclei.ge(10)
    ].copy()
    if atlas_candidates.duplicated(["subject_id", "gene"]).any():
        raise ValueError("Duplicate atlas candidate donor-gene summaries")
    atlas_candidates = checked_merge(atlas_candidates, baseline, "subject_id", "left", "many_to_one")
    atlas_candidates = checked_merge(atlas_candidates, metabolites, "subject_id", "left", "many_to_one")
    atlas_candidates["log2_cpm_plus1"] = np.log2(1 + atlas_candidates.pseudobulk_cpm)
    atlas_twl = []
    atlas_metabolite = []
    for gene, population in CANDIDATE_POPULATIONS.items():
        subset = atlas_candidates[atlas_candidates.gene.eq(gene)]
        atlas_twl.append({"gene": gene, "population": population,
                          **pairwise_spearman(subset, "log2_cpm_plus1", "twl"),
                          **partial_rank_correlation(subset, "log2_cpm_plus1", "twl"),
                          **leave_one_out_range(subset, "log2_cpm_plus1", "twl")})
        for metabolite in METABOLITES:
            atlas_metabolite.append({"gene": gene, "population": population,
                                     "metabolite": metabolite,
                                     **pairwise_spearman(subset, "log2_cpm_plus1", f"met__{metabolite}"),
                                     **partial_rank_correlation(subset, "log2_cpm_plus1", f"met__{metabolite}"),
                                     **leave_one_out_range(subset, "log2_cpm_plus1", f"met__{metabolite}")})
    atlas_twl = add_fdr(pd.DataFrame(atlas_twl), "p", "q_5_candidates")
    atlas_twl.to_csv(args.outdir / "atlas_candidate_twl.tsv", sep="\t", index=False)
    atlas_metabolite = add_fdr(pd.DataFrame(atlas_metabolite), "p", "q_all_pairs")
    atlas_metabolite = add_fdr(atlas_metabolite, "partial_p", "partial_q_all_pairs")
    atlas_metabolite.to_csv(args.outdir / "atlas_candidate_metabolite.tsv", sep="\t", index=False)

    hsc_genes = ["VIPR1", "PTGIR", "TBXA2R"]
    hsc = atlas_candidates[atlas_candidates.cell_type.eq("C02: Hepatic stellate cells")]
    hsc_wide = hsc.pivot(index="subject_id", columns="gene", values="log2_cpm_plus1")
    coexpression = []
    for gene_a, gene_b in combinations(hsc_genes, 2):
        coexpression.append({"unit": "atlas_HSC_donor", "gene_a": gene_a,
                             "gene_b": gene_b,
                             **pairwise_spearman(hsc_wide, gene_a, gene_b)})
        coexpression.append({"unit": "bulk_outcome_donor", "gene_a": gene_a,
                             "gene_b": gene_b,
                             **pairwise_spearman(outcome, f"gene__{gene_a}", f"gene__{gene_b}")})
    pd.DataFrame(coexpression).to_csv(args.outdir / "hsc_gene_coexpression.tsv", sep="\t", index=False)

    input_paths = {
        "bas_metadata": args.baseline_zip,
        "bulk_counts": args.counts,
        "canonical_bulk_map": args.bulk_map,
        "music_proportions": args.deconv,
        "atlas_donor_summary": args.atlas_summary,
    }
    audit = {
        "inputs": {label: {"filename": path.name, "sha256": sha256(path)}
                   for label, path in input_paths.items()},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "statsmodels": statsmodels.__version__},
        "counts": {**counts_qc, "baseline_participants": len(baseline),
                   "metabolite_participants": len(metabolites),
                   "bulk_with_twl": len(outcome), "bulk_with_metabolites": len(with_metabolites),
                   "atlas_participants": int(atlas.subject_id.nunique()),
                   "atlas_with_twl": int(atlas_candidates.loc[atlas_candidates.twl.notna(), "subject_id"].nunique()),
                   "atlas_with_metabolites": int(atlas_candidates.loc[atlas_candidates[f"met__{METABOLITES[0]}"].notna(), "subject_id"].nunique())},
        "metabolite_columns": metabolite_columns,
        "bulk_expression": "log2(1 + counts per million) from all 19,396 protein-coding count rows",
        "atlas_expression": "log2(1 + donor-population pseudobulk CPM), counts_cb source",
        "model_covariates": COVARIATES,
        "steatosis_sensitivity_covariates": [*COVARIATES, "steatosis_grade"],
        "notes": [
            "Draft TWL-selected genes and TWL-associated metabolites are not independent validation features.",
            "MuSiC proportions and bulk gene expression come from the same count matrix.",
            "Matched atlas analyses are exploratory given 19-20 donors.",
            "Metabolite units, transformation, measurement timing and TWL effect directions were not supplied in the CSVs.",
        ],
    }
    (args.outdir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit["counts"], indent=2))


if __name__ == "__main__":
    main()
