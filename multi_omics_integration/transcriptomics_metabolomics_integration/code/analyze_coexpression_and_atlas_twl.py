"""Analyze 19 liver genes' bulk co-expression and donor-level atlas links to %TWL.

All analyses use samples or donors as independent units. Bulk counts are
streamed one gene row at a time; the atlas is read from an existing donor-level
counts_cb summary. No participant-level expression or clinical data are exported.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import zipfile
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


GENES = [
    "SMIM30", "KRR1", "CLIC4", "RAB2A", "VIPR1", "GNB1L", "CRNKL1",
    "SPATA5L1", "UPRT", "LYRM7", "RAB21", "SUB1", "TBXA2R",
    "PTGIR", "P3H3", "DCAF10", "SRSF1", "SMAD6", "MTCL1",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_bulk_counts(path: Path) -> tuple[pd.DataFrame, dict]:
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if header[0] != "gene_symbol" or len(header[1:]) != len(set(header[1:])):
            raise ValueError("Unexpected bulk header or duplicate sample IDs")
        sample_ids = header[1:]
        library_sizes = np.zeros(len(sample_ids), dtype=float)
        targets = {}
        n_rows = 0
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Malformed bulk row {n_rows + 1}")
            values = np.asarray(row[1:], dtype=float)
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid counts in {row[0]}")
            library_sizes += values
            n_rows += 1
            if row[0] in GENES:
                if row[0] in targets:
                    raise ValueError(f"Duplicate gene symbol {row[0]}")
                targets[row[0]] = values
    if set(targets) != set(GENES) or (library_sizes <= 0).any():
        raise ValueError(f"Missing targets: {sorted(set(GENES) - set(targets))}")
    bulk = pd.DataFrame({"sample_id": sample_ids})
    for gene in GENES:
        bulk[gene] = np.log2(1 + targets[gene] * 1e6 / library_sizes)
    return bulk, {"bulk_rows": n_rows, "bulk_samples": len(sample_ids),
                  "target_genes": len(targets)}


def load_bas_baseline(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        baseline = pd.read_csv(archive.open("df_baseline.csv"),
                               dtype={"Unnamed: 0": str})
    baseline = baseline.rename(columns={"Unnamed: 0": "subject_id"})
    baseline.subject_id = baseline.subject_id.str.strip()
    if baseline.subject_id.duplicated().any():
        raise ValueError("Duplicate Bas participant IDs")
    return baseline


def fdr_by_family(table: pd.DataFrame, family: str, p: str = "p") -> pd.DataFrame:
    table = table.copy()
    table["q_bh"] = np.nan
    for _, group in table.groupby(family, sort=False):
        valid = group[p].notna()
        if valid.any():
            table.loc[group.index[valid], "q_bh"] = multipletests(
                group.loc[valid, p], method="fdr_bh")[1]
    return table


def correlation(x: pd.Series, y: pd.Series) -> dict:
    paired = pd.concat([pd.to_numeric(x, errors="coerce"),
                        pd.to_numeric(y, errors="coerce")], axis=1).dropna()
    n = len(paired)
    if n < 8 or paired.iloc[:, 0].nunique() < 3 or paired.iloc[:, 1].nunique() < 3:
        return {"n": n, "rho": np.nan, "p": np.nan}
    fit = spearmanr(paired.iloc[:, 0], paired.iloc[:, 1])
    return {"n": n, "rho": float(fit.statistic), "p": float(fit.pvalue)}


def bulk_coexpression(bulk: pd.DataFrame, outcome: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort_name, cohort in (("all296", bulk), ("outcome160", outcome)):
        for gene_a, gene_b in combinations(GENES, 2):
            rows.append({"cohort": cohort_name, "gene_a": gene_a, "gene_b": gene_b,
                         **correlation(cohort[gene_a], cohort[gene_b])})
    return fdr_by_family(pd.DataFrame(rows), "cohort")


def atlas_tables(summary_path: Path, peak_path: Path, baseline: pd.DataFrame
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    atlas = pd.DataFrame(json.loads(summary_path.read_text()))
    atlas.subject_id = atlas.subject_id.astype(str).str.strip()
    if atlas.duplicated(["subject_id", "cell_type", "gene"]).any():
        raise ValueError("Duplicate atlas donor-population-gene rows")
    if set(atlas.gene) != set(GENES):
        raise ValueError("Atlas gene symbols do not match bulk targets")
    donor_pop = atlas.groupby(["subject_id", "cell_type"], sort=False)
    if (donor_pop.gene.nunique() != len(GENES)).any():
        raise ValueError("Missing gene rows in atlas donor-population summaries")
    for column in ("sum_library_counts", "n_nuclei"):
        if (donor_pop[column].nunique() != 1).any():
            raise ValueError(f"Inconsistent {column} across genes")
    whole = atlas.groupby(["subject_id", "gene"], as_index=False).agg(
        sum_gene_counts=("sum_gene_counts", "sum"),
        sum_library_counts=("sum_library_counts", "sum"),
        n_nuclei=("n_nuclei", "sum"))
    whole["log2_cpm_plus1"] = np.log2(
        1 + whole.sum_gene_counts * 1e6 / whole.sum_library_counts)
    whole = whole.merge(baseline[["subject_id", "twl"]], on="subject_id",
                        how="left", validate="many_to_one")

    peaks = pd.DataFrame(json.loads(peak_path.read_text()))
    peaks = peaks.loc[peaks.n_donors.ge(20)].copy()
    if set(peaks.gene) != set(GENES):
        raise ValueError("No robust atlas population for at least one gene")
    selected = (peaks.sort_values(["gene", "median_cpm", "cell_type"],
                                  ascending=[True, False, True])
                .drop_duplicates("gene", keep="first"))
    selected = selected[["gene", "cell_type", "n_donors", "n_positive_donors",
                         "median_cpm"]]
    selected = selected.rename(columns={"cell_type": "selected_population",
                                        "n_donors": "atlas_donors_in_population",
                                        "n_positive_donors": "positive_donors",
                                        "median_cpm": "population_median_cpm"})
    top = atlas.merge(selected[["gene", "selected_population"]], on="gene",
                      how="inner", validate="many_to_one")
    top = top.loc[top.cell_type.eq(top.selected_population) & top.n_nuclei.ge(10)].copy()
    top["log2_cpm_plus1"] = np.log2(1 + top.pseudobulk_cpm)
    top = top.merge(baseline[["subject_id", "twl"]], on="subject_id",
                    how="left", validate="many_to_one")
    if top.duplicated(["subject_id", "gene"]).any():
        raise ValueError("Duplicate selected population donor-gene rows")
    audit = {"atlas_donors": int(atlas.subject_id.nunique()),
             "atlas_donor_population_rows": int(len(atlas) / len(GENES)),
             "atlas_donors_with_twl": int(whole.loc[whole.twl.notna(), "subject_id"].nunique()),
             "population_selection": "highest median donor pseudobulk CPM among archetypes with >=20 eligible donors; selected without TWL"}
    return whole, top, selected, audit


def atlas_twl(whole: pd.DataFrame, top: pd.DataFrame,
              selected: pd.DataFrame) -> pd.DataFrame:
    population = selected.set_index("gene").selected_population.to_dict()
    rows = []
    for layer, frame in (("whole_liver", whole), ("highest_expression_population", top)):
        for gene in GENES:
            subset = frame.loc[frame.gene.eq(gene)]
            rows.append({"layer": layer, "gene": gene,
                         "population": "all archetypes" if layer == "whole_liver" else population[gene],
                         "donors_with_population": int(subset.subject_id.nunique()),
                         **correlation(subset.log2_cpm_plus1, subset.twl)})
    return fdr_by_family(pd.DataFrame(rows), "layer")


def coexpression_group_summary(coexpr: pd.DataFrame,
                               outcome: pd.DataFrame) -> pd.DataFrame:
    gene_twl = pd.DataFrame([
        {"gene": gene, **correlation(outcome[gene], outcome.twl)} for gene in GENES
    ])
    gene_twl["q_bh"] = multipletests(gene_twl.p, method="fdr_bh")[1]
    groups = {row.gene: ("positive_TWL" if row.rho > 0 else "negative_TWL")
              if row.q_bh < 0.05 else "not_selected_by_FDR"
              for row in gene_twl.itertuples()}
    table = coexpr.copy()
    table["group_a"] = table.gene_a.map(groups)
    table["group_b"] = table.gene_b.map(groups)
    table["pair_group"] = [
        a if a == b else "cross_TWL_groups"
        if "not_selected_by_FDR" not in (a, b) else "includes_unassociated_gene"
        for a, b in zip(table.group_a, table.group_b)
    ]
    return table.groupby(["cohort", "pair_group"], as_index=False).agg(
        n_pairs=("rho", "size"), median_rho=("rho", "median"),
        q25_rho=("rho", lambda s: s.quantile(.25)),
        q75_rho=("rho", lambda s: s.quantile(.75)),
        n_bh_below_005=("q_bh", lambda s: int((s < .05).sum())))


def plot_heatmaps(table: pd.DataFrame, output: Path) -> None:
    matrices = {}
    for cohort in ("all296", "outcome160"):
        matrix = pd.DataFrame(np.eye(len(GENES)), index=GENES, columns=GENES)
        subset = table.loc[table.cohort.eq(cohort)]
        for row in subset.itertuples():
            matrix.loc[row.gene_a, row.gene_b] = row.rho
            matrix.loc[row.gene_b, row.gene_a] = row.rho
        matrices[cohort] = matrix
    all_matrix = matrices["all296"]
    distances = np.clip(1 - all_matrix.to_numpy(), 0, None)
    order = leaves_list(linkage(squareform(distances), method="average"))
    labels = [GENES[i] for i in order]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), constrained_layout=True)
    for ax, (cohort, title) in zip(axes, (("all296", "All liver bulk (n=296)"),
                                           ("outcome160", "With 5-year %TWL (n=160)"))):
        image = ax.imshow(matrices[cohort].loc[labels, labels], vmin=-1, vmax=1,
                          cmap="RdBu_r", interpolation="nearest")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=axes, shrink=0.72, label="Spearman rho")
    fig.suptitle("Co-expression among 19 draft liver genes", fontsize=13)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main() -> None:
    project = Path(__file__).resolve().parent
    root = project.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-zip", type=Path, default=project / "export_sets.zip")
    parser.add_argument("--counts", type=Path, default=root / "deconvolution iman/data/bulk_module_inputs/liver_counts_music_setC_samples.tsv.gz")
    parser.add_argument("--bulk-map", type=Path, default=root / "ethanol-metabolites/handoff/inputs/bulk_sample_metadata.tsv")
    parser.add_argument("--atlas-summary", type=Path, default=project / "analysis/20261008_celltypes/archetype_subject_gene.json")
    parser.add_argument("--atlas-peaks", type=Path, default=project / "analysis/20261008_celltypes/normalized_expr_20donors/archetype_normalized_expression.json")
    parser.add_argument("--outdir", type=Path, default=project / "analysis/20261009_coexpr_twl")
    args = parser.parse_args()
    inputs = {"bas_baseline": args.baseline_zip, "bulk_counts": args.counts,
              "canonical_bulk_map": args.bulk_map, "atlas_donor_summary": args.atlas_summary,
              "atlas_population_expression": args.atlas_peaks}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    baseline = load_bas_baseline(args.baseline_zip)
    bulk, bulk_qc = read_bulk_counts(args.counts)
    mapping = pd.read_csv(args.bulk_map, sep="\t", dtype={"canonical_subject_id": str})
    mapping = (mapping.loc[mapping.tissue.eq("liver"),
                           ["sample_id", "canonical_subject_id"]]
               .rename(columns={"canonical_subject_id": "subject_id"}))
    if mapping.sample_id.duplicated().any() or mapping.subject_id.duplicated().any():
        raise ValueError("Canonical liver map is not one-to-one")
    if set(mapping.sample_id) != set(bulk.sample_id):
        raise ValueError("Bulk matrix and canonical map differ")
    bulk = bulk.merge(mapping, on="sample_id", validate="one_to_one")
    bulk = bulk.merge(baseline[["subject_id", "twl"]], on="subject_id",
                      how="left", validate="one_to_one")
    outcome = bulk.loc[bulk.twl.notna()].copy()
    if len(bulk) != 296 or len(outcome) != 160:
        raise ValueError("Unexpected bulk cohort size; review linkage before analysis")
    coexpr = bulk_coexpression(bulk, outcome)
    group_summary = coexpression_group_summary(coexpr, outcome)
    whole, top, selected, atlas_qc = atlas_tables(
        args.atlas_summary, args.atlas_peaks, baseline)
    sn_twl = atlas_twl(whole, top, selected)
    args.outdir.mkdir(parents=True, exist_ok=True)
    coexpr.to_csv(args.outdir / "bulk_coexpression.tsv", sep="\t", index=False)
    group_summary.to_csv(args.outdir / "bulk_coexpression_groups.tsv", sep="\t", index=False)
    sn_twl.to_csv(args.outdir / "atlas_gene_twl.tsv", sep="\t", index=False)
    selected.to_csv(args.outdir / "atlas_population_selection.tsv", sep="\t", index=False)
    plot_heatmaps(coexpr, args.outdir / "bulk_coexpression_heatmap.png")
    audit = {
        "inputs": {name: {"filename": path.name, "sha256": sha256(path)}
                   for name, path in inputs.items()},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "counts": {**bulk_qc, "bulk_with_twl": len(outcome), **atlas_qc},
        "expression": "bulk log2(1 + CPM) from full 19,396-row count matrix; atlas donor whole-liver and population log2(1 + counts_cb pseudobulk CPM)",
        "testing": "Spearman correlation; Benjamini-Hochberg separately over 171 bulk pairs per cohort and 19 atlas gene tests per layer",
        "notes": ["The genes were nominated from a draft TWL-associated feature plot; this cohort is not an independent TWL validation.",
                  "The highest-expression population is a relative expression maximum, not proof of cell-type specificity or cellular origin.",
                  "Small snRNA/TWL overlap limits power; no nuclei are treated as independent participants."],
    }
    (args.outdir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit["counts"], indent=2))


if __name__ == "__main__":
    main()
