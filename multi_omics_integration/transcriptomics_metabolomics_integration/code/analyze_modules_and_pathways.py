"""Follow up the 19 liver genes with bulk, cell-type and pathway modules.

Units are participants, never nuclei. The bulk gene partition is learned in
all 296 bulk samples without using outcome data. The cell-type partitions are
learned from the 34-donor atlas pseudobulk table. Pathway scores are reused
from the pre-existing broad-program analysis. No individual-level data leave
the source files; outputs contain aggregate statistics and module definitions.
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, rankdata, spearmanr, t as t_dist
from statsmodels.stats.multitest import multipletests


GENES = [
    "SMIM30", "KRR1", "CLIC4", "RAB2A", "VIPR1", "GNB1L", "CRNKL1",
    "SPATA5L1", "UPRT", "LYRM7", "RAB21", "SUB1", "TBXA2R", "PTGIR",
    "P3H3", "DCAF10", "SRSF1", "SMAD6", "MTCL1",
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
CELL_TYPES = {
    "HSC": ("C02: Hepatic stellate cells", "C02: Hepatic stellate cells"),
    "LSEC": ("C01: LSECs", "C01: LSECs"),
    "CHOL": ("C03: Cholangiocytes", "C03: Cholangiocytes"),
    "HEP": ("C00: Hepatocytes", "C00: Hepatocytes"),
    "KUP": ("C04: Kupffer cells", "C04: Kupffer cells"),
    "CYT": ("C05: Cytotoxic lymphocytes", "C05: Cytotoxic lymphocytes"),
    "VEC": ("C06: Vascular endothelial cells", "C06: Vascular endothelial cells"),
    "TME": ("C07: Helper/memory T cells", "C07: Helper/memory T cells"),
}
COVARIATES = ["sex", "Age", "bmi", "dm"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_bulk(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        if header[0] != "gene_symbol" or len(header[1:]) != len(set(header[1:])):
            raise ValueError("Bulk count header or sample IDs are invalid")
        sample_ids = header[1:]
        library = np.zeros(len(sample_ids), dtype=float)
        targets = {}
        for row in reader:
            if len(row) != len(header):
                raise ValueError("Malformed bulk count row")
            values = np.asarray(row[1:], dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Invalid bulk counts")
            library += values
            if row[0] in GENES:
                if row[0] in targets:
                    raise ValueError(f"Duplicate gene: {row[0]}")
                targets[row[0]] = values
    if set(targets) != set(GENES) or (library <= 0).any():
        raise ValueError(f"Missing bulk genes: {sorted(set(GENES) - set(targets))}")
    bulk = pd.DataFrame({"sample_id": sample_ids})
    for gene in GENES:
        bulk[gene] = np.log2(1 + 1e6 * targets[gene] / library)
    return bulk


def read_bas(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(path) as archive:
        baseline = pd.read_csv(archive.open("df_baseline.csv"), dtype={"Unnamed: 0": str})
        metabolites = pd.read_csv(archive.open("df_metabolites_overlap.csv"),
                                  dtype={"Subject_ID": str})
    baseline = baseline.rename(columns={"Unnamed: 0": "subject_id"})
    metabolites = metabolites.rename(columns={"Subject_ID": "subject_id"})
    for table in (baseline, metabolites):
        table["subject_id"] = table.subject_id.str.strip()
        if table.subject_id.duplicated().any():
            raise ValueError("Duplicate participant in Bas data")
    if not set(metabolites.subject_id).issubset(set(baseline.subject_id)):
        raise ValueError("Metabolite IDs are not contained in baseline")
    normalized = {column.rstrip("*").strip().casefold(): column
                  for column in metabolites.columns}
    selected = {}
    for name in METABOLITES:
        original = normalized.get(name.casefold())
        if original is None:
            raise ValueError(f"Metabolite column not found: {name}")
        selected[f"met__{name}"] = original
    if len(set(selected.values())) != len(METABOLITES):
        raise ValueError("Metabolite columns are not unique")
    metabolites = metabolites[["subject_id", *selected.values()]].rename(
        columns={original: name for name, original in selected.items()})
    if len(metabolites.columns) != 24:
        raise ValueError("Expected exactly 23 selected metabolites")
    for column in metabolites.columns.drop("subject_id"):
        metabolites[column] = pd.to_numeric(metabolites[column], errors="raise")
    return baseline, metabolites


def correlation(frame: pd.DataFrame, x: str, y: str) -> dict:
    valid = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(valid)
    if n < 8 or valid[x].nunique() < 3 or valid[y].nunique() < 3:
        return {"n": n, "rho": np.nan, "p": np.nan}
    fit = spearmanr(valid[x], valid[y])
    return {"n": n, "rho": float(fit.statistic), "p": float(fit.pvalue)}


def partial_rank(frame: pd.DataFrame, x: str, y: str,
                 covariates: list[str]) -> dict:
    valid = frame[[x, y, *covariates]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(valid)
    if n < max(12, len(covariates) + 7) or valid[x].nunique() < 3 or valid[y].nunique() < 3:
        return {"partial_n": n, "partial_rho": np.nan, "partial_p": np.nan}
    design = np.column_stack((np.ones(n), valid[covariates].to_numpy(dtype=float)))
    rank = np.linalg.matrix_rank(design)
    rx = rankdata(valid[x].to_numpy(dtype=float))
    ry = rankdata(valid[y].to_numpy(dtype=float))
    residual_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    residual_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.std(residual_x) == 0 or np.std(residual_y) == 0:
        return {"partial_n": n, "partial_rho": np.nan, "partial_p": np.nan}
    rho = float(pearsonr(residual_x, residual_y).statistic)
    degrees = n - rank - 1
    p = float(2 * t_dist.sf(abs(rho * np.sqrt(
        degrees / max(1e-15, 1 - rho * rho))), degrees))
    return {"partial_n": n, "partial_rho": rho, "partial_p": p}


def fdr(table: pd.DataFrame, p_col: str, q_col: str) -> pd.DataFrame:
    table[q_col] = np.nan
    valid = table[p_col].notna()
    if valid.any():
        table.loc[valid, q_col] = multipletests(table.loc[valid, p_col], method="fdr_bh")[1]
    return table


def two_clusters(expression: pd.DataFrame, anchor: str | None = None) -> dict[str, list[str]]:
    rho = expression.corr(method="spearman").fillna(0)
    np.fill_diagonal(rho.values, 1)
    distance = np.clip(1 - rho.to_numpy(), 0, None)
    labels = fcluster(linkage(squareform(distance), method="average"),
                      2, criterion="maxclust")
    clusters = {value: sorted(expression.columns[labels == value])
                for value in np.unique(labels)}
    if len(clusters) != 2:
        raise ValueError("Two-cluster solution was not obtained")
    ordered = sorted(clusters.values(), key=lambda genes:
                     (anchor not in genes if anchor else True, genes[0]))
    return {"M1": ordered[0], "M2": ordered[1]}


def gene_zscores(expression: pd.DataFrame) -> pd.DataFrame:
    scale = expression.std(axis=0, ddof=0)
    if (scale <= 0).any():
        raise ValueError("Constant gene in module expression matrix")
    return (expression - expression.mean(axis=0)) / scale


def coherence(expression: pd.DataFrame, groups: dict[str, list[str]]) -> dict:
    corr = expression.corr(method="spearman")
    within = [float(corr.loc[a, b]) for genes in groups.values()
              for a, b in combinations(genes, 2)]
    between = [float(corr.loc[a, b]) for a in groups["M1"] for b in groups["M2"]]
    return {"median_within_rho": float(np.median(within)) if within else np.nan,
            "median_between_rho": float(np.median(between)) if between else np.nan}


def bootstrap_coclustering(expression: pd.DataFrame,
                           groups: dict[str, list[str]], seed: int,
                           iterations: int = 200) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    genes = list(expression.columns)
    values = expression.to_numpy()
    pairs = {name: list(combinations(members, 2)) for name, members in groups.items()}
    counts = {name: np.zeros(len(members), dtype=float) for name, members in pairs.items()}
    for _ in range(iterations):
        subset = pd.DataFrame(values[rng.integers(0, len(values), len(values))],
                              columns=genes)
        try:
            sampled = two_clusters(subset)
        except ValueError:
            continue
        membership = {gene: module for module, members in sampled.items() for gene in members}
        for name, members in pairs.items():
            counts[name] += [membership[a] == membership[b] for a, b in members]
    return {name: float(np.median(counts[name] / iterations)) if len(counts[name]) else np.nan
            for name in groups}


def plot_bulk_membership(expression: pd.DataFrame, groups: dict[str, list[str]],
                         path: Path) -> None:
    genes = groups["M1"] + groups["M2"]
    matrix = expression[genes].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.2, 7.0), constrained_layout=True)
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(genes)), genes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(genes)), genes, fontsize=8)
    ax.axvline(len(groups["M1"]) - 0.5, color="black", lw=1)
    ax.axhline(len(groups["M1"]) - 0.5, color="black", lw=1)
    ax.set_title("Bulk 19-gene modules learned from all 296 samples")
    fig.colorbar(image, ax=ax, shrink=.75, label="Spearman rho")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_bulk_traits(bulk: pd.DataFrame, path: Path) -> None:
    panels = [
        ("M1", "twl", "M1 vs five-year %TWL"),
        ("M2", "twl", "M2 vs five-year %TWL"),
        ("M1", "C02: Hepatic stellate cells", "M1 vs inferred HSC fraction"),
        ("M1", "steatosis_grade", "M1 vs steatosis grade"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), constrained_layout=True)
    rng = np.random.default_rng(2409)
    for ax, (score, trait, title) in zip(axes.flat, panels):
        valid = bulk[[score, trait]].dropna()
        x = valid[trait].to_numpy(dtype=float)
        if trait == "steatosis_grade":
            x = x + rng.uniform(-.12, .12, len(x))
        ax.scatter(x, valid[score], s=17, alpha=.48, color="#1f4e79",
                   edgecolors="none")
        result = correlation(valid, score, trait)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(trait.replace("twl", "%TWL"))
        ax.set_ylabel("Mean gene z-score")
        ax.text(.03, .97, f"n={result['n']}; rho={result['rho']:+.2f}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_pathways(screen: pd.DataFrame, path: Path) -> None:
    rows = screen.pivot(index="display_label", columns="axis", values="rho")
    order = screen.loc[screen.axis.eq("TWL")].sort_values("rho").display_label.tolist()
    columns = ["M1", "M2", "TWL", "steatosis"]
    matrix = rows.loc[order, columns]
    fig, ax = plt.subplots(figsize=(8.3, 9.0), constrained_layout=True)
    image = ax.imshow(matrix, vmin=-.6, vmax=.6, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(columns)), columns, fontsize=10)
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
    ax.axvline(1.5, color="black", lw=.8)
    ax.set_title("Whole-liver pathway score correlations")
    fig.colorbar(image, ax=ax, shrink=.72, label="Spearman rho")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main() -> None:
    project = Path(__file__).resolve().parent
    root = project.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-zip", type=Path, default=project / "export_sets.zip")
    parser.add_argument("--counts", type=Path, default=root / "deconvolution iman/data/bulk_module_inputs/liver_counts_music_setC_samples.tsv.gz")
    parser.add_argument("--bulk-map", type=Path, default=root / "ethanol-metabolites/handoff/inputs/bulk_sample_metadata.tsv")
    parser.add_argument("--deconv", type=Path, default=root / "deconvolution iman/data/deconv_koen/liver/cell_proportions/proportions_music_setC.tsv")
    parser.add_argument("--atlas-summary", type=Path, default=project / "analysis/20261008_celltypes/archetype_subject_gene.json")
    parser.add_argument("--atlas-expression", type=Path, default=project / "analysis/20261008_celltypes/normalized_expr_20donors/archetype_normalized_expression.json")
    parser.add_argument("--pathway-scores", type=Path, default=root / "ethanol-metabolites/analysis/broad_programs/tables/bulk_broad_module_scores_by_participant.tsv")
    parser.add_argument("--pathway-registry", type=Path, default=root / "ethanol-metabolites/analysis/broad_programs/broad_module_registry.tsv")
    parser.add_argument("--outdir", type=Path, default=project / "analysis/20261009_modules")
    args = parser.parse_args()
    inputs = {"baseline_zip": args.baseline_zip, "counts": args.counts,
              "bulk_map": args.bulk_map, "deconv": args.deconv,
              "atlas_summary": args.atlas_summary,
              "atlas_expression": args.atlas_expression,
              "pathway_scores": args.pathway_scores,
              "pathway_registry": args.pathway_registry}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    args.outdir.mkdir(parents=True, exist_ok=True)

    baseline, metabolites = read_bas(args.baseline_zip)
    bulk = read_bulk(args.counts)
    mapping = pd.read_csv(args.bulk_map, sep="\t", dtype={"canonical_subject_id": str})
    mapping = mapping.loc[mapping.tissue.eq("liver"),
                          ["sample_id", "canonical_subject_id"]].rename(
                              columns={"canonical_subject_id": "subject_id"})
    if mapping.sample_id.duplicated().any() or mapping.subject_id.duplicated().any():
        raise ValueError("Canonical bulk map is not one-to-one")
    deconv = pd.read_csv(args.deconv, sep="\t")
    fraction_columns = deconv.columns.drop("sample_id").tolist()
    if deconv.sample_id.duplicated().any() or not np.allclose(
            deconv[fraction_columns].sum(axis=1), 1, atol=1e-6):
        raise ValueError("MuSiC proportions or sample IDs are invalid")
    if set(bulk.sample_id) != set(mapping.sample_id) or set(bulk.sample_id) != set(deconv.sample_id):
        raise ValueError("Bulk, mapping and MuSiC samples differ")
    bulk = bulk.merge(mapping, on="sample_id", validate="one_to_one")
    bulk = bulk.merge(deconv, on="sample_id", validate="one_to_one")
    bulk = bulk.merge(baseline, on="subject_id", how="left", validate="one_to_one")
    bulk = bulk.merge(metabolites, on="subject_id", how="left", validate="one_to_one")
    if len(bulk) != 296 or bulk.twl.notna().sum() != 160:
        raise ValueError("Unexpected bulk or outcome coverage")

    groups = two_clusters(bulk[GENES], anchor="VIPR1")
    gene_z = gene_zscores(bulk[GENES])
    for module, members in groups.items():
        bulk[module] = gene_z[members].mean(axis=1)
    module_names = list(groups)
    quartile_rows = []
    for module in module_names:
        linked = bulk.loc[bulk.twl.notna(), [module, "twl"]].copy()
        linked["quartile"] = pd.qcut(linked[module], 4, labels=[1, 2, 3, 4])
        for quartile, subset in linked.groupby("quartile", observed=True):
            quartile_rows.append({"module": module, "quartile": int(quartile),
                                  "n": len(subset),
                                  "median_twl": float(subset.twl.median()),
                                  "q25_twl": float(subset.twl.quantile(.25)),
                                  "q75_twl": float(subset.twl.quantile(.75)),
                                  "median_module_score": float(subset[module].median())})
    quartiles = pd.DataFrame(quartile_rows)
    if len(quartiles) != 8 or not quartiles.n.eq(40).all():
        raise ValueError("Unexpected module quartiles")
    quartiles.to_csv(args.outdir / "bulk_module_twl_quartiles.tsv", sep="\t", index=False)

    atlas_expression = pd.DataFrame(json.loads(args.atlas_expression.read_text()))
    atlas_expression = atlas_expression.loc[
        atlas_expression.gene.isin(GENES) & atlas_expression.n_donors.ge(20)]
    representation_rows = []
    for module, members in groups.items():
        for gene in members:
            ranked = atlas_expression.loc[atlas_expression.gene.eq(gene)].sort_values(
                "median_cpm", ascending=False)
            if len(ranked) < 2:
                raise ValueError(f"Insufficient atlas expression coverage for {gene}")
            first, second = ranked.iloc[0], ranked.iloc[1]
            representation_rows.append({"module": module, "gene": gene,
                                        "top_cell_type": first.cell_type,
                                        "top_median_cpm": first.median_cpm,
                                        "second_cell_type": second.cell_type,
                                        "second_median_cpm": second.median_cpm,
                                        "top_to_second_ratio": first.median_cpm / second.median_cpm
                                        if second.median_cpm > 0 else np.nan})
    pd.DataFrame(representation_rows).to_csv(
        args.outdir / "bulk_module_atlas_representation.tsv", sep="\t", index=False)
    bulk_definition = pd.DataFrame([
        {"module": module, "gene": gene, "n_genes": len(members)}
        for module, members in groups.items() for gene in members])
    bulk_definition.to_csv(args.outdir / "bulk_module_genes.tsv", sep="\t", index=False)
    plot_bulk_membership(bulk[GENES], groups, args.outdir / "bulk_modules.png")
    plot_bulk_traits(bulk, args.outdir / "bulk_module_traits.png")
    bulk_coherence = coherence(bulk[GENES], groups)
    bulk_stability = bootstrap_coclustering(bulk[GENES], groups, seed=2409)

    outcome_rows, steat_rows, fraction_rows, metabolite_rows = [], [], [], []
    fraction_sensitivity = []
    for module in module_names:
        raw = correlation(bulk, module, "twl")
        adjusted = partial_rank(bulk, module, "twl", COVARIATES)
        steat_adjusted = partial_rank(bulk, module, "twl", [*COVARIATES, "steatosis_grade"])
        outcome_rows.append({"module": module, **raw,
                             **{f"adj_{key}": value for key, value in adjusted.items()},
                             **{f"steat_adj_{key}": value for key, value in steat_adjusted.items()}})
        for fraction in ("C02: Hepatic stellate cells", "C00: Hepatocytes"):
            sensitivity = partial_rank(bulk, module, "twl",
                                       [*COVARIATES, "steatosis_grade", fraction])
            fraction_sensitivity.append({"module": module, "fraction": fraction,
                                         **sensitivity})
        raw = correlation(bulk, module, "steatosis_grade")
        adjusted = partial_rank(bulk, module, "steatosis_grade", COVARIATES)
        steat_rows.append({"module": module, **raw,
                           **{f"adj_{key}": value for key, value in adjusted.items()}})
        for fraction in fraction_columns:
            raw = correlation(bulk, module, fraction)
            adjusted = partial_rank(bulk, module, fraction,
                                    [*COVARIATES, "steatosis_grade"])
            fraction_rows.append({"module": module, "fraction": fraction, **raw,
                                  **{f"adj_{key}": value for key, value in adjusted.items()}})
        for metabolite in metabolites.columns.drop("subject_id"):
            raw = correlation(bulk, module, metabolite)
            adjusted = partial_rank(bulk, module, metabolite,
                                    [*COVARIATES, "steatosis_grade"])
            metabolite_rows.append({"module": module, "metabolite": metabolite.removeprefix("met__"),
                                    **raw, **{f"adj_{key}": value for key, value in adjusted.items()}})
    bulk_twl = fdr(pd.DataFrame(outcome_rows), "p", "q_2_modules")
    fdr(bulk_twl, "adj_partial_p", "adj_q_2_modules")
    fdr(bulk_twl, "steat_adj_partial_p", "steat_adj_q_2_modules")
    fraction_sensitivity = fdr(pd.DataFrame(fraction_sensitivity),
                               "partial_p", "q_4_tests")
    bulk_steat = fdr(pd.DataFrame(steat_rows), "p", "q_2_modules")
    fdr(bulk_steat, "adj_partial_p", "adj_q_2_modules")
    bulk_fraction = fdr(pd.DataFrame(fraction_rows), "p", "q_16_tests")
    fdr(bulk_fraction, "adj_partial_p", "adj_q_16_tests")
    bulk_metabolite = fdr(pd.DataFrame(metabolite_rows), "p", "q_46_tests")
    fdr(bulk_metabolite, "adj_partial_p", "adj_q_46_tests")
    if len(bulk_metabolite) != 2 * len(METABOLITES):
        raise ValueError("Bulk module-metabolite test family is incomplete")
    for name, table in (("bulk_module_twl.tsv", bulk_twl),
                        ("bulk_module_twl_fraction_sensitivity.tsv", fraction_sensitivity),
                        ("bulk_module_steatosis.tsv", bulk_steat),
                        ("bulk_module_fractions.tsv", bulk_fraction),
                        ("bulk_module_metabolites.tsv", bulk_metabolite)):
        table.to_csv(args.outdir / name, sep="\t", index=False)

    atlas = pd.DataFrame(json.loads(args.atlas_summary.read_text()))
    atlas["subject_id"] = atlas.subject_id.astype(str).str.strip()
    if set(atlas.gene) != set(GENES) or atlas.duplicated(
            ["subject_id", "cell_type", "gene"]).any():
        raise ValueError("Atlas donor summary is incomplete or duplicated")
    cell_definitions, cell_coherence, cell_outcomes = [], [], []
    cell_steatosis, cell_fractions, cell_bulk_links = [], [], []
    omitted_cell_clusters = []
    for cell_id, (cell_type, matching_fraction) in CELL_TYPES.items():
        subset = atlas.loc[atlas.cell_type.eq(cell_type) & atlas.n_nuclei.ge(10)].copy()
        donor_n = subset.subject_id.nunique()
        if donor_n < 24:
            raise ValueError(f"Too few donors for {cell_id}: {donor_n}")
        positive = subset.groupby("gene").sum_gene_counts.apply(lambda values: int((values > 0).sum()))
        median_cpm = subset.groupby("gene").pseudobulk_cpm.median()
        eligible = sorted(gene for gene in GENES if positive[gene] >= .70 * donor_n
                          and median_cpm[gene] >= 1)
        if len(eligible) < 6:
            raise ValueError(f"Too few robust genes in {cell_id}: {eligible}")
        wide = subset.loc[subset.gene.isin(eligible)].pivot(
            index="subject_id", columns="gene", values="pseudobulk_cpm")
        if wide.isna().any().any():
            raise ValueError(f"Incomplete donor-gene matrix in {cell_id}")
        expression = np.log2(1 + wide)
        cell_groups = two_clusters(expression)
        cell_z = gene_zscores(expression)
        metrics = coherence(expression, cell_groups)
        stability = bootstrap_coclustering(expression, cell_groups,
                                          seed=2409 + len(cell_id))
        scores = pd.DataFrame({"subject_id": expression.index})
        scored_modules = []
        for module, members in cell_groups.items():
            identifier = f"{cell_id}_{module}"
            if len(members) < 2:
                omitted_cell_clusters.append({"module": identifier, "cell_type": cell_type,
                                              "gene": members[0], "reason": "singleton cluster"})
                continue
            scored_modules.append(identifier)
            for gene in members:
                cell_definitions.append({"module": identifier, "cell_type": cell_type,
                                         "gene": gene, "n_genes": len(members),
                                         "positive_donors": int(positive[gene]),
                                         "median_cpm": float(median_cpm[gene])})
            scores[identifier] = cell_z[members].mean(axis=1).to_numpy()
            cell_coherence.append({"module": identifier, "cell_type": cell_type,
                                   "n_donors": donor_n, "n_genes": len(members),
                                   "median_within_rho": float(expression[members].corr(
                                       method="spearman").where(
                                           np.triu(np.ones((len(members), len(members))), 1).astype(bool))
                                       .stack().median()) if len(members) > 1 else np.nan,
                                   "median_between_rho": metrics["median_between_rho"],
                                   "bootstrap_within_coclustering": stability[module]})
        scores = scores.merge(baseline, on="subject_id", how="left", validate="one_to_one")
        scores = scores.merge(bulk[["subject_id", *module_names, matching_fraction]],
                              on="subject_id", how="left", validate="one_to_one")
        for identifier in scored_modules:
            cell_outcomes.append({"module": identifier, "cell_type": cell_type,
                                  **correlation(scores, identifier, "twl"),
                                  **{f"sex_steat_{key}": value for key, value in partial_rank(
                                      scores, identifier, "twl", ["sex", "steatosis_grade"]).items()}})
            cell_steatosis.append({"module": identifier, "cell_type": cell_type,
                                   **correlation(scores, identifier, "steatosis_grade"),
                                   **{f"sex_adj_{key}": value for key, value in partial_rank(
                                       scores, identifier, "steatosis_grade", ["sex"]).items()}})
            cell_fractions.append({"module": identifier, "cell_type": cell_type,
                                   "fraction": matching_fraction,
                                   **correlation(scores, identifier, matching_fraction)})
            for bulk_module in module_names:
                cell_bulk_links.append({"module": identifier, "cell_type": cell_type,
                                        "bulk_module": bulk_module,
                                        **correlation(scores, identifier, bulk_module)})
    n_cell_modules = len(cell_outcomes)
    cell_tables = {
        "cell_module_genes.tsv": pd.DataFrame(cell_definitions),
        "cell_module_coherence.tsv": pd.DataFrame(cell_coherence),
        "cell_module_omitted.tsv": pd.DataFrame(omitted_cell_clusters),
        "cell_module_twl.tsv": fdr(pd.DataFrame(cell_outcomes), "p", "q_cell_modules"),
        "cell_module_steatosis.tsv": fdr(pd.DataFrame(cell_steatosis), "p", "q_cell_modules"),
        "cell_module_fractions.tsv": fdr(pd.DataFrame(cell_fractions), "p", "q_cell_modules"),
        "cell_module_bulk_links.tsv": fdr(pd.DataFrame(cell_bulk_links), "p", "q_cell_bulk_tests"),
    }
    if n_cell_modules + len(omitted_cell_clusters) != 2 * len(CELL_TYPES) or len(cell_bulk_links) != 2 * n_cell_modules:
        raise ValueError("Cell-type module test families are incomplete")
    fdr(cell_tables["cell_module_twl.tsv"], "sex_steat_partial_p", "sex_steat_q_cell_modules")
    fdr(cell_tables["cell_module_steatosis.tsv"], "sex_adj_partial_p", "sex_adj_q_cell_modules")
    for name, table in cell_tables.items():
        table.to_csv(args.outdir / name, sep="\t", index=False)

    pathway = pd.read_csv(args.pathway_scores, sep="\t", dtype={"Subject_ID": str})
    pathway = pathway.loc[pathway.tissue.eq("liv")].copy()
    if pathway.duplicated(["sample_id", "pathway_id"]).any():
        raise ValueError("Duplicate pathway score")
    pathway = pathway.merge(bulk[["sample_id", "subject_id", *module_names,
                                  "twl", "steatosis_grade", *COVARIATES,
                                  *metabolites.columns.drop("subject_id")]],
                            on="sample_id", validate="many_to_one")
    if not pathway.Subject_ID.eq(pathway.subject_id).all():
        raise ValueError("Pathway score subject IDs differ from canonical map")
    pathway_ids = sorted(pathway.pathway_id.unique())
    if len(pathway_ids) != 22 or len(pathway) != 296 * 22:
        raise ValueError("Unexpected precomputed liver pathway coverage")
    registry = pd.read_csv(args.pathway_registry, sep="\t")
    registry = registry.loc[registry.tissue.eq("liv")].drop_duplicates("pathway_id")
    if set(pathway_ids) != set(registry.pathway_id):
        raise ValueError("Score and registry pathway IDs differ")
    gene_overlap = {row.pathway_id: sorted(set(str(row.genes).split("|")) & set(GENES))
                    for row in registry.itertuples()}
    pathway_rows, pathway_metabolites = [], []
    for pathway_id, subset in pathway.groupby("pathway_id", sort=True):
        label = subset.display_label.iloc[0]
        for axis in [*module_names, "twl", "steatosis_grade"]:
            stats = correlation(subset, "module_score", axis)
            row = {"pathway_id": pathway_id, "display_label": label,
                   "axis": "steatosis" if axis == "steatosis_grade" else
                           "TWL" if axis == "twl" else axis,
                   "overlap_n": len(gene_overlap[pathway_id]),
                   "overlap_genes": "|".join(gene_overlap[pathway_id]), **stats}
            if axis == "twl":
                row.update({f"steat_adj_{key}": value for key, value in partial_rank(
                    subset, "module_score", axis, [*COVARIATES, "steatosis_grade"]).items()})
                row.update({f"gene_adj_{key}": value for key, value in partial_rank(
                    subset, "module_score", axis,
                    [*COVARIATES, "steatosis_grade", *module_names]).items()})
            elif axis == "steatosis_grade":
                row.update({f"adj_{key}": value for key, value in partial_rank(
                    subset, "module_score", axis, COVARIATES).items()})
            pathway_rows.append(row)
        for metabolite in metabolites.columns.drop("subject_id"):
            stats = partial_rank(subset, "module_score", metabolite, COVARIATES)
            steat = partial_rank(subset, "module_score", metabolite,
                                 [*COVARIATES, "steatosis_grade"])
            outcome = partial_rank(subset, "module_score", metabolite,
                                   [*COVARIATES, "steatosis_grade", "twl"])
            pathway_metabolites.append({"pathway_id": pathway_id, "display_label": label,
                                        "metabolite": metabolite.removeprefix("met__"),
                                        "overlap_n": len(gene_overlap[pathway_id]),
                                        **stats,
                                        **{f"steat_{key}": value for key, value in steat.items()},
                                        **{f"outcome_{key}": value for key, value in outcome.items()}})
    pathway_screen = pd.DataFrame(pathway_rows)
    pathway_screen["q_family"] = np.nan
    module_mask = pathway_screen.axis.isin(module_names) & pathway_screen.p.notna()
    pathway_screen.loc[module_mask, "q_family"] = multipletests(
        pathway_screen.loc[module_mask, "p"], method="fdr_bh")[1]
    for axis in ("TWL", "steatosis"):
        mask = pathway_screen.axis.eq(axis) & pathway_screen.p.notna()
        pathway_screen.loc[mask, "q_family"] = multipletests(
            pathway_screen.loc[mask, "p"], method="fdr_bh")[1]
    for axis, p_col, q_col in (("TWL", "steat_adj_partial_p", "steat_adj_q_22"),
                               ("TWL", "gene_adj_partial_p", "gene_adj_q_22"),
                               ("steatosis", "adj_partial_p", "adj_q_22")):
        mask = pathway_screen.axis.eq(axis)
        subset = fdr(pathway_screen.loc[mask].copy(), p_col, q_col)
        pathway_screen.loc[mask, q_col] = subset[q_col].to_numpy()
    pathway_metabolites = fdr(pd.DataFrame(pathway_metabolites),
                              "partial_p", "partial_q_506")
    fdr(pathway_metabolites, "steat_partial_p", "steat_q_506")
    fdr(pathway_metabolites, "outcome_partial_p", "outcome_q_506")
    if len(pathway_metabolites) != len(pathway_ids) * len(METABOLITES):
        raise ValueError("Pathway-metabolite test family is incomplete")
    pathway_screen.to_csv(args.outdir / "pathway_screen.tsv", sep="\t", index=False)
    pathway_metabolites.to_csv(args.outdir / "pathway_metabolites.tsv", sep="\t", index=False)
    plot_pathways(pathway_screen, args.outdir / "pathway_screen.png")

    audit = {
        "inputs": {name: {"filename": path.name, "sha256": sha256(path)}
                   for name, path in inputs.items()},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "sample_sizes": {"bulk": len(bulk), "bulk_twl": int(bulk.twl.notna().sum()),
                         "bulk_metabolites": int(bulk[metabolites.columns[1]].notna().sum()),
                         "atlas_donors": int(atlas.subject_id.nunique()),
                         "cell_types": len(CELL_TYPES),
                         "cell_modules_scored": n_cell_modules,
                         "cell_singletons_omitted": len(omitted_cell_clusters),
                         "pathways": len(pathway_ids)},
        "bulk_modules": groups,
        "bulk_coherence": bulk_coherence,
        "bulk_bootstrap_within_coclustering": bulk_stability,
        "methods": {
            "expression": "bulk log2(1+CPM) from full count-library denominator; atlas donor-population log2(1+counts_cb pseudobulk CPM)",
            "partition": "average-linkage hierarchical clustering on 1-Spearman rho, two clusters, outcome-blinded",
            "score": "mean within-gene z-score; bulk standardized across 296 samples; atlas standardized across eligible donors per cell type",
            "adjusted_association": "Pearson correlation of ranked outcome and ranked score after residualizing both against the listed raw-scale covariates; t approximation for p values",
            "atlas_filter": "eight MuSiC archetypes; at least 10 nuclei per donor-population, at least 24 donors per cell type, positive counts in >=70% of donors and median pseudobulk CPM >=1; singleton clusters omitted",
            "pathway_screen": "22 pre-existing whole-liver scores; 22 TWL and steatosis tests, 44 module links, 506 pathway-metabolite links; outcome models additionally adjust for both 19-gene modules, metabolite sensitivity models for TWL",
            "fdr": "BH separately by prespecified family and model; all adjusted p values are exploratory",
        },
        "limitations": [
            "The 19 genes and 23 metabolites were previously nominated using the same five-year cohort; new outcome correlations are descriptive, not predictive validation.",
            "Eight cell-type partitions use at most 34 atlas donors and 20 with TWL; partitions and associations may be unstable.",
            "Whole-liver pathway scores are not cell-type-specific, even when their gene sets were used in a cell-type-scoped atlas analysis.",
            "MuSiC fractions are inferred from bulk RNA and subject to compositional closure.",
        ],
    }
    (args.outdir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"sample_sizes": audit["sample_sizes"],
                      "bulk_modules": groups}, indent=2))


if __name__ == "__main__":
    main()
