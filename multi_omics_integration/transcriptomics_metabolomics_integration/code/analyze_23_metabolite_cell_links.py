"""Test Bas' 23 metabolites against focused liver programs and cell fractions.

The program definitions and scores were generated before this five-year
analysis. Bulk and atlas measurements are analyzed at participant level.
No individual-level values are written to the result directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, rankdata, spearmanr, t as t_dist
from statsmodels.stats.multitest import multipletests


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

# Selected by biological compartment and pathway before looking at metabolite results.
PROGRAMS = [
    ("liv__hsc_stromal__hm_tgf_beta_signaling",
     "HALLMARK_TGF_BETA_SIGNALING", "TGF-beta signalling"),
    ("liv__hsc_stromal__re_extracellular_matrix_organization",
     "REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION", "Matrix organization"),
    ("liv__lsec__hm_inflammatory_response",
     "HALLMARK_INFLAMMATORY_RESPONSE", "Inflammatory response"),
    ("liv__hepatocyte__cur_lipotoxic_stress",
     "CURATED_LIPOTOXIC_STRESS", "Lipotoxic stress"),
]

FRACTIONS = [
    "C02: Hepatic stellate cells", "C01: LSECs", "C03: Cholangiocytes",
]
MATCHED_FRACTION = {
    "HALLMARK_TGF_BETA_SIGNALING": "C02: Hepatic stellate cells",
    "REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION": "C02: Hepatic stellate cells",
    "HALLMARK_INFLAMMATORY_RESPONSE": "C01: LSECs",
    "CURATED_LIPOTOXIC_STRESS": "C00: Hepatocytes",
}
COVARIATES = ["sex", "Age", "bmi", "dm"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bas_tables(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        baseline = pd.read_csv(archive.open("df_baseline.csv"),
                               dtype={"Unnamed: 0": str})
        metabolites = pd.read_csv(archive.open("df_metabolites_overlap.csv"),
                                  dtype={"Subject_ID": str})
    baseline = baseline.rename(columns={"Unnamed: 0": "subject_id"})
    metabolites = metabolites.rename(columns={"Subject_ID": "subject_id"})
    for table in (baseline, metabolites):
        table.subject_id = table.subject_id.str.strip()
        if table.subject_id.duplicated().any():
            raise ValueError("Duplicate participant identifiers in Bas data")
    if not set(metabolites.subject_id).issubset(set(baseline.subject_id)):
        raise ValueError("Metabolite IDs not contained in baseline table")
    normalized = {column.rstrip("*").strip().casefold(): column
                  for column in metabolites.columns}
    mapping = {}
    for name in METABOLITES:
        if name.casefold() not in normalized:
            raise ValueError(f"Missing nominated metabolite: {name}")
        mapping[name] = normalized[name.casefold()]
    selected = metabolites[["subject_id", *mapping.values()]].copy()
    selected = selected.rename(columns={source: f"met__{name}"
                                        for name, source in mapping.items()})
    for name in METABOLITES:
        selected[f"met__{name}"] = pd.to_numeric(
            selected[f"met__{name}"], errors="raise")
    return baseline, selected, mapping


def canonical_bulk_map(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", dtype={"canonical_subject_id": str})
    table = table.loc[table.tissue.eq("liver"),
                      ["sample_id", "canonical_subject_id"]].rename(
                          columns={"canonical_subject_id": "subject_id"})
    if table.sample_id.duplicated().any() or table.subject_id.duplicated().any():
        raise ValueError("Canonical liver bulk mapping is not one-to-one")
    return table


def load_bulk_programs(path: Path, mapping: pd.DataFrame,
                       baseline: pd.DataFrame, metabolites: pd.DataFrame) -> pd.DataFrame:
    scores = pd.read_csv(path, sep="\t", dtype={"Subject_ID": str})
    pathways = {pathway for _, pathway, _ in PROGRAMS}
    scores = scores.loc[scores.tissue.eq("liv") & scores.pathway_id.isin(pathways)].copy()
    if scores.duplicated(["sample_id", "pathway_id"]).any():
        raise ValueError("Duplicate bulk pathway score")
    scores = scores.merge(mapping, on="sample_id", validate="many_to_one")
    if not scores.Subject_ID.eq(scores.subject_id).all():
        raise ValueError("Original score IDs differ from canonical bulk map")
    scores = scores.merge(baseline, on="subject_id", how="left", validate="many_to_one")
    scores = scores.merge(metabolites, on="subject_id", how="left", validate="many_to_one")
    if scores.pathway_id.nunique() != len(PROGRAMS):
        raise ValueError("Missing selected bulk pathway")
    return scores


def load_atlas_programs(path: Path, atlas_summary: Path,
                        baseline: pd.DataFrame,
                        metabolites: pd.DataFrame) -> pd.DataFrame:
    atlas = pd.DataFrame(json.loads(atlas_summary.read_text()))
    known_donors = set(atlas.subject_id.astype(str).str.strip())
    sample_map = pd.DataFrame({"subject_id": sorted(known_donors)})
    sample_map["sample_id"] = "BARIA_" + sample_map.subject_id
    scores = pd.read_csv(path, sep="\t")
    modules = {module for module, _, _ in PROGRAMS}
    scores = scores.loc[scores.tissue.eq("liv") & scores.module_id.isin(modules)].copy()
    if scores.duplicated(["sample_id", "module_id"]).any():
        raise ValueError("Duplicate atlas donor-module score")
    if set(scores.sample_id) != set(sample_map.sample_id):
        raise ValueError("Atlas module sample IDs differ from audited atlas donors")
    if (scores.n_cells < 10).any():
        raise ValueError("Atlas module score has fewer than ten cells")
    scores = scores.merge(sample_map, on="sample_id", validate="many_to_one")
    scores = scores.merge(baseline, on="subject_id", how="left", validate="many_to_one")
    scores = scores.merge(metabolites, on="subject_id", how="left", validate="many_to_one")
    if scores.module_id.nunique() != len(PROGRAMS):
        raise ValueError("Missing selected atlas program")
    return scores


def load_fractions(path: Path, mapping: pd.DataFrame,
                   baseline: pd.DataFrame,
                   metabolites: pd.DataFrame) -> pd.DataFrame:
    fractions = pd.read_csv(path, sep="\t")
    if fractions.sample_id.duplicated().any():
        raise ValueError("Duplicate MuSiC sample ID")
    if not set(FRACTIONS).issubset(set(fractions.columns)):
        raise ValueError("Missing nominated MuSiC fraction")
    all_fractions = [column for column in fractions if column != "sample_id"]
    if not np.allclose(fractions[all_fractions].sum(axis=1), 1, atol=1e-6):
        raise ValueError("MuSiC fractions do not sum to one")
    if set(fractions.sample_id) != set(mapping.sample_id):
        raise ValueError("MuSiC and canonical bulk sample IDs differ")
    fractions = fractions.merge(mapping, on="sample_id", validate="one_to_one")
    fractions = fractions.merge(baseline, on="subject_id", how="left", validate="one_to_one")
    fractions = fractions.merge(metabolites, on="subject_id", how="left", validate="one_to_one")
    return fractions


def spearman(frame: pd.DataFrame, x: str, y: str) -> dict:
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
    if n < 12 or valid[x].nunique() < 3 or valid[y].nunique() < 3:
        return {"n": n, "rho": np.nan, "p": np.nan}
    design = np.column_stack((np.ones(n), valid[covariates].to_numpy(dtype=float)))
    rank = np.linalg.matrix_rank(design)
    rx = rankdata(valid[x].to_numpy(dtype=float))
    ry = rankdata(valid[y].to_numpy(dtype=float))
    residual_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    residual_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.std(residual_x) == 0 or np.std(residual_y) == 0:
        return {"n": n, "rho": np.nan, "p": np.nan}
    rho = float(pearsonr(residual_x, residual_y).statistic)
    degrees = n - rank - 1
    p_value = float(2 * t_dist.sf(abs(rho * np.sqrt(
        degrees / max(1e-15, 1 - rho * rho))), degrees))
    return {"n": n, "rho": rho, "p": p_value}


def add_fdr(table: pd.DataFrame, p_column: str, q_column: str) -> None:
    table[q_column] = np.nan
    valid = table[p_column].notna()
    if valid.any():
        table.loc[valid, q_column] = multipletests(
            table.loc[valid, p_column], method="fdr_bh")[1]


def leave_one_out_range(frame: pd.DataFrame, x: str, y: str) -> dict:
    paired = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(paired) < 12:
        return {"rho_loo_min": np.nan, "rho_loo_max": np.nan}
    estimates = []
    for index in paired.index:
        subset = paired.drop(index)
        estimates.append(float(spearmanr(subset[x], subset[y]).statistic))
    return {"rho_loo_min": float(min(estimates)),
            "rho_loo_max": float(max(estimates))}


def associations(scores: pd.DataFrame, key: str, dataset: str) -> pd.DataFrame:
    rows = []
    for module_id, pathway_id, label in PROGRAMS:
        identifier = module_id if dataset == "atlas" else pathway_id
        subset = scores.loc[scores[key].eq(identifier)].copy()
        for metabolite in METABOLITES:
            column = f"met__{metabolite}"
            raw = spearman(subset, "module_score", column)
            row = {"dataset": dataset, "program": label, "module_id": module_id,
                   "pathway_id": pathway_id, "metabolite": metabolite,
                   "n": raw["n"], "rho": raw["rho"], "p": raw["p"]}
            if dataset == "bulk":
                adjusted = partial_rank(subset, "module_score", column, COVARIATES)
                steatosis = partial_rank(
                    subset, "module_score", column,
                    [*COVARIATES, "steatosis_grade"])
                composition = partial_rank(
                    subset, "module_score", column,
                    [*COVARIATES, MATCHED_FRACTION[pathway_id]])
                composition_steatosis = partial_rank(
                    subset, "module_score", column,
                    [*COVARIATES, "steatosis_grade", MATCHED_FRACTION[pathway_id]])
                row.update({"partial_n": adjusted["n"],
                            "partial_rho": adjusted["rho"],
                            "partial_p": adjusted["p"],
                            "steat_partial_n": steatosis["n"],
                            "steat_partial_rho": steatosis["rho"],
                            "steat_partial_p": steatosis["p"],
                            "matched_fraction": MATCHED_FRACTION[pathway_id],
                            "composition_partial_n": composition["n"],
                            "composition_partial_rho": composition["rho"],
                            "composition_partial_p": composition["p"],
                            "composition_steat_partial_n": composition_steatosis["n"],
                            "composition_steat_partial_rho": composition_steatosis["rho"],
                            "composition_steat_partial_p": composition_steatosis["p"]})
            else:
                sensitivity = partial_rank(
                    subset, "module_score", column,
                    ["sex", "steatosis_grade"])
                row.update({"sex_steat_n": sensitivity["n"],
                            "sex_steat_rho": sensitivity["rho"],
                            "sex_steat_p": sensitivity["p"],
                            **leave_one_out_range(subset, "module_score", column)})
            rows.append(row)
    table = pd.DataFrame(rows)
    add_fdr(table, "p", "q_92_pairs")
    if dataset == "bulk":
        add_fdr(table, "partial_p", "partial_q_92_pairs")
        add_fdr(table, "steat_partial_p", "steat_partial_q_92_pairs")
        add_fdr(table, "composition_partial_p", "composition_partial_q_92_pairs")
        add_fdr(table, "composition_steat_partial_p", "composition_steat_partial_q_92_pairs")
    else:
        add_fdr(table, "sex_steat_p", "sex_steat_q_92_pairs")
    return table


def fraction_associations(fractions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for population in FRACTIONS:
        for metabolite in METABOLITES:
            column = f"met__{metabolite}"
            raw = spearman(fractions, population, column)
            adjusted = partial_rank(fractions, population, column, COVARIATES)
            steatosis = partial_rank(
                fractions, population, column, [*COVARIATES, "steatosis_grade"])
            rows.append({"population": population, "metabolite": metabolite,
                         "n": raw["n"], "rho": raw["rho"], "p": raw["p"],
                         "partial_n": adjusted["n"],
                         "partial_rho": adjusted["rho"],
                         "partial_p": adjusted["p"],
                         "steat_partial_n": steatosis["n"],
                         "steat_partial_rho": steatosis["rho"],
                         "steat_partial_p": steatosis["p"]})
    table = pd.DataFrame(rows)
    add_fdr(table, "p", "q_69_pairs")
    add_fdr(table, "partial_p", "partial_q_69_pairs")
    add_fdr(table, "steat_partial_p", "steat_partial_q_69_pairs")
    return table


def program_twl(bulk: pd.DataFrame, atlas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, scores, key in (("bulk", bulk, "pathway_id"),
                                 ("atlas", atlas, "module_id")):
        for module_id, pathway_id, label in PROGRAMS:
            identifier = module_id if dataset == "atlas" else pathway_id
            subset = scores.loc[scores[key].eq(identifier)]
            result = spearman(subset, "module_score", "twl")
            row = {"dataset": dataset, "program": label,
                   "n": result["n"], "rho": result["rho"], "p": result["p"]}
            if dataset == "bulk":
                adjusted = partial_rank(subset, "module_score", "twl", COVARIATES)
                steatosis = partial_rank(
                    subset, "module_score", "twl",
                    [*COVARIATES, "steatosis_grade"])
                row.update({"partial_n": adjusted["n"],
                            "partial_rho": adjusted["rho"],
                            "partial_p": adjusted["p"],
                            "steat_partial_n": steatosis["n"],
                            "steat_partial_rho": steatosis["rho"],
                            "steat_partial_p": steatosis["p"]})
            rows.append(row)
    table = pd.DataFrame(rows)
    table["q_4_programs"] = np.nan
    for _, group in table.groupby("dataset"):
        table.loc[group.index, "q_4_programs"] = multipletests(
            group.p, method="fdr_bh")[1]
    bulk_rows = table.dataset.eq("bulk")
    for p_col, q_col in (("partial_p", "partial_q_4_programs"),
                         ("steat_partial_p", "steat_partial_q_4_programs")):
        table[q_col] = np.nan
        table.loc[bulk_rows, q_col] = multipletests(
            table.loc[bulk_rows, p_col], method="fdr_bh")[1]
    return table


def matched_program_check(bulk: pd.DataFrame, atlas: pd.DataFrame
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    bulk_small = bulk[["subject_id", "pathway_id", "module_score",
                       *[f"met__{name}" for name in METABOLITES]]].rename(
                           columns={"module_score": "bulk_score"})
    atlas_small = atlas[["subject_id", "pathway_id", "module_score"]].rename(
        columns={"module_score": "atlas_score"})
    matched = bulk_small.merge(atlas_small, on=["subject_id", "pathway_id"],
                               validate="one_to_one")
    if matched.subject_id.nunique() != 29:
        raise ValueError("Unexpected bulk-atlas donor overlap")
    rows = []
    concordance = []
    for _, pathway_id, label in PROGRAMS:
        subset = matched.loc[matched.pathway_id.eq(pathway_id)].copy()
        result = spearman(subset, "bulk_score", "atlas_score")
        concordance.append({"program": label, "n": result["n"],
                            "rho": result["rho"], "p": result["p"]})
        for metabolite in METABOLITES:
            column = f"met__{metabolite}"
            bulk_result = spearman(subset, "bulk_score", column)
            atlas_result = spearman(subset, "atlas_score", column)
            rows.append({"program": label, "metabolite": metabolite,
                         "matched_n": bulk_result["n"],
                         "bulk_rho": bulk_result["rho"],
                         "bulk_p": bulk_result["p"],
                         "atlas_rho": atlas_result["rho"],
                         "atlas_p": atlas_result["p"]})
    table = pd.DataFrame(rows)
    add_fdr(table, "bulk_p", "bulk_q_92_pairs")
    return table, pd.DataFrame(concordance)


def heatmap(programs: pd.DataFrame, fractions: pd.DataFrame, path: Path) -> None:
    labels = [label for _, _, label in PROGRAMS]
    columns = [*labels, "HSC fraction", "LSEC fraction", "Cholangiocyte fraction"]
    values = np.full((len(METABOLITES), len(columns)), np.nan)
    for i, metabolite in enumerate(METABOLITES):
        for j, label in enumerate(labels):
            row = programs.loc[programs.metabolite.eq(metabolite) &
                               programs.program.eq(label)]
            values[i, j] = row.partial_rho.iloc[0]
        for j, population in enumerate(FRACTIONS, start=len(labels)):
            row = fractions.loc[fractions.metabolite.eq(metabolite) &
                                fractions.population.eq(population)]
            values[i, j] = row.partial_rho.iloc[0]
    fig, ax = plt.subplots(figsize=(12.5, 11.5), constrained_layout=True)
    image = ax.imshow(values, vmin=-0.5, vmax=0.5, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(columns)), columns, rotation=50, ha="right", fontsize=9)
    ax.set_yticks(range(len(METABOLITES)), METABOLITES, fontsize=8)
    ax.axvline(len(labels) - 0.5, color="black", linewidth=0.7)
    ax.set_title("Bas' 23 metabolites versus liver programs and inferred fractions",
                 fontsize=12)
    fig.colorbar(image, ax=ax, shrink=0.78, label="Partial rank correlation")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    project = Path(__file__).resolve().parent
    root = project.parent
    broad = root / "ethanol-metabolites/analysis/broad_programs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-zip", type=Path, default=project / "export_sets.zip")
    parser.add_argument("--bulk-map", type=Path, default=root / "ethanol-metabolites/handoff/inputs/bulk_sample_metadata.tsv")
    parser.add_argument("--deconv", type=Path, default=root / "deconvolution iman/data/deconv_koen/liver/cell_proportions/proportions_music_setC.tsv")
    parser.add_argument("--bulk-scores", type=Path, default=broad / "tables/bulk_broad_module_scores_by_participant.tsv")
    parser.add_argument("--atlas-scores", type=Path, default=broad / "tables/sc_broad_module_scores_by_participant.tsv")
    parser.add_argument("--program-registry", type=Path, default=broad / "broad_module_registry.tsv")
    parser.add_argument("--atlas-summary", type=Path, default=project / "analysis/20261008_celltypes/archetype_subject_gene.json")
    parser.add_argument("--outdir", type=Path, default=project / "analysis/20261009_metabolite_cells")
    args = parser.parse_args()
    inputs = {"bas_tables": args.baseline_zip, "canonical_bulk_map": args.bulk_map,
              "music_fractions": args.deconv, "bulk_program_scores": args.bulk_scores,
              "atlas_program_scores": args.atlas_scores,
              "program_registry": args.program_registry,
              "atlas_donor_summary": args.atlas_summary}
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    baseline, metabolites, column_mapping = bas_tables(args.baseline_zip)
    mapping = canonical_bulk_map(args.bulk_map)
    bulk = load_bulk_programs(args.bulk_scores, mapping, baseline, metabolites)
    atlas = load_atlas_programs(args.atlas_scores, args.atlas_summary,
                                baseline, metabolites)
    fractions = load_fractions(args.deconv, mapping, baseline, metabolites)
    bulk = bulk.merge(fractions[["sample_id", *dict.fromkeys(MATCHED_FRACTION.values())]],
                      on="sample_id", validate="many_to_one")
    if (bulk.loc[bulk.pathway_id.eq(PROGRAMS[0][1]), "subject_id"]
            .isin(metabolites.subject_id).sum() != 151):
        raise ValueError("Unexpected bulk-metabolite overlap")
    if (atlas.loc[atlas.module_id.eq(PROGRAMS[0][0]), "subject_id"]
            .isin(metabolites.subject_id).sum() != 19):
        raise ValueError("Unexpected atlas-metabolite overlap")
    registry = pd.read_csv(args.program_registry, sep="\t")
    selected = registry.loc[registry.module_id.isin([p[0] for p in PROGRAMS]),
                            ["module_id", "pathway_id", "display_label", "compartment",
                             "module_class", "source_collection", "source_release",
                             "source_url", "gene_count_requested"]].copy()
    if len(selected) != len(PROGRAMS):
        raise ValueError("Selected program definitions absent from registry")
    bulk_assoc = associations(bulk, "pathway_id", "bulk")
    atlas_assoc = associations(atlas, "module_id", "atlas")
    fraction_assoc = fraction_associations(fractions)
    twl = program_twl(bulk, atlas)
    matched, concordance = matched_program_check(bulk, atlas)
    args.outdir.mkdir(parents=True, exist_ok=True)
    bulk_assoc.to_csv(args.outdir / "bulk_program_metabolite.tsv", sep="\t", index=False)
    atlas_assoc.to_csv(args.outdir / "atlas_program_metabolite.tsv", sep="\t", index=False)
    fraction_assoc.to_csv(args.outdir / "bulk_fraction_metabolite.tsv", sep="\t", index=False)
    twl.to_csv(args.outdir / "program_twl.tsv", sep="\t", index=False)
    matched.to_csv(args.outdir / "matched_program_metabolite.tsv", sep="\t", index=False)
    concordance.to_csv(args.outdir / "program_score_concordance.tsv", sep="\t", index=False)
    selected.to_csv(args.outdir / "program_selection.tsv", sep="\t", index=False)
    heatmap(bulk_assoc, fraction_assoc, args.outdir / "bulk_metabolite_heatmap.png")
    audit = {
        "inputs": {name: {"filename": path.name, "sha256": sha256(path)}
                   for name, path in inputs.items()},
        "metabolite_columns": column_mapping,
        "programs": [{"module_id": module, "pathway_id": pathway,
                       "label": label} for module, pathway, label in PROGRAMS],
        "fractions": FRACTIONS,
        "matched_fraction_by_pathway": MATCHED_FRACTION,
        "counts": {"baseline_participants": len(baseline),
                   "metabolite_participants": len(metabolites),
                   "bulk_samples": int(mapping.sample_id.nunique()),
                   "bulk_with_metabolites": 151,
                   "atlas_donors": int(atlas.sample_id.nunique()),
                   "atlas_with_metabolites": 19,
                   "bulk_atlas_shared_donors": int(concordance.n.iloc[0]),
                   "bulk_atlas_with_metabolites": int(matched.matched_n.iloc[0]),
                   "bulk_program_tests": len(bulk_assoc),
                   "atlas_program_tests": len(atlas_assoc),
                   "fraction_tests": len(fraction_assoc)},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "methods": {
            "bulk_programs": "Previously computed whole-liver mean standardized log2(1+CPM) scores; not cell-type-specific",
            "atlas_programs": "Previously computed per-cell decoupler AUCell scores averaged per donor and compartment; >=10 cells",
            "bulk_association": "Spearman and rank-residual partial correlation, covariates sex, age, BMI, diabetes; sensitivities add steatosis grade, matched MuSiC fraction, or both",
            "atlas_association": "Donor-level Spearman with sex/steatosis sensitivity and leave-one-donor-out range; n=19",
            "multiplicity": "BH separately over 92 program-metabolite pairs per dataset and 69 fraction-metabolite pairs; four program-TWL tests per dataset",
        },
        "cautions": [
            "The 23 metabolites were selected for %TWL in this cohort, so their %TWL correlations are not independent validation.",
            "Bulk program scores are whole-tissue and do not localize the association to HSCs, LSECs or hepatocytes.",
            "The four programs were reused from a separate ethanol analysis, but ethanol measurements were not used here.",
            "MuSiC fractions are inferred from the same bulk RNA matrix as bulk program scores.",
            "Metabolite measurement time, scale, batch processing and asterisk suffixes have not been confirmed by Bas.",
        ],
    }
    (args.outdir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit["counts"], indent=2))


if __name__ == "__main__":
    main()
