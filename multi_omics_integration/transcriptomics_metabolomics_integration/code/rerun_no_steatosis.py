"""Recalculate five-year liver associations without steatosis adjustment.

The three original analysis scripts must first be rerun into the sibling
``*_rerun`` folders. This script selects their sex/age/BMI/diabetes models
and recomputes secondary models that originally included steatosis only.
Steatosis is not read into any model in this file.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_modules_and_pathways import (
    COVARIATES, GENES, METABOLITES, correlation, fdr, gene_zscores,
    partial_rank, read_bas, read_bulk, two_clusters,
)
from analyze_23_metabolite_cell_links import (
    PROGRAMS, bas_tables, load_atlas_programs,
)


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
ANALYSIS = PROJECT / "analysis/20261009_no_steat"
RESULTS = ANALYSIS / "results"
STAGES = {
    "twl": ANALYSIS / "twl_rerun",
    "met": ANALYSIS / "metabolite_rerun",
    "mod": ANALYSIS / "modules_rerun",
}


def read_stage(stage, name):
    return pd.read_csv(STAGES[stage] / name, sep="\t")


def save(name, table):
    table.to_csv(RESULTS / name, sep="\t", index=False)


def choose(stage, source, target, columns):
    table = read_stage(stage, source)
    absent = set(columns) - set(table)
    if absent:
        raise ValueError(f"Missing columns in {source}: {sorted(absent)}")
    save(target, table[columns].copy())


def joined_bulk():
    baseline, metabolites = read_bas(PROJECT / "export_sets.zip")
    counts = ROOT / "deconvolution iman/data/bulk_module_inputs/liver_counts_music_setC_samples.tsv.gz"
    bulk = read_bulk(counts)
    mapping = pd.read_csv(
        ROOT / "ethanol-metabolites/handoff/inputs/bulk_sample_metadata.tsv",
        sep="\t", dtype={"canonical_subject_id": str},
    )
    mapping = mapping.loc[mapping.tissue.eq("liver"),
                          ["sample_id", "canonical_subject_id"]].rename(
                              columns={"canonical_subject_id": "subject_id"})
    deconv = pd.read_csv(ROOT / "deconvolution iman/data/deconv_koen/liver/cell_proportions/proportions_music_setC.tsv", sep="\t")
    if mapping.sample_id.duplicated().any() or mapping.subject_id.duplicated().any():
        raise ValueError("Nonunique canonical sample map")
    if set(bulk.sample_id) != set(mapping.sample_id) or set(bulk.sample_id) != set(deconv.sample_id):
        raise ValueError("Bulk, map and deconvolution samples differ")
    bulk = bulk.merge(mapping, on="sample_id", validate="one_to_one")
    bulk = bulk.merge(deconv, on="sample_id", validate="one_to_one")
    bulk = bulk.merge(baseline, on="subject_id", how="left", validate="one_to_one")
    bulk = bulk.merge(metabolites, on="subject_id", how="left", validate="one_to_one")
    groups = two_clusters(bulk[GENES], anchor="VIPR1")
    z = gene_zscores(bulk[GENES])
    for module, genes in groups.items():
        bulk[module] = z[genes].mean(axis=1)
    old = read_stage("mod", "bulk_module_twl.tsv").set_index("module")
    for module in ("M1", "M2"):
        if not np.isclose(correlation(bulk, module, "twl")["rho"], old.loc[module, "rho"], atol=1e-12):
            raise ValueError(f"Module score mismatch: {module}")
    return bulk, deconv.columns.drop("sample_id").tolist()


def recompute_bulk(bulk, fractions):
    rows = []
    sensitivity = []
    metabolite_rows = []
    for module in ("M1", "M2"):
        for fraction in fractions:
            rows.append({"module": module, "fraction": fraction,
                         **correlation(bulk, module, fraction),
                         **partial_rank(bulk, module, fraction, COVARIATES)})
        for fraction in ("C02: Hepatic stellate cells", "C00: Hepatocytes"):
            sensitivity.append({"module": module, "fraction": fraction,
                                **partial_rank(bulk, module, "twl", [*COVARIATES, fraction])})
        for metabolite in METABOLITES:
            label = f"met__{metabolite}"
            metabolite_rows.append({"module": module, "metabolite": metabolite,
                                    **correlation(bulk, module, label),
                                    **partial_rank(bulk, module, label, COVARIATES)})
    for name, items, family in (
        ("bulk_module_fractions.tsv", rows, 16),
        ("bulk_module_twl_fraction_sensitivity.tsv", sensitivity, 4),
        ("bulk_module_metabolites.tsv", metabolite_rows, 46),
    ):
        table = pd.DataFrame(items)
        if len(table) != family:
            raise ValueError(f"Unexpected family size for {name}")
        fdr(table, "partial_p", f"partial_q_{family}_tests")
        save(name, table)


def recompute_pathways(bulk):
    scores = pd.read_csv(
        ROOT / "ethanol-metabolites/analysis/broad_programs/tables/bulk_broad_module_scores_by_participant.tsv",
        sep="\t", dtype={"Subject_ID": str},
    )
    scores = scores.loc[scores.tissue.eq("liv")].merge(
        bulk[["sample_id", "subject_id", "twl", "M1", "M2", *COVARIATES,
              *(f"met__{name}" for name in METABOLITES)]],
        on="sample_id", validate="many_to_one",
    )
    if not scores.Subject_ID.eq(scores.subject_id).all() or scores.pathway_id.nunique() != 22:
        raise ValueError("Unexpected pathway scores or patient map")
    twl_rows = []
    metabolite_rows = []
    for pathway_id, subset in scores.groupby("pathway_id", sort=True):
        label = subset.display_label.iloc[0]
        twl_rows.append({"pathway_id": pathway_id, "display_label": label,
                         **correlation(subset, "module_score", "twl"),
                         **{f"adjusted_{k}": v for k, v in partial_rank(
                             subset, "module_score", "twl", COVARIATES).items()},
                         **{f"gene_adjusted_{k}": v for k, v in partial_rank(
                             subset, "module_score", "twl", [*COVARIATES, "M1", "M2"]).items()}})
        for metabolite in METABOLITES:
            metabolite_rows.append({"pathway_id": pathway_id, "display_label": label,
                                    "metabolite": metabolite,
                                    **partial_rank(subset, "module_score", f"met__{metabolite}", COVARIATES),
                                    **{f"outcome_{k}": v for k, v in partial_rank(
                                        subset, "module_score", f"met__{metabolite}",
                                        [*COVARIATES, "twl"]).items()}})
    twl = pd.DataFrame(twl_rows)
    metabolites = pd.DataFrame(metabolite_rows)
    for column in ("p", "adjusted_partial_p", "gene_adjusted_partial_p"):
        fdr(twl, column, column.removesuffix("_p") + "_q_22")
    for column in ("partial_p", "outcome_partial_p"):
        fdr(metabolites, column, column.removesuffix("_p") + "_q_506")
    save("pathway_twl.tsv", twl)
    save("pathway_metabolites.tsv", metabolites)


def recompute_atlas(baseline):
    summary = pd.DataFrame(json.loads((PROJECT / "analysis/20261008_celltypes/archetype_subject_gene.json").read_text()))
    summary["subject_id"] = summary.subject_id.astype(str).str.strip()
    members = read_stage("mod", "cell_module_genes.tsv")
    rows = []
    for module, group in members.groupby("module"):
        cell_type = group.cell_type.iloc[0]
        selected = summary.loc[summary.cell_type.eq(cell_type) & summary.n_nuclei.ge(10)
                               & summary.gene.isin(group.gene)]
        wide = selected.pivot(index="subject_id", columns="gene", values="pseudobulk_cpm")
        if wide.isna().any().any() or set(wide) != set(group.gene):
            raise ValueError(f"Incomplete atlas module {module}")
        scores = gene_zscores(np.log2(1 + wide)).mean(axis=1).rename(module).reset_index()
        scores = scores.merge(baseline[["subject_id", "twl", "sex"]], on="subject_id",
                              how="left", validate="one_to_one")
        rows.append({"module": module, "cell_type": cell_type,
                     **correlation(scores, module, "twl"),
                     **partial_rank(scores, module, "twl", ["sex"])})
    table = pd.DataFrame(rows)
    if len(table) != 14:
        raise ValueError("Expected 14 scored cell-type modules")
    fdr(table, "p", "q_14")
    fdr(table, "partial_p", "sex_adjusted_q_14")
    save("cell_module_twl.tsv", table)

    bas, metabolites, _ = bas_tables(PROJECT / "export_sets.zip")
    atlas = load_atlas_programs(
        ROOT / "ethanol-metabolites/analysis/broad_programs/tables/sc_broad_module_scores_by_participant.tsv",
        PROJECT / "analysis/20261008_celltypes/archetype_subject_gene.json", bas, metabolites,
    )
    program_rows = []
    for module_id, _, label in PROGRAMS:
        subset = atlas.loc[atlas.module_id.eq(module_id)]
        for metabolite in METABOLITES:
            program_rows.append({"program": label, "metabolite": metabolite,
                                 **correlation(subset, "module_score", f"met__{metabolite}"),
                                 **partial_rank(subset, "module_score", f"met__{metabolite}", ["sex"])})
    table = pd.DataFrame(program_rows)
    fdr(table, "p", "q_92")
    fdr(table, "partial_p", "sex_adjusted_q_92")
    save("atlas_program_metabolite.tsv", table)


def main():
    for path in STAGES.values():
        if not (path / "audit.json").is_file():
            raise FileNotFoundError(f"Run original analysis first: {path}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    choose("mod", "bulk_module_twl.tsv", "bulk_module_twl.tsv",
           ["module", "n", "rho", "p", "q_2_modules", "adj_partial_n",
            "adj_partial_rho", "adj_partial_p", "adj_q_2_modules"])
    choose("met", "bulk_program_metabolite.tsv", "bulk_program_metabolite.tsv",
           ["program", "pathway_id", "metabolite", "n", "rho", "p", "q_92_pairs",
            "partial_n", "partial_rho", "partial_p", "partial_q_92_pairs",
            "matched_fraction", "composition_partial_n", "composition_partial_rho",
            "composition_partial_p", "composition_partial_q_92_pairs"])
    choose("met", "bulk_fraction_metabolite.tsv", "bulk_fraction_metabolite.tsv",
           ["population", "metabolite", "n", "rho", "p", "q_69_pairs",
            "partial_n", "partial_rho", "partial_p", "partial_q_69_pairs"])
    choose("met", "program_twl.tsv", "program_twl.tsv",
           ["dataset", "program", "n", "rho", "p", "q_4_programs",
            "partial_n", "partial_rho", "partial_p", "partial_q_4_programs"])
    choose("twl", "bulk_gene_twl.tsv", "bulk_gene_twl.tsv",
           ["gene", "n", "rho", "p", "q_19_genes", "model_n",
            "beta_twl_pp_per_sd", "ci_low", "ci_high", "model_p"])
    choose("twl", "deconv_twl.tsv", "deconv_twl.tsv",
           ["population", "n", "rho", "p", "q_8_populations"])
    choose("twl", "bulk_gene_metabolite.tsv", "bulk_gene_metabolite.tsv",
           ["gene", "metabolite", "n", "rho", "p", "partial_n", "partial_rho",
            "partial_p", "partial_q_all_pairs"])
    bulk, fractions = joined_bulk()
    recompute_bulk(bulk, fractions)
    recompute_pathways(bulk)
    baseline, _ = read_bas(PROJECT / "export_sets.zip")
    recompute_atlas(baseline)
    print(f"Created {len(list(RESULTS.glob('*.tsv')))} no-steatosis result tables")


if __name__ == "__main__":
    main()
