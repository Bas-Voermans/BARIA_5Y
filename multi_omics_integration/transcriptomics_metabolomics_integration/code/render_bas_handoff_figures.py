"""Render BARIA five-year liver figures from saved summaries and source counts.

Produces paired 300-dpi PNG and vector PDF files. The bulk scatterplot
reconstructs module scores exactly as in analyze_modules_and_pathways.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from analyze_modules_and_pathways import gene_zscores, read_bas, read_bulk


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
ANALYSIS = PROJECT / "analysis"
RED = "#A33343"
BLUE = "#35678C"


def save_pair(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(output / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def atlas_dotplot(output: Path) -> None:
    source = ANALYSIS / "20261008_celltypes"
    table = pd.DataFrame(json.loads((source / "archetype_summary.json").read_text()))
    genes = json.loads((source / "archetype_gene_cluster.json").read_text())["ordered_genes"]
    cell_types = json.loads((source / "archetype_row_cluster.json").read_text())["ordered_cell_types"]
    if len(genes) != 19 or len(cell_types) != 16 or len(table) != 19 * 16:
        raise ValueError("Unexpected atlas dotplot coverage")
    table["z"] = table.groupby("gene")["median_log1p_pseudobulk_cpm"].transform(
        lambda values: (values - values.mean()) / values.std(ddof=0))
    x = table.gene.map({gene: index for index, gene in enumerate(genes)})
    y = table.cell_type.map({cell: index for index, cell in enumerate(cell_types)})
    fig, ax = plt.subplots(figsize=(12.4, 8.0))
    dots = ax.scatter(x, y, s=15 + 270 * table.median_fraction_detected,
                      c=table.z, cmap="RdBu_r", vmin=-2, vmax=2,
                      edgecolors="0.35", linewidths=.25)
    ax.set_xticks(range(len(genes)), genes, rotation=55, ha="right", fontsize=9)
    ax.set_yticks(range(len(cell_types)), cell_types, fontsize=8.5)
    ax.set_xlim(-.7, len(genes) - .3)
    ax.set_ylim(len(cell_types) - .3, -.7)
    ax.grid(color="0.9", linewidth=.5)
    ax.set_axisbelow(True)
    fig.suptitle("Nineteen liver genes across r5 atlas archetypes", y=.99, fontsize=15)
    fig.colorbar(dots, ax=ax, shrink=.75, pad=.02,
                 label="Within-gene z-score of donor-median log1p pseudobulk CPM")
    for fraction in (.1, .5, .9):
        ax.scatter([], [], s=15 + 270 * fraction, facecolors="white",
                   edgecolors="0.35", label=f"{fraction:.0%} detected")
    fig.legend(title="Median donor-level detection", loc="upper center",
               bbox_to_anchor=(.5, .955), ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.245, right=.89, bottom=.16, top=.855)
    save_pair(fig, output, "F1_atlas_19gene_dotplot")


def bulk_coexpression(output: Path) -> None:
    source = ANALYSIS / "20261009_modules"
    members = pd.read_csv(source / "bulk_module_genes.tsv", sep="\t")
    genes = members.loc[members.module.eq("M1"), "gene"].tolist() + \
        members.loc[members.module.eq("M2"), "gene"].tolist()
    pairs = pd.read_csv(ANALYSIS / "20261009_coexpr_twl/bulk_coexpression.tsv", sep="\t")
    pairs = pairs.loc[pairs.cohort.eq("all296")]
    matrix = pd.DataFrame(np.eye(19), index=genes, columns=genes)
    for row in pairs.itertuples(index=False):
        matrix.loc[row.gene_a, row.gene_b] = row.rho
        matrix.loc[row.gene_b, row.gene_a] = row.rho
    if len(pairs) != 171 or matrix.isna().any().any():
        raise ValueError("Incomplete 19-gene correlation matrix")
    fig, ax = plt.subplots(figsize=(8.3, 7.4))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(19), genes, rotation=90, fontsize=9)
    ax.set_yticks(range(19), genes, fontsize=9)
    ax.axvline(7.5, color="black", lw=1)
    ax.axhline(7.5, color="black", lw=1)
    fig.suptitle("Bulk liver gene co-expression (296 samples)", y=.99, fontsize=15)
    ax.text(3.5, -1.2, "M1", ha="center", color=RED, weight="bold")
    ax.text(13, -1.2, "M2", ha="center", color=BLUE, weight="bold")
    fig.colorbar(image, ax=ax, shrink=.8, pad=.02, label="Spearman rho")
    fig.subplots_adjust(left=.18, right=.88, bottom=.19, top=.87)
    save_pair(fig, output, "F2_bulk_19gene_coexpression")


def linked_module_scores() -> pd.DataFrame:
    counts = ROOT / "deconvolution iman/data/bulk_module_inputs/liver_counts_music_setC_samples.tsv.gz"
    mapping_path = ROOT / "ethanol-metabolites/handoff/inputs/bulk_sample_metadata.tsv"
    members = pd.read_csv(ANALYSIS / "20261009_modules/bulk_module_genes.tsv", sep="\t")
    bulk = read_bulk(counts)
    standardized = gene_zscores(bulk[members.gene.tolist()])
    for module in ("M1", "M2"):
        genes = members.loc[members.module.eq(module), "gene"].tolist()
        bulk[module] = standardized[genes].mean(axis=1)
    mapping = pd.read_csv(mapping_path, sep="\t", dtype={"canonical_subject_id": str})
    mapping = mapping.loc[mapping.tissue.eq("liver"),
                          ["sample_id", "canonical_subject_id"]].rename(
                              columns={"canonical_subject_id": "subject_id"})
    baseline, _ = read_bas(PROJECT / "export_sets.zip")
    linked = bulk.merge(mapping, on="sample_id", validate="one_to_one")
    linked = linked.merge(baseline[["subject_id", "twl"]], on="subject_id",
                          how="left", validate="one_to_one")
    linked = linked.loc[linked.twl.notna(), ["M1", "M2", "twl"]]
    if len(linked) != 160:
        raise ValueError("Expected 160 linked bulk samples")
    expected = pd.read_csv(ANALYSIS / "20261009_modules/bulk_module_twl.tsv",
                           sep="\t").set_index("module")
    for module in ("M1", "M2"):
        if not np.isclose(linked[module].corr(linked.twl, method="spearman"),
                          expected.loc[module, "rho"], atol=1e-12):
            raise ValueError(f"{module} correlation differs from saved result")
    return linked


def module_twl(output: Path) -> None:
    linked = linked_module_scores()
    outcomes = pd.read_csv(ANALYSIS / "20261009_modules/bulk_module_twl.tsv",
                           sep="\t").set_index("module")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True,
                             constrained_layout=True)
    for ax, module, color in zip(axes, ("M1", "M2"), (RED, BLUE)):
        x = linked[module].to_numpy()
        y = linked.twl.to_numpy()
        ax.scatter(x, y, s=21, alpha=.63, color=color, edgecolors="none")
        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 100)
        ax.plot(grid, slope * grid + intercept, color=color, lw=2)
        ax.set_title(f"{module}: {8 if module == 'M1' else 11} genes", fontsize=14,
                     color=color, weight="bold")
        ax.set_xlabel("Mean gene z-score")
        ax.text(.03, .05, f"Spearman rho {outcomes.loc[module, 'rho']:+.2f}\n"
                          f"BH q={outcomes.loc[module, 'q_2_modules']:.2g}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=10,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        ax.grid(color=".87", lw=.6)
    axes[0].set_ylabel("Five-year %TWL")
    fig.suptitle("Baseline bulk gene modules and five-year weight loss (n=160)",
                 fontsize=15)
    save_pair(fig, output, "F3_modules_five_year_TWL")


def pathway_profile(output: Path) -> None:
    chosen = ["Collagen formation", "Extracellular-matrix organization",
              "TGF-beta signalling", "TNF-alpha / NF-kB signalling",
              "Oxidative phosphorylation", "Fatty-acid metabolism",
              "Xenobiotic metabolism", "Peroxisome"]
    table = pd.read_csv(ANALYSIS / "20261009_modules/pathway_screen.tsv", sep="\t")
    matrix = np.empty((len(chosen), 2))
    qvalues = np.empty_like(matrix)
    for i, label in enumerate(chosen):
        for j, module in enumerate(("M1", "M2")):
            rows = table.loc[table.display_label.eq(label) & table.axis.eq(module)]
            if len(rows) != 1 or rows.iloc[0].n != 296:
                raise ValueError(f"Missing pathway association: {label} {module}")
            matrix[i, j] = rows.iloc[0].rho
            qvalues[i, j] = rows.iloc[0].q_family
    fig, ax = plt.subplots(figsize=(8.1, 5.9))
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-.75, vcenter=0, vmax=.75))
    ax.set_xticks((0, 1), ("M1", "M2"), fontsize=12)
    ax.set_yticks(range(len(chosen)), chosen, fontsize=10)
    for i in range(len(chosen)):
        for j in range(2):
            mark = "*" if qvalues[i, j] < .05 else ""
            ax.text(j, i, f"{matrix[i, j]:+.2f}{mark}", ha="center", va="center",
                    color="white" if abs(matrix[i, j]) > .4 else "black", fontsize=10)
    fig.suptitle("Pathway expression and bulk gene modules", y=.97, fontsize=15)
    fig.colorbar(image, ax=ax, shrink=.78, pad=.025, label="Spearman rho")
    fig.subplots_adjust(left=.49, right=.88, bottom=.19, top=.87)
    fig.text(.5, .035, "* BH q<0.05 across 44 module-pathway tests; n=296",
             ha="center", fontsize=9)
    save_pair(fig, output, "F4_module_pathway_correlations")


def deconvolution_twl(output: Path) -> None:
    table = pd.read_csv(ANALYSIS / "20261009_twl_links/deconv_twl.tsv", sep="\t")
    table = table.sort_values("rho")
    labels = table.population.str.replace(r"^C\d+: ", "", regex=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    y = np.arange(len(table))
    ax.axvline(0, color=".35", lw=1)
    ax.scatter(table.rho, y, s=56, color="#56656F")
    ax.set_yticks(y, labels, fontsize=10)
    ax.set_xlim(-.28, .24)
    ax.set_xlabel("Spearman rho with five-year %TWL")
    fig.suptitle("MuSiC-inferred fractions and five-year weight loss (n=160)",
                 y=.97, fontsize=14)
    ax.grid(axis="x", color=".87", lw=.6)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.34, right=.97, bottom=.19, top=.86)
    fig.text(.5, .025, "No association has BH q<0.05 across eight fractions",
             ha="center", fontsize=9)
    save_pair(fig, output, "F5_inferred_fractions_TWL")


def metabolites(output: Path) -> None:
    selected = [
        ("GPE 16:0/18:1", "1-palmitoyl-2-oleoyl-GPE (16:0/18:1)"),
        ("GPE 18:0/18:1", "1-stearoyl-2-oleoyl-GPE (18:0/18:1)"),
        ("GPE 16:0/20:4", "1-palmitoyl-2-arachidonoyl-GPE (16:0/20:4)"),
        ("GPE 16:0/22:6", "1-palmitoyl-2-docosahexaenoyl-GPE (16:0/22:6)"),
        ("GPE 18:0/22:6", "1-stearoyl-2-docosahexaenoyl-GPE (18:0/22:6)"),
        ("3-(4-hydroxyphenyl)lactate", "3-(4-hydroxyphenyl)lactate"),
        ("N-acetylcarnosine", "N-acetylcarnosine"),
    ]
    programs = ["TGF-beta signalling", "Matrix organization",
                "Inflammatory response", "Lipotoxic stress"]
    table = pd.read_csv(ANALYSIS / "20261009_no_steat/results/bulk_program_metabolite.tsv",
                        sep="\t")
    matrix = np.empty((len(selected), len(programs)))
    qvalues = np.empty_like(matrix)
    for i, (_, metabolite) in enumerate(selected):
        for j, program in enumerate(programs):
            rows = table.loc[table.metabolite.eq(metabolite) & table.program.eq(program)]
            if len(rows) != 1:
                raise ValueError(f"Missing metabolite-program pair: {metabolite} {program}")
            matrix[i, j] = rows.iloc[0].partial_rho
            qvalues[i, j] = rows.iloc[0].partial_q_92_pairs
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-.45, vcenter=0, vmax=.45))
    ax.set_xticks(range(4), ("TGF-beta", "Matrix", "Inflammation", "Lipotoxic stress"),
                  rotation=20, ha="right", fontsize=10)
    ax.set_yticks(range(len(selected)), [label for label, _ in selected], fontsize=9)
    for i in range(len(selected)):
        for j in range(4):
            mark = "*" if qvalues[i, j] < .05 else ""
            ax.text(j, i, f"{matrix[i, j]:+.2f}{mark}", ha="center", va="center",
                    color="white" if abs(matrix[i, j]) > .28 else "black", fontsize=9)
    fig.suptitle("Selected metabolites and whole-liver programs", y=.97, fontsize=15)
    fig.colorbar(image, ax=ax, shrink=.78, pad=.025,
                 label="Partial rho, sex/age/BMI/diabetes adjusted")
    fig.subplots_adjust(left=.33, right=.89, bottom=.22, top=.87)
    fig.text(.5, .025, "* BH q<0.05 across 92 tests; n=151",
             ha="center", fontsize=9)
    save_pair(fig, output, "F6_metabolite_program_correlations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    atlas_dotplot(args.output)
    bulk_coexpression(args.output)
    module_twl(args.output)
    pathway_profile(args.output)
    deconvolution_twl(args.output)
    metabolites(args.output)


if __name__ == "__main__":
    main()
