"""Render the selected 23-metabolite panel without steatosis adjustment."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
TABLE = PROJECT / "analysis/20261009_no_steat/results/bulk_program_metabolite.tsv"
METABOLITES = [
    ("GPE 16:0/18:1", "1-palmitoyl-2-oleoyl-GPE (16:0/18:1)"),
    ("GPE 18:0/18:1", "1-stearoyl-2-oleoyl-GPE (18:0/18:1)"),
    ("GPE 16:0/20:4", "1-palmitoyl-2-arachidonoyl-GPE (16:0/20:4)"),
    ("GPE 16:0/22:6", "1-palmitoyl-2-docosahexaenoyl-GPE (16:0/22:6)"),
    ("GPE 18:0/22:6", "1-stearoyl-2-docosahexaenoyl-GPE (18:0/22:6)"),
    ("3-(4-hydroxyphenyl)lactate", "3-(4-hydroxyphenyl)lactate"),
    ("N-acetylcarnosine", "N-acetylcarnosine"),
]
PROGRAMS = ["TGF-beta signalling", "Matrix organization",
            "Inflammatory response", "Lipotoxic stress"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(TABLE, sep="\t")
    if len(table) != 92 or table.partial_n.min() != 151:
        raise ValueError("Expected 92 complete no-steatosis tests in 151 participants")
    values = np.empty((len(METABOLITES), len(PROGRAMS)))
    qvalues = np.empty_like(values)
    for i, (_, metabolite) in enumerate(METABOLITES):
        for j, program in enumerate(PROGRAMS):
            match = table.loc[table.metabolite.eq(metabolite) & table.program.eq(program)]
            if len(match) != 1:
                raise ValueError(f"Missing program-metabolite pair: {program}, {metabolite}")
            values[i, j] = match.partial_rho.iloc[0]
            qvalues[i, j] = match.partial_q_92_pairs.iloc[0]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    image = ax.imshow(values, cmap="RdBu_r",
                      norm=TwoSlopeNorm(vmin=-.45, vcenter=0, vmax=.45))
    ax.set_xticks(range(4), ("TGF-beta", "Matrix", "Inflammation", "Lipotoxic stress"),
                  rotation=20, ha="right", fontsize=10)
    ax.set_yticks(range(len(METABOLITES)), [label for label, _ in METABOLITES], fontsize=9)
    for i in range(len(METABOLITES)):
        for j in range(4):
            mark = "*" if qvalues[i, j] < .05 else ""
            ax.text(j, i, f"{values[i, j]:+.2f}{mark}", ha="center", va="center",
                    color="white" if abs(values[i, j]) > .28 else "black", fontsize=9)
    fig.suptitle("Selected metabolites and whole-liver programs", y=.97, fontsize=15)
    fig.colorbar(image, ax=ax, shrink=.78, pad=.025,
                 label="Partial rho, sex/age/BMI/diabetes adjusted")
    fig.subplots_adjust(left=.33, right=.89, bottom=.22, top=.87)
    fig.text(.5, .025, "* BH q<0.05 across 92 tests; n=151",
             ha="center", fontsize=9)
    stem = args.output / "F6_metabolite_program_correlations"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
