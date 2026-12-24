# Preoperative hepatic and systemic metabolic adaptability signatures inform long-term weight loss after bariatric surgery
This repository contains the code and generated manuscript materials for analyses of preoperative clinical, metabolomic, transcriptomic, metagenomic, and integrative machine-learning signatures associated with weight loss five years after bariatric surgery.
The primary outcome is percentage total weight loss (%TWL), calculated from baseline and five-year weight:

\[
\mathrm{\%TWL} = \frac{\mathrm{baseline\ weight}-\mathrm{follow-up\ weight}}{\mathrm{baseline\ weight}}\times100
\]

## Repository overview
- `omics_analyses/` — stage-specific analyses of baseline characteristics, weight-loss trajectories, tissue transcriptomics, metabolomics, and fecal metagenomics.
- `multi_omics_integration/` — integrative prediction and liver/transcriptome/metabolome analyses.
- `manuscript/` — figures and tables prepared for the manuscript.
- `utils.py` — shared clinical and bariatric cohort-loading functions.

## Analysis workflow
### 1. Cohort and baseline characteristics
The clinical cohort is assembled and filtered in `utils.py`. These notebooks characterize the study population and compare baseline variables with weight-loss outcomes:
- `omics_analyses/01_baseline_characteristics/baseline_characteristics_inclusion.ipynb`
- `omics_analyses/01_baseline_characteristics/table2_cross_surgical.ipynb`
- `omics_analyses/02_curves/curves_twl.ipynb`
The shared helper scripts used by these notebooks are in `omics_analyses/99_utility_scripts/`.

### 2. Tissue transcriptomics
The transcriptomic workflow includes differential expression, pathway enrichment, and tissue-level visualization:
- `omics_analyses/03_transcriptomics/DESEQ_per_tissue.ipynb`
- `omics_analyses/03_transcriptomics/GSEA_reactome.ipynb`
- `omics_analyses/03_transcriptomics/transcriptomics_plots.ipynb`
- `omics_analyses/03_transcriptomics/deseq_scripts/`
The R scripts use tissue-specific RNA-seq count and sample metadata files and support liver, visceral adipose, subcutaneous adipose, and jejunum analyses.

### 3. Metabolomics
The metabolomics analyses cover baseline fasted metabolites, metabolic clusters, and associations with long-term weight loss:
- `omics_analyses/04_metabolomics/baseline_fasted_vs_5y_twl.ipynb`
- `omics_analyses/04_metabolomics/other_timepoints_fasted_vs_twl.ipynb`
The fasted-baseline workflow derives metabolite clusters and evaluates cluster and individual-metabolite associations with %TWL.

### 4. Fecal metagenomics
The metagenomic analyses characterize baseline diversity, taxonomic composition, co-occurrence, and functional annotation:
- `omics_analyses/05_fecal_metagenomics/metagenomics_baseline.ipynb`
- `omics_analyses/05_fecal_metagenomics/co_occurence.ipynb`
- `omics_analyses/05_fecal_metagenomics/ko_search.ipynb`

### 5. Integrative machine learning
The integrative notebooks combine baseline clinical variables and fasted metabolites with liver and visceral-adipose transcriptomic and fecal-metagenomic features:
- `multi_omics_integration/machine_learning/integrative_run.ipynb`
- `multi_omics_integration/machine_learning/selection_treshold_tuning.ipynb`
- `multi_omics_integration/machine_learning/plotting_results.ipynb`
The workflow includes repeated cross-validation, stability selection, permutation testing, and SHAP-based feature interpretation.

### 6. Liver transcriptome–metabolome integration
Additional Python analyses in `multi_omics_integration/transcriptomics_metabolomics_integration/code/` integrate liver bulk and single-nucleus transcriptomic profiles with metabolites and five-year %TWL. This section includes module and pathway analysis, cell-state fractions, gene–metabolite relationships, and manuscript figure rendering.
Entry-point scripts include:
- `analyze_modules_and_pathways.py`
- `analyze_twl_links.py`
- `analyze_cell_states.py`
- `analyze_23_metabolite_cell_links.py`
- `analyze_coexpression_and_atlas_twl.py`
- `render_bas_handoff_figures.py`

## Data availability and privacy
Participant-level clinical, -omics, and microbiome data are not included in this repository. Directories containing raw and interim data are intentionally excluded through `.gitignore`, including `data/raw/` and `data/interim/`.
As a result, notebooks and scripts that call `utils.py` or utility modules require local copies of the BARIA study datasets and matching data layouts. The repository should be executed only in an approved environment with appropriate data-access permissions.
The tracked `manuscript/` directory contains derived tables and publication-ready figures that can be reviewed without the restricted source data.

## Environment
The analyses use a combination of Python, Jupyter, R, and R/Bioconductor.
Main Python dependencies include:
- `pandas`, `numpy`, `scipy`, and `statsmodels`
- `scikit-learn`, `xgboost`, `optuna`, `SHAP`, and `tqdm`
- `matplotlib`, `seaborn`, `statannotations`, and `decoupler`
- `scikit-bio` for metagenomic analyses

Main R dependencies include:
- `DESeq2`, `GEOquery`, `tidyverse`, and `gridExtra`
- `WGCNA`, `lsa`, `clusterProfiler`, and `CorLevelPlot`

Install versions and add environment management files (`environment.yml`, `requirements.txt`, or `renv.lock`) before attempting a fully reproducible rerun. The repository does not currently include a complete locked dependency environment.

## Running the notebooks
Run Python and Jupyter analyses from the repository root or from the notebook directory expected by relative paths. Many notebooks add utility directories to `sys.path` and expect the following excluded data locations:

```text
data/raw/
data/interim/

```
Start Jupyter with:
```bash
jupyter lab
```
The recommended starting point for a general rerun is:
1. `omics_analyses/01_baseline_characteristics/baseline_characteristics_inclusion.ipynb`
2. The domain-specific omics notebooks under `omics_analyses/`
3. `multi_omics_integration/machine_learning/integrative_run.ipynb`
4. `multi_omics_integration/machine_learning/plotting_results.ipynb`
