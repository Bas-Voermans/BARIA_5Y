# %%
import os

import numpy as np
import pandas as pd
import sys
import os
# %%
rnaseq_folder = '../../data/raw/transcriptomics/'

# %%
sample_data = pd.read_csv(rnaseq_folder + 'BARIA.RNAseq.1205.metaV6.220605.sam_data.csv', index_col=0)


# %%
tissues = ['vFat', 'Liver', 'sFat', 'Jejunum']

# %%
def get_tissue_samples(df_baria, df, tissue='Liver', sample_data=sample_data):
    #load the rnaseq data
    rna_seq_data = pd.read_csv(rnaseq_folder + f'RNASeq.V6.ps.{tissue}.norm.csv', index_col=0)

    tissue_sample_data = sample_data[sample_data['Tissue'] == tissue]
    tissue_sample_data = tissue_sample_data.copy()

    #get the overlapping samples between the clinical data and the rnaseq data
    overlapping_samples = list(set(tissue_sample_data.index).intersection(rna_seq_data.columns))
    

    tissue_sample_data = tissue_sample_data.loc[overlapping_samples]
    rna_seq_data = rna_seq_data.loc[:,overlapping_samples]

    # print(tissue, len(tissue_sample_data))

    #reset the index of the tissue sample data
    tissue_sample_data['rna_seq_id'] = tissue_sample_data.index
    tissue_sample_data.index = tissue_sample_data['Subject_ID']

    #get the overlapping samples between the clinical data and the rnaseq sample data
    overlapping_samples = list(set(tissue_sample_data.index).intersection(df_baria.index))
    tissue_sample_data = tissue_sample_data.loc[overlapping_samples]
    cur_df_baria = df_baria.loc[overlapping_samples]

    #add the twl cat column to the data
    tissue_sample_data['twl_cat'] = cur_df_baria['twl_cat']
    tissue_sample_data['twl'] = cur_df_baria['twl']
    tissue_sample_data['sex'] = cur_df_baria['sex']
    tissue_sample_data['age'] = cur_df_baria['Age']
    tissue_sample_data['bmi'] = cur_df_baria['bmi']

    #encode that batch column as integers
    tissue_sample_data['Batch'] = tissue_sample_data['Batch'].astype('category').cat.codes

    #load the rnaseq data
    rna_seq_data = pd.read_csv(rnaseq_folder + f'RNASeq.V6.ps.{tissue}.norm.csv', index_col=0)

    # index the rna seq data by the sample ids
    rna_seq_data = rna_seq_data.loc[:,tissue_sample_data['rna_seq_id']]

    #rename the columns to the raw sample ids
    rna_seq_data.columns = tissue_sample_data.index

    #save the data
    tissue_sample_data.to_csv(f'tmp/twl_rnaseq_{tissue.lower()}_sample_data.csv')

    #save the data without the index
    rna_seq_data.to_csv(f'tmp/twl_rnaseq_{tissue.lower()}.csv')

def get_tissue_data(df_baria, df, tissue='Liver', sample_data=sample_data):

    get_tissue_samples(df_baria, df, tissue=tissue, sample_data=sample_data)

    rscript_path = f'subscripts/DESEQ_WGCNA_{tissue.lower()}.R >/dev/null 2>&1'
    # rscript_path = f'subscripts/DESEQ_WGCNA_{tissue.lower()}.R'
    
    #run the R script using bash command
    os.system(f'Rscript {rscript_path}')
    
    df_rna_seq_results = pd.read_csv(f'tmp/DESEQ2_results_twl_continuous_{tissue.lower()}.csv', index_col=0)


    module_gene_mapping = pd.read_csv(f'tmp/module_gene_mapping_{tissue.lower()}.csv', index_col = 'Gene')

    module_eigenes = pd.read_csv(f'tmp/module_eigengenes_{tissue.lower()}.csv', index_col = 'Sample_ID')

    df_pval = df_rna_seq_results.iloc[:, :6]
    df = df_rna_seq_results.iloc[:, 6:].T

    return df, df_pval, module_gene_mapping, module_eigenes