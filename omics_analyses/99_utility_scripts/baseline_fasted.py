# %%
import numpy as np
import pandas as pd

import statsmodels.api as sm
import scipy.stats as stats
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.optimize import curve_fit
from scipy.spatial.distance import euclidean
from statannotations.Annotator import Annotator

# %%
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.cluster.hierarchy import inconsistent
import sys
sys.path.append('../../')
import utils


#
def get_baseline_metabolites_fasted(df_baria, permute=False):

    filepath = '../../data/interim/metabolomics/Vmin1_metabolomics_Fasted.csv'

    # Load in the file
    df = pd.read_csv(filepath, index_col=0)
    df.head()

    # %%
    df_tax = pd.read_csv('../../data/interim/metabolomics/Vmin1_tax_Fasted.csv', index_col=0)

    # filter out all the metabolites that have nan in the KEGG column
    df_tax = df_tax.dropna(subset=['INCHIKEY'])

    df = df.loc[:,df_tax['CHEMICAL_NAME']]

    #sort the columns in alphabetical order
    df = df.reindex(sorted(df.columns), axis=1)

    #get the intesersecting indices
    kept_idx = np.intersect1d(df_baria.index,df.index)
    df_baria = df_baria.loc[kept_idx]


    # #remove duplicate indexes from df
    df = df.loc[~df.index.duplicated(keep='first')]
    df = df.loc[kept_idx]

    # %%
    df_original = df.copy()

    #standardize the metabolomics data using z-score
    df = (df - df.mean())/df.std()

    #set the values greater than 10 standard deviations to nan
    df[df.abs() > 10] = np.nan

    df = (df - df.mean())/df.std()

    elbow_point = 10


    #perform hierarchical clustering on the metabolomics data to identify clusters of metabolites

    # Transpose df so that metabolites are clustered (columns as features)
    # Use only the metabolite columns (exclude 'twl_cat' and 'twl' if present)
    metabolite_cols = [col for col in df.columns if col not in ['twl_cat', 'twl']]
    df_metabolites = df[metabolite_cols].transpose()

    # Fill missing values with the mean of each metabolite
    df_metabolites_filled = df_metabolites.fillna(0)

    # Perform hierarchical clustering (Ward's method)
    # Increase the number of clusters by lowering the distance threshold (t)
    Z = linkage(df_metabolites_filled, method='ward')
    # Optionally, assign cluster labels (e.g., 5 clusters)
    cluster_labels = fcluster(Z, t=elbow_point, criterion='maxclust')
    metabolite_clusters = pd.Series(cluster_labels, index=df_metabolites_filled.index, name='Cluster')

    # Find the distance threshold that yields the desired number of clusters (elbow_point)
    # This is the minimum distance at which the number of clusters drops to elbow_point

    # Get the distances at which clusters are merged
    merge_distances = Z[:, 2]
    # Sort in ascending order
    sorted_distances = np.sort(merge_distances)
    # The threshold is the distance just before the number of clusters drops below elbow_point
    if elbow_point <= len(sorted_distances):
        threshold = sorted_distances[-elbow_point]
    else:
        threshold = sorted_distances[0]

    #find the mean of each cluster
    mean_clusters = df_metabolites_filled.groupby(metabolite_clusters).mean()


    # %%
    # Spearman correlation between mean of each cluster and twl
    cluster_spearman_results = []

    for cluster_id, mean_profile in mean_clusters.iterrows():
        # For each sample, get the mean value of metabolites in this cluster
        cluster_metabolites = metabolite_clusters[metabolite_clusters == cluster_id].index
        sample_means = df[cluster_metabolites].mean(axis=1)
        # Align with twl (drop NaNs in either)
        valid_mask = sample_means.notna() & df_baria['twl'].notna()
        
        #SPEARMAN RHO CORRELATION
        if valid_mask.sum() > 1:
            corr, pval = stats.spearmanr(sample_means[valid_mask], df_baria['twl'][valid_mask])
        else:
            corr, pval = np.nan, np.nan
        cluster_spearman_results.append({'Cluster': cluster_id, 'Spearman_rho': corr, 'pval': pval})

        #MWU
        pos_samples = df_baria['twl_cat'] == 0
        neg_samples = df_baria['twl_cat'] == 1

        cur_pos_samples = sample_means[pos_samples].dropna()
        cur_neg_samples = sample_means[neg_samples].dropna()

        if len(cur_pos_samples) > 0 and len(cur_neg_samples) > 0:
            # Perform Mann-Whitney U test
            mwu_stat, mwu_pval = stats.mannwhitneyu(cur_pos_samples, cur_neg_samples, alternative='two-sided')
            cluster_spearman_results[-1]['Mann_Whitney_U_stat'] = mwu_stat
            cluster_spearman_results[-1]['Mann_Whitney_U_pval'] = mwu_pval
        
        #add the number of metabolites in the cluster
        cluster_spearman_results[-1]['Num_Metabolites'] = len(cluster_metabolites)


    #add a BH correction to the p-values
    pvals = [result['pval'] for result in cluster_spearman_results]
    _, corrected_pvals, _, _ = multipletests(pvals, method='fdr_bh')
    for i, result in enumerate(cluster_spearman_results):
        result['corrected_pval'] = corrected_pvals[i]   

        # Adjust Mann-Whitney U p-values for multiple testing (FDR)
        mwu_pvals = [result.get('Mann_Whitney_U_pval', np.nan) for result in cluster_spearman_results]
        _, mwu_pvals_adj, _, _ = multipletests(mwu_pvals, method='fdr_bh')
        for i, result in enumerate(cluster_spearman_results):
            result['Mann_Whitney_U_pval_adj'] = mwu_pvals_adj[i]

    cluster_mwu_df = pd.DataFrame(cluster_spearman_results)

    # print(cluster_mwu_df['pval'])
    # print(cluster_mwu_df['Mann_Whitney_U_pval'])

    # get a list of the metabolites in the significant clusters

    significant_clusters = cluster_mwu_df[
        (cluster_mwu_df['corrected_pval'] < 0.1) | 
        (cluster_mwu_df['Mann_Whitney_U_pval_adj'] < 0.1)
    ]['Cluster'].unique()

    # print(f"Significant clusters: {significant_clusters}")
    
    if len(significant_clusters) == 0:
        print("No significant clusters found. Returning empty DataFrame.")
        return df_original, pd.DataFrame(), mean_clusters, []


    # Get the metabolites in the significant clusters
    significant_metabolites = []
    for cluster_id in significant_clusters:
        metabolites_in_cluster = metabolite_clusters[metabolite_clusters == cluster_id].index
        significant_metabolites.extend(metabolites_in_cluster)

    # Remove duplicates
    significant_metabolites = list(set(significant_metabolites))

    # df = df.loc[:, significant_metabolites]

    df = df_original.loc[:, significant_metabolites]

    #add twl column to out_list
    columns = df.columns
    df['twl_cat'] = df_baria['twl_cat']
    pos_samples = df[df['twl_cat'] == 1]
    neg_samples = df[df['twl_cat'] == 0]

    pvals = []

    for metabolite in columns:
        
        #add a nanmask for the metabolite
        metabolite_mask = df[metabolite] == df[metabolite]

        #remove nans from the metabolite
        cur_pos_samples = df.loc[metabolite_mask & (df['twl_cat'] == 0),metabolite]
        cur_neg_samples = df.loc[metabolite_mask & (df['twl_cat'] == 1),metabolite]

        # get MWU coefficient and p-value of genus with twl
        corr, p = stats.mannwhitneyu(cur_pos_samples, cur_neg_samples)
        
        # if p < 0.05:
        #     print(f"{metabolite}: {corr:.3f} (p={p:.3f})")
        pvals.append(p)

    #fill nans in pvals to 1
    pvals = np.asarray(pvals)
    pvals[np.isnan(pvals)] = 1

    #correct for multiple testing
    # Use q-value correction instead of Benjamini-Hochberg (fdr_bh)
    reject, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')


    df_pval = pd.DataFrame([pvals,pvals_corrected], columns=columns, index=['pval','p_adj']).transpose()


    df['twl'] = df_baria['twl']

    pvals = []
    corrs = []

    for metabolite in columns:
        cur_samples = df.dropna(subset=[metabolite])
        n = len(cur_samples)

        corr, p = stats.spearmanr(cur_samples[metabolite], cur_samples['twl'])
        # if p < 0.05:
        #     print(f"correlation: {metabolite}: {corr:.3f} (p={p:.3f})")
        pvals.append(p)
        corrs.append(corr)

    #fill nans in pvals to 1
    pvals = np.asarray(pvals)
    pvals[np.isnan(pvals)] = 1

    p_corrected_bh = multipletests(pvals, alpha=0.05, method='fdr_bh')[1]

    # df_pval_corr = pd.DataFrame([pvals,p_corrected_bh,corrs], columns=columns, index=['pval_corr','p_adj_corr','corr']).transpose()

    df_pval['pval_corr'] = pvals
    df_pval['p_adj_corr'] = p_corrected_bh
    df_pval['corr'] = corrs


    return df_original, df_pval, mean_clusters, significant_metabolites