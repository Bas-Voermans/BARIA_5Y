import numpy as np
import pandas as pd
import sys
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests
from scipy.cluster.hierarchy import linkage, fcluster


#This should be the location where you have stored the codebase on your computer
import metagenomics


def get_baseline_metagenomics(df_baria):

    filepath = '../../data/raw/fecal_metagenomics/timepoints/metaphlan_baseline.csv'

    # Load in the file
    df = pd.read_csv(filepath, index_col=0)

    df.index = df.index.astype(str)
    df_baria.index = df_baria.index.astype(str)

    #drop the nans in the twl_cat column of df_baseline
    df_baria = df_baria[~df_baria['twl_cat'].isna()]

    # #get the intesersecting indices
    kept_idx = np.intersect1d(df_baria.index,df.index)


    # #remove duplicate indexes from df
    df = df.loc[~df.index.duplicated(keep='first')]
    df = df.loc[kept_idx]


    # df = metagenomics.utils.transform_spurious_species(df)
    df = metagenomics.utils.remove_all_zero_species(df)

    # #sort the columns by the sum of their values in descending order
    # df = df.loc[:, df.sum(axis=0).sort_values(ascending=False).index]

    df = metagenomics.utils.sparsity_selection(df, 0.1)

    df_original = df.copy()

    pvals_mwu = []
    pvals_spearman = []
    for col in df.columns:

        cur_col = df[col]
        twl = df_baria.loc[cur_col.index, 'twl']
        
        rho, pval = stats.spearmanr(cur_col, twl)
        pvals_spearman.append(pval)
        # print(f"Cluster {cluster}: Spearman correlation with twl: rho={rho:.4f}, p-value={pval:.4f}")


        twl_cat = df_baria.loc[cur_col.index, 'twl_cat']

        pos_samples = cur_col[twl_cat == 1]
        neg_samples = cur_col[twl_cat == 0]

        stat, pval = stats.mannwhitneyu(pos_samples, neg_samples)
        pvals_mwu.append(pval)
        # print(f"Cluster {cluster}: Mann-Whitney U test between twl_cat groups: U={stat:.4f}, p-value={pval:.4f}")

    df_pval_metagenomics = pd.DataFrame({
        'Spearman_pval': pvals_spearman,
        'MWU_pval': pvals_mwu
    }, index=df.columns)

    #add bh corrected version of the pvals to the results_df
    df_pval_metagenomics['Spearman_pval_BH'] = multipletests(df_pval_metagenomics['Spearman_pval'], method='fdr_bh')[1]
    df_pval_metagenomics['MWU_pval_BH'] = multipletests(df_pval_metagenomics['MWU_pval'], method='fdr_bh')[1]



    # stabilize the variance of the df by using standard scaling (z-score normalization) across the rows (samples)
    scaler = StandardScaler()
    df = pd.DataFrame(scaler.fit_transform(df), index=df.index, columns=df.columns)


    elbow_point = 10

    Z = linkage(df.T, method='ward')

    # Optionally, assign cluster labels (e.g., 5 clusters)
    cluster_labels = fcluster(Z, t=elbow_point, criterion='maxclust')
    clusters = pd.Series(cluster_labels, index=df.columns, name='Cluster')


    pvals_mwu = []
    pvals_spearman = []
    no_members = []


    for cluster in clusters.unique():
        members = clusters[clusters == cluster].index
        no_members.append(len(members))

        cluster_mean_signals = df[members].mean(axis=1)
        twl = df_baria.loc[cluster_mean_signals.index, 'twl']

        rho, pval = stats.spearmanr(cluster_mean_signals, twl)
        pvals_spearman.append(pval)
        # print(f"Cluster {cluster}: Spearman correlation with twl: rho={rho:.4f}, p-value={pval:.4f}")


        twl_cat = df_baria.loc[cluster_mean_signals.index, 'twl_cat']

        pos_samples = cluster_mean_signals[twl_cat == 1]
        neg_samples = cluster_mean_signals[twl_cat == 0]

        stat, pval = stats.mannwhitneyu(pos_samples, neg_samples)
        pvals_mwu.append(pval)
        # print(f"Cluster {cluster}: Mann-Whitney U test between twl_cat groups: U={stat:.4f}, p-value={pval:.4f}")

    results_df = pd.DataFrame({
        'Cluster': clusters.unique(),
        'No_Members': no_members,
        'Spearman_pval': pvals_spearman,
        'MWU_pval': pvals_mwu
    })

    #add bh corrected version of the pvals to the results_df
    results_df['Spearman_pval_BH'] = multipletests(results_df['Spearman_pval'], method='fdr_bh')[1]
    results_df['MWU_pval_BH'] = multipletests(results_df['MWU_pval'], method='fdr_bh')[1]


    #print the rows that are significant for either spearman or mwu
    significant_results = results_df[(results_df['Spearman_pval'] < 0.05) | (results_df['MWU_pval'] < 0.05)]

    print(f"Elbow Point: {elbow_point}")
    print("Significant clusters (BH corrected p < 0.05):")
    print(significant_results)

    significant_members = []

    for cluster in significant_results['Cluster']:
        members = clusters[clusters == cluster].index
        significant_members.extend(members)

    return df_original, df_pval_metagenomics, significant_members, results_df