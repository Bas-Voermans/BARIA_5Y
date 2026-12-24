import pandas as pd
import numpy as np
import os
import sys

import copy
from scipy import stats

def get_baseline_characteristics(permute=False):
    timepoint = 'inclusion'

    sys.path.append('../')
    import utils

    df_baria = utils.get_baria_data()

    if permute:
        # np.random.seed(42)

        print("PERMUTING TWL AND TWL_CAT")

        df_baria['twl_original'] = df_baria['twl'].values
        df_baria['twl_cat_original'] = df_baria['twl_cat'].values

        permutation = np.random.permutation(len(df_baria))
        df_baria['twl'] = df_baria['twl'].iloc[permutation].values
        df_baria['twl_cat'] = df_baria['twl_cat'].iloc[permutation].values

    #change sex to 0,1
    df_baria['sex'] -= 1

    # set all nans in steatosis_grade to 'missing'
    df_baria['steatosis_grade'] = df_baria['steatosis_grade'].fillna('missing')

    #change dyslipidemia to 0,1
    df_baria['dyslipidemia_v0'] *= -1
    df_baria['dyslipidemia_v0'] += 2

    #change hypertension to 0,1
    df_baria['hypertension'] *= -1
    df_baria['hypertension'] += 2

    df_baria['dm'] *= -1
    df_baria['dm'] += 1

    cols = [
            'sex',
            'Age',
            'dm',
            'bmi',
            'weight',
            'taille',
            'hypertension', 
            'dyslipidemia_v0',
            'sysbp', 
            'diabp', 
            'totchol',
            'ldlchol',
            'hdlchol',
            'asat',
            'alat',
            'triglycerides',
            'creatinine',
            'ferritin',
            'hba1c',
            'crp',
            'glucose',
            'TBW_percent',
            'tbf_percent',
                'fibrosis_stage',
                'steatosis_grade',
            ]

    plot_names_cols = {
        'sex': 'sex (=female)',
        'Age': 'age (years)',
        'dm': 'T2DM',
        'bmi': 'BMI',
        'weight': 'weight (kg)',
        'taille': 'waist circumference (cm)',
        'hypertension': 'hypertension',
        'dyslipidemia_v0': 'dyslipidemia',
        'sysbp': 'systolic blood pressure',
        'diabp': 'diastolic blood pressure',
        'totchol': 'total cholesterol',
        'ldlchol': 'LDL cholesterol',
        'hdlchol': 'HDL cholesterol',
        'triglycerides': 'triglycerides',
        'creatinine': 'creatinine',
        'ferritin': 'ferritin',
        'vitaminb12': 'vitamin B12',
        'hba1c': 'HbA1c',
        'crp': 'CRP',
        'glucose': 'glucose',
        'TBW_percent': 'total body water (%)',
        'ECW_percent': 'extracellular water (%)',
        'ICW_percent': 'intracellular water (%)',
        'tbf_percent': 'total body fat (%)',
        'ffm_percent': 'fat-free mass (%)',
        'ECW_ICW': 'ECW/ICW ratio',
        'tbf_ffm': 'total body fat/FFM ratio',
        'fibrosis_stage': 'fibrosis stage',
        'steatosis_grade': 'steatosis grade',
        'alat': 'ALT',
        'asat': 'AST',
    }

    cat_cols = ['sex','hypertension','dm','dyslipidemia_v0']
    multiclass_cols = [
        'fibrosis_stage', 
        'steatosis_grade'
        ]

    # cast df_baria to float
    for col in cols:
        df_baria[col] = pd.to_numeric(df_baria[col], errors='coerce')

    cols_twl = copy.deepcopy(cols)
    cols_twl.extend(['twl','twl_cat'])
    if permute:
        cols_twl.extend(['twl_original','twl_cat_original'])


    #add a column for the sum of tbf percent and ffm percent
    df_baria['tbf_ffm'] = df_baria['tbf_percent'] + df_baria['ffm_percent']


    to_keep = (df_baria['tbf_ffm'] > 90) & (df_baria['tbf_ffm'] < 110)
    df_baria.loc[~to_keep, ['tbf_percent','ffm_percent','tbf_ffm']] = np.nan




    df_baria = df_baria[cols_twl]

    #cast all columns to float, if not possible, cast to string
    for col in df_baria.columns:
        try:
            df_baria[col] = df_baria[col].astype(float)
        except ValueError:
            df_baria[col] = df_baria[col].astype(str)




    # Define realistic physiological ranges for each variable
    physiological_ranges = {
        'sysbp': (90, 200),  # mmHg
        'diabp': (60, 150),  # mmHg
        'totchol': (3.0, 15.0),  # mmol/l
        'ldlchol': (1.0, 10.0),  # mmol/l
        'hdlchol': (0.8, 5),  # mmol/l
        'asat': (10, 1000),  # U/l
        'alat': (10, 1000),  # U/l
        'triglycerides': (0.5, 6.0),  # mmol/l
        'creatinine': (50, 150),  # umol/l
        'ferritin': (15, 1000),  # ug/l
        'hba1c': (20, 100),  # mmol/mol
        'crp': (0.1, 50),  # mg/l
        'glucose': (3.5, 20),  # mmol/l
        'TBW_percent': (10, 70),  # %
    }

    # Apply the ranges to the DataFrame
    for col, (lower, upper) in physiological_ranges.items():
        if col in df_baria.columns:
            df_baria.loc[(df_baria[col] < lower) | (df_baria[col] > upper), col] = np.nan

    for col in df_baria.columns:
        if col in cat_cols:
            df_baria[col] = df_baria[col].astype('category')
        elif col in multiclass_cols:
            df_baria[col] = df_baria[col].astype('category')
        else:
            locs = df_baria[col] < -70
            df_baria.loc[locs, col] = np.nan


    pvals = []
    stats_list = []
    test_type = []

    for col in cols:
        cur_col = df_baria[col]
        
        #cast to float
        # cur_col = np.asarray(pd.to_numeric(cur_col, errors='coerce'))
        cur_twl = np.asarray(df_baria['twl'])

        nanmask = cur_col != cur_col
        
        cur_col = cur_col[~nanmask]
        cur_twl = cur_twl[~nanmask]
        
        if col in cat_cols:
            
            classes = np.unique(cur_col)
            samples_per_class = []
            for c in classes:
                to_keep = cur_col == c

                class_samples = cur_twl[to_keep]
                samples_per_class.append(class_samples)
            
            pos_samples = samples_per_class[1]
            neg_samples = samples_per_class[0]
            
            stat, p = stats.mannwhitneyu(pos_samples, neg_samples, alternative='two-sided')
            pvals.append(p)
            stats_list.append(stat)
            test_type.append('binary')

        elif col in multiclass_cols:
            
            classes = np.unique(cur_col)

            samples_per_class = []
            for c in classes:
                to_keep = cur_col == c

                class_samples = cur_twl[to_keep]
                samples_per_class.append(class_samples)
            
            stat, p = stats.kruskal(*samples_per_class)
            pvals.append(p)
            stats_list.append(stat)
            test_type.append('multiclass')
        else:
            stat, p  = stats.spearmanr(cur_col, cur_twl)

            pvals.append(p)
            stats_list.append(stat)
            test_type.append('correlation')

        
    #join the results in a dataframe
    df_results = pd.DataFrame({
        'col': cols,
        'pval': pvals,
        'stat': stats_list,
        'test_type': test_type
    })

    # adjust the p-values using the Benjamini-Hochberg method
    from statsmodels.stats.multitest import multipletests
    _, pvals_adj, _, _ = multipletests(df_results['pval'], method='fdr_bh')
    df_results['pval_adj'] = pvals_adj


    return df_baria, df_results