

import os

import pandas as pd
import numpy as np

#surpress warnings
import warnings
warnings.filterwarnings("ignore")

def get_baria_data():

    #get the current working directory
    wd = os.getcwd()

    #set the wd to the location of this file
    os.chdir(os.path.dirname(__file__))

    filepath = 'data/interim/metabolomics/Vmin1_metabolomics_Fasted.csv'

    # Load in the file
    df = pd.read_csv(filepath, index_col=0)
    df.head()
        
    df_baria = pd.read_csv('data/raw/clinical/BARIA_export_20231127.csv', delimiter=';', low_memory=False)
    df_baria.index = pd.to_numeric(df_baria["Participant Id"], errors='coerce')


    df_baria_v6 = pd.read_excel('data/raw/clinical/baria v6.xlsx')
    df_baria_v6.index = pd.to_numeric(df_baria_v6["Participant Id"], errors='coerce')

    df_baria_weight = df_baria_v6['v6_weight_1']

    #set negative values to nan without setting a copy on a slice warning
    df_baria_weight[df_baria_weight < 0] = np.nan

    df_baria_weight = df_baria_weight.dropna()

    kept_idx = np.intersect1d(df_baria.index,df_baria_weight.index)
    df_baria = df_baria.loc[kept_idx]
    df_baria_weight = df_baria_weight.loc[kept_idx]

    df_baria['v6_weight_1'] = df_baria_weight

    df_baria = df_baria[df_baria['type_surgery']== 1]

    nans_per_row = np.sum(df_baria != df_baria, axis=1)
    to_keep = nans_per_row<500

    df_baria = df_baria.loc[to_keep]

    id_names = list(df_baria['Participant Id'])

    new_id_indexes = []
    new_id_names = []
    to_remove = []
    for i,idx in enumerate(id_names):
        try:
            idx = int(idx)
            new_id_names.append(idx)
            new_id_indexes.append(df_baria.index[i])
        except:
            to_remove.append(i)

    df_baria = df_baria.drop(df_baria.index[to_remove])
    df_baria = df_baria.loc[new_id_indexes]
    df_baria.index = new_id_names

    to_keep = df_baria['weight'] == df_baria['weight']
    df_baria = df_baria.loc[to_keep]
    # print(np.sum(to_keep))

    #exlude rows where dmt1 == 1
    to_keep = df_baria['dmt1'] != 1
    df_baria = df_baria.loc[to_keep]

    cols_of_interest = ['weight','v2_weight','v3_weight','v4_weight','v5_weight','v6_weight_1']


    bmi_cols = []
    for col in df_baria.columns:
        if col in cols_of_interest:
                bmi_cols.append(col)

    baria_weight = df_baria[bmi_cols]
    to_keep = baria_weight['v6_weight_1'] == baria_weight['v6_weight_1']

    baria_weight = baria_weight.loc[to_keep]

    to_keep = baria_weight['v6_weight_1'] > 0
    baria_weight = baria_weight.loc[to_keep]

    baria_v6 = df_baria.loc[baria_weight.index]
    baria_height = list(baria_v6['height'])

    baria_bmi = []
    for i in range(len(baria_weight)):
        baria_weight_row = np.asarray(baria_weight.iloc[i,:], dtype=float)
        baria_bmi_row = baria_weight_row/((baria_height[i]/100)**2)

        baria_bmi.append(baria_bmi_row)

    baria_bmi = np.vstack(baria_bmi)

    baria_bmi = pd.DataFrame(baria_bmi, index = baria_weight.index, columns = ['bmi','v2_bmi','v3_bmi','v4_bmi','v5_bmi','v6_bmi'])


    # baria_bmi = get_baria_bmi()
    twl = (baria_bmi.bmi - baria_bmi.v6_bmi)/(baria_bmi.bmi)*100
    df_baria_5y = df_baria.loc[twl.index]
    df_baria_5y['twl'] = twl
    df_baria = df_baria_5y

    n_33 = int(round(len(df_baria)/3))

    # sort df baria by twl column
    df_baria = df_baria.sort_values('twl')
    first_33_idx = list(df_baria.index)[:n_33]
    last_33_idx = list(df_baria.index)[-n_33:]

    # keep the highest and the lowest 33 of the twl values
    df_baria['twl_cat'] = np.nan

    #add a column twl_cat to df with the head and tail values
    df_baria.loc[first_33_idx,'twl_cat'] = 0
    df_baria.loc[last_33_idx,'twl_cat'] = 1

    # sort df baria by twl column
    df_baria = df_baria.sort_values('twl')

    # define twl variable for later use
    twl = df_baria['twl']

    # # keep the highest and the lowest 33 of the twl values
    n_33 = np.round(len(twl)/3).astype(int)

    # #add a column twl_cat to df with the head and tail values
    twl_cat = np.zeros(len(df_baria)) * np.nan
    twl_cat[-n_33:] = 1
    twl_cat[:n_33] = 0
    df_baria['twl_cat'] = twl_cat

    # column renaming (this is to fix typos in the original data and remove _1 suffixes like in v_6_weight_1)
    new_columns_names = list(df_baria.columns)
    for i, col in enumerate(new_columns_names):

    #if a column ends with _1 remove that part
        if col.endswith('_1'):
            new_columns_names[i] = col[:-2]
            col = col[:-2]

        #fixing typo 'trombocytes' to 'thrombocytes'
        if 'trombocytes' in col:
            new_name = col.split('_')

            for j,part in enumerate(new_name):
                if 'trombocytes' in part:
                    new_name[j] = 'thrombocytes'
            new_columns_names[i] = '_'.join(new_name)

    #assign the new column names to df_baria
    df_baria.columns = new_columns_names

    #change dm column values from 1 and 2 to 0 and 1 to have consistent binary encoding
    df_baria['dm'] = df_baria['dm'] - 1

    #remove the columns that are consisting of entirely nan values
    nans_per_col = np.sum(df_baria != df_baria, axis=0)
    to_keep = nans_per_col < len(df_baria)
    df_baria = df_baria.loc[:,to_keep]

    #set values of -99 to -95 to nan
    df_baria = df_baria.replace([-99, -98, -97, -96, -95], np.nan)

    df_baria.loc[df_baria['hba1c'] > 25, 'hba1c'] = (0.0915 * df_baria.loc[df_baria['hba1c'] > 25, 'hba1c']) + 2.15
    df_baria['hba1c'] = (df_baria['hba1c'] - 2.15) * 10.929

    df_baria.loc[df_baria['v6_hba1c'] > 25, 'v6_hba1c'] = (0.0915 * df_baria.loc[df_baria['v6_hba1c'] > 25, 'v6_hba1c']) + 2.15
    df_baria['v6_hba1c'] = (df_baria['v6_hba1c'] - 2.15) * 10.929


    timepoints = ['', 'v6_']

    for timepoint in timepoints:
        #####################################################
        # MAF-5 
        # Formula:
        # MAF-5 = -11.3674
        #          + WC*0.0282
        #          - BMI*0.1761
        #          + WC*BMI*0.0019
        #          + 2.0762 (if diabetes)
        #          + ln(AST)*2.9207
        #          - platelets*0.0059
        wc = df_baria[ timepoint + 'taille']
        bmi = df_baria[ timepoint + 'bmi']
        dm = df_baria['dm']
        platelets = df_baria[ timepoint + 'thrombocytes']
        ast = df_baria[ timepoint + 'asat']

        maf_5 = -11.3674 + wc*0.0282 - bmi*0.1761 + wc*bmi*0.0019 + dm*2.0762 + np.log(ast)*2.9207 - platelets*0.0059

        df_baria[ timepoint + 'maf5'] = maf_5
        
    #calculate absolute maf5 delta (v6_maf5 - maf5)
    df_baria['maf5_delta'] = df_baria['v6_maf5'] - df_baria['maf5']

    #calculate absolute hba1c delta (v6_hba1c - hba1c)
    df_baria['hba1c_delta'] = df_baria['v6_hba1c'] - df_baria['hba1c']

    #calculate change of LDL cholesterol (v6_ldlchol - ldlchol)
    df_baria['ldlchol_delta'] = df_baria['v6_ldlchol'] - df_baria['ldlchol']

    #calculate change of HDL cholesterol (v6_hdlchol - hdlchol)
    df_baria['hdlchol_delta'] = df_baria['v6_hdlchol'] - df_baria['hdlchol']

    #calculate change of triglycerides (v6_triglycerides - triglycerides)
    df_baria['triglycerides_delta'] = df_baria['v6_triglycerides'] - df_baria['triglycerides']

    #calculate the change of cholresterol ratio (v6_cholesterol_hdl_ratio - cholesterol_hdl_ratio)
    cholesterol_hdl_ratio = df_baria['ldlchol'] / df_baria['hdlchol']
    v6_cholesterol_hdl_ratio = df_baria['v6_ldlchol'] / df_baria['v6_hdlchol']
    df_baria['cholesterol_hdl_ratio_delta'] = v6_cholesterol_hdl_ratio - cholesterol_hdl_ratio

    df_baria['tbf_percent_delta'] = df_baria['v6_tbf_percent'] - df_baria['tbf_percent']

    meds = df_baria[['medication_v0_freetext']]
    ppi = []

    for i, row in meds.iterrows():
        med_str = str(row['medication_v0_freetext']).lower()
        
        if med_str != med_str:  # check for nan
            ppi.append(np.nan)
        elif 'ppi' in med_str or 'omeprazol' in med_str or 'pantoprazol' in med_str or 'esomeprazol' in med_str or 'lansoprazol' in med_str or 'dexlansoprazol' in med_str or 'prazol' in med_str:
            ppi.append(1)
        else:
            ppi.append(0)

    df_baria['ppi'] = ppi

    #set the working directory back to the original working directory
    os.chdir(wd)

    return df_baria


def get_baria_data_2y():
    filepath = 'data/interim/metabolomics/Vmin1_metabolomics_Fasted.csv'

    # Load in the file
    df = pd.read_csv(filepath, index_col=0)
    df.head()
        
    
    df_baria = pd.read_csv('data/raw/clinical/BARIA_export_20231127.csv', delimiter=';', low_memory=False)
    df_baria.index = pd.to_numeric(df_baria["Participant Id"], errors='coerce')


    df_baria_v6 = pd.read_excel('data/raw/clinical/baria v6.xlsx')
    df_baria_v6.index = pd.to_numeric(df_baria_v6["Participant Id"], errors='coerce')


    df_baria = df_baria[df_baria['type_surgery']== 1]

    nans_per_row = np.sum(df_baria != df_baria, axis=1)
    to_keep = nans_per_row<500

    df_baria = df_baria.loc[to_keep]

    id_names = list(df_baria['Participant Id'])

    new_id_indexes = []
    new_id_names = []
    to_remove = []
    for i,idx in enumerate(id_names):
        try:
            idx = int(idx)
            new_id_names.append(idx)
            new_id_indexes.append(df_baria.index[i])
        except:
            to_remove.append(i)

    df_baria = df_baria.drop(df_baria.index[to_remove])
    df_baria = df_baria.loc[new_id_indexes]
    df_baria.index = new_id_names

    to_keep = df_baria['weight'] == df_baria['weight']
    df_baria = df_baria.loc[to_keep]

    #exlude rows where dmt1 == 1
    to_keep = df_baria['dmt1'] != 1
    df_baria = df_baria.loc[to_keep]

    cols_of_interest = ['weight','v2_weight','v3_weight','v4_weight','v5_weight']

    bmi_cols = []
    for col in df_baria.columns:
        if col in cols_of_interest:
                bmi_cols.append(col)

    baria_weight = df_baria[bmi_cols]
    to_keep = baria_weight['v5_weight'] == baria_weight['v5_weight']

    baria_weight = baria_weight.loc[to_keep]

    to_keep = baria_weight['v5_weight'] > 0
    baria_weight = baria_weight.loc[to_keep]

    baria_v6 = df_baria.loc[baria_weight.index]
    baria_height = list(baria_v6['height'])

    baria_bmi = []
    for i in range(len(baria_weight)):
        baria_weight_row = np.asarray(baria_weight.iloc[i,:], dtype=float)
        baria_bmi_row = baria_weight_row/((baria_height[i]/100)**2)

        baria_bmi.append(baria_bmi_row)

    baria_bmi = np.vstack(baria_bmi)

    baria_bmi = pd.DataFrame(baria_bmi, index = baria_weight.index, columns = ['bmi','v2_bmi','v3_bmi','v4_bmi','v5_bmi'])


    # baria_bmi = get_baria_bmi()
    twl = (baria_bmi.bmi - baria_bmi.v5_bmi)/(baria_bmi.bmi)*100
    df_baria_5y = df_baria.loc[twl.index]
    df_baria_5y['twl'] = twl
    df_baria = df_baria_5y


    n_33 = int(round(len(df_baria)/3))

    # sort df baria by twl column
    df_baria = df_baria.sort_values('twl')
    first_33_idx = list(df_baria.index)[:n_33]
    last_33_idx = list(df_baria.index)[-n_33:]

    # keep the highest and the lowest 33 of the twl values
    df_baria['twl_cat'] = np.nan

    #add a column twl_cat to df with the head and tail values
    df_baria.loc[first_33_idx,'twl_cat'] = 0
    df_baria.loc[last_33_idx,'twl_cat'] = 1

    # sort df baria by twl column
    df_baria = df_baria.sort_values('twl')

    twl = df_baria['twl']
    # # keep the highest and the lowest 33 of the twl values
    n_33 = np.round(len(twl)/3).astype(int)
    # df_baria = pd.concat([df_baria.head(n_33),df_baria.tail(n_33)])

    # #add a column twl_cat to df with the head and tail values
    twl_cat = np.zeros(len(df_baria)) * np.nan
    twl_cat[-n_33:] = 1
    twl_cat[:n_33] = 0
    df_baria['twl_cat'] = twl_cat

    return df_baria