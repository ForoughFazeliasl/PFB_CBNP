#from mine.CGAN.AGM import AGM
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from sklearn.preprocessing import LabelEncoder
from mine.CGAN.AGM import calibrateAnalyticGaussianMechanism
from scipy.stats import pearsonr, spearmanr
from scipy.stats import chi2_contingency
from scipy.stats import norm
import seaborn as sns
from data_transformation import *




# Assuming `data` is the array you want to modify
def one_hot_last_column(data):
    # Extract the last column
    last_col = data[:, -1].reshape(-1, 1)
    
    # Perform one-hot encoding
    encoder = OneHotEncoder(sparse_output=False)
    last_col_one_hot = encoder.fit_transform(last_col)
    # Replace the last column with the one-hot encoded version
    data=np.hstack((data[:, :-1], last_col_one_hot))
    
    # Define the original dataset
    # Load the dataset
    file_path = '/adult/adult.csv'
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital_status',
        'occupation', 'relationship', 'race', 'sex', 'capital_gain', 'capital_loss',
        'hours_per_week', 'native_country', 'income'
    ]
    adult_data = pd.read_csv(file_path,  names=column_names, na_values="?", skipinitialspace=True)
    # Ensure 'sex' is moved to the last column
    cols = [col for col in adult_data.columns if col != 'sex'] + ['sex']
    adult_data = adult_data[cols]
    
    adult_data = adult_data[adult_data['sex'] != 'sex']  # Remove rows where 'sex' column has the value 'sex'
    
    
    # Remove rows with missing values (NaN) 
    adult_data = adult_data.dropna()
    
    # Convert numeric columns to proper numeric types
    numeric_columns = ['age', 'fnlwgt', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
    adult_data[numeric_columns] = adult_data[numeric_columns].apply(pd.to_numeric, errors='coerce')
    df_orig = adult_data
    ohe, scaler, discrete_cols_dict, cont_cols_list, num_array, cat_array, final_array = get_cont_cat_transform(adult_data)

    df_reconstructed,ohee, scalerr, discrete_columns_ordereddictt, continuous_columns_listt,final_array_transff= get_original_data(data, df_orig,ohe,scaler)
    df_reconstructed=df_reconstructed[column_names]
    
    return df_reconstructed




###################################################################
# Load the dataset and Perturbing marginals

file_path = '/adult/adult.csv'
column_names = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital_status',
    'occupation', 'relationship', 'race', 'sex', 'capital_gain', 'capital_loss',
    'hours_per_week', 'native_country', 'income'
]
adult_data = pd.read_csv(file_path, names=column_names, na_values="?", skipinitialspace=True)
original_adult_data=adult_data.copy()

import pandas as pd
import numpy as np
from mine.CGAN.AGM import calibrateAnalyticGaussianMechanism

def regularize_and_perturb_adult_data(adult_data):
    # Ensure 'sex' is moved to the last column
    cols = [col for col in adult_data.columns if col != 'sex'] + ['sex']
    adult_data = adult_data[cols]

    # Remove rows where 'sex' column has the value 'sex' (header artifacts)
    adult_data = adult_data[adult_data['sex'] != 'sex']

    # Remove rows with missing values (NaN)
    adult_data = adult_data.dropna()

    # Convert numeric columns to proper numeric types
    numeric_columns = ['age', 'fnlwgt', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
    adult_data[numeric_columns] = adult_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

    # Identify categorical columns
    categorical_columns = adult_data.select_dtypes(include=['object']).columns

    # Define column-specific epsilons
    epsilon_map_categorical = {
        'workclass': 50,
        'education': 50,
        'marital_status': 50,
        'occupation': 50,
        'relationship': 50,
        'race': 50,
        'sex': 50,
        'native_country': 50,
        'income': 50
    }

    epsilon_map_numerical = {
        'age': 50,
        'fnlwgt': 50,
        'education_num': 50,
        'capital_gain': 50,
        'capital_loss': 50,
        'hours_per_week': 50
    }

    delta_map_numerical = {
        'age': 0.5,
        'fnlwgt': 0.5,
        'education_num': 0.5,
        'capital_gain': 0.5,
        'capital_loss': 0.5,
        'hours_per_week': 0.5
    }

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # :::::::::::::: Apply Randomized Response for Categorical :::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    def randomized_response(data, epsilon, num_categories):
        prob_correct = np.exp(epsilon) / (np.exp(epsilon) + num_categories - 1)
        noisy_data = []
        for value in data:
            if np.random.rand() < prob_correct:
                noisy_data.append(value)  # Keep original value
            else:
                noisy_data.append(np.random.choice([i for i in range(num_categories) if i != value]))
        return np.array(noisy_data)

    for col in categorical_columns:
        # Replace each categorical column with a random sample based on its original proportions
        proportions = adult_data[col].value_counts(normalize=True)
        randomized_column = np.random.choice(
            proportions.index, 
            size=adult_data.shape[0], 
            p=proportions.values
        )

        # Convert the values to integer labels for randomized response
        unique_values = proportions.index.tolist()
        label_map = {val: idx for idx, val in enumerate(unique_values)}
        inverse_label_map = {idx: val for idx, val in enumerate(unique_values)}
        integer_data = np.array([label_map[val] for val in randomized_column])

        # Apply randomized response
        epsilon = epsilon_map_categorical.get(col, 1.0)
        noisy_data = randomized_response(integer_data, epsilon, len(unique_values))

        # Convert back to original categorical labels
        adult_data[col] = [inverse_label_map[idx] for idx in noisy_data]

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # :::::::::::::: Apply Analytic Gaussian Noise for Numerical Columns ::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    for col in numeric_columns:
        mean = adult_data[col].mean()
        std = adult_data[col].std()
        
        # Calculate the calibrated noise scale
        epsilon = epsilon_map_numerical.get(col, 1.0)
        delta = delta_map_numerical.get(col, 0.5)

        # Calculate Global Sensitivity (GS) using Range or IQR
        range_gs = adult_data[col].max() - adult_data[col].min()
        q1 = adult_data[col].quantile(0.25)
        q3 = adult_data[col].quantile(0.75)
        iqr_gs = q3 - q1
        GS = min(range_gs, iqr_gs)
        sigma = calibrateAnalyticGaussianMechanism(epsilon, delta, GS, tol=1.e-12)

        # Generate noisy data
        noise = np.random.normal(0, sigma, size=adult_data.shape[0])

        # Add noise to the original distribution
        adult_data[col] = np.random.normal(mean, std, size=adult_data.shape[0]) + noise

    return adult_data


#############################################################################################

def estimate_correlation_matrix(original_adult_data):
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Handle Numeric Columns :::::::::::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    numeric_columns = ['age', 'fnlwgt', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
    original_adult_data[numeric_columns] = original_adult_data[numeric_columns].apply(pd.to_numeric, errors='coerce')
    original_adult_data[numeric_columns] = original_adult_data[numeric_columns].fillna(0)

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Handle Ordinal Variables :::::::::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    education_mapping = {
        'Preschool': 1, '1st-4th': 2, '5th-6th': 3, '7th-8th': 4, '9th': 5,
        '10th': 6, '11th': 7, '12th': 8, 'HS-grad': 9, 'Some-college': 10,
        'Assoc-acdm': 11, 'Assoc-voc': 12, 'Bachelors': 13, 'Prof-school': 14,
        'Masters': 15, 'Doctorate': 16
    }
    original_adult_data['education'] = original_adult_data['education'].map(education_mapping).fillna(0).astype(int)
    original_adult_data['income'] = original_adult_data['income'].map({'<=50K': 0, '>50K': 1})

    # Keep ordinal columns separately
    ordinal_columns = ['education', 'income']

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Encode Nominal Variables :::::::::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    categorical_columns = original_adult_data.select_dtypes(include=['object']).columns.tolist()

    encoder = LabelEncoder()
    for col in categorical_columns:
        original_adult_data[col] = encoder.fit_transform(original_adult_data[col])

    # Add ordinal columns to categorical columns
    categorical_columns += ordinal_columns

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Estimate Correlation Matrix ::::::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    corr_matrix = pd.DataFrame(index=original_adult_data.columns, columns=original_adult_data.columns)

    for col1 in original_adult_data.columns:
        for col2 in original_adult_data.columns:
            if col1 in numeric_columns and col2 in numeric_columns:
                # Continuous vs Continuous → Pearson Correlation
                valid_idx = ~original_adult_data[col1].isna() & ~original_adult_data[col2].isna()
                if valid_idx.sum() > 1:
                    corr_matrix.loc[col1, col2] = pearsonr(
                        original_adult_data.loc[valid_idx, col1], 
                        original_adult_data.loc[valid_idx, col2]
                    )[0]
                else:
                    corr_matrix.loc[col1, col2] = np.nan
            
            elif col1 in categorical_columns and col2 in categorical_columns:
                if col1 in ordinal_columns or col2 in ordinal_columns:
                    # Ordinal vs Ordinal → Spearman Rank Correlation
                    valid_idx = ~original_adult_data[col1].isna() & ~original_adult_data[col2].isna()
                    if valid_idx.sum() > 1:
                        corr_matrix.loc[col1, col2] = spearmanr(
                            original_adult_data.loc[valid_idx, col1], 
                            original_adult_data.loc[valid_idx, col2]
                        )[0]
                else:
                    # Nominal vs Nominal → Spearman Rank Correlation
                    valid_idx = ~original_adult_data[col1].isna() & ~original_adult_data[col2].isna()
                    if valid_idx.sum() > 1:
                        corr_matrix.loc[col1, col2] = spearmanr(
                            original_adult_data.loc[valid_idx, col1], 
                            original_adult_data.loc[valid_idx, col2]
                        )[0]
            
            elif col1 in numeric_columns and col2 in categorical_columns:
                # Mixed (Continuous vs Categorical) → Spearman Rank Correlation
                valid_idx = ~original_adult_data[col1].isna() & ~original_adult_data[col2].isna()
                if valid_idx.sum() > 1:
                    corr_matrix.loc[col1, col2] = spearmanr(
                        original_adult_data.loc[valid_idx, col1], 
                        original_adult_data.loc[valid_idx, col2]
                    )[0]

            elif col1 in categorical_columns and col2 in numeric_columns:
                # Mixed (Categorical vs Continuous) → Spearman Rank Correlation
                valid_idx = ~original_adult_data[col1].isna() & ~original_adult_data[col2].isna()
                if valid_idx.sum() > 1:
                    corr_matrix.loc[col1, col2] = spearmanr(
                        original_adult_data.loc[valid_idx, col1], 
                        original_adult_data.loc[valid_idx, col2]
                    )[0]

    # Convert to numeric for display
    corr_matrix = corr_matrix.astype(float)

    return corr_matrix

########################################################################

import pandas as pd
import numpy as np
from scipy.stats import norm

def sample_from_gaussian_copula(perturbed_data, corr_matrix, n_samples=100):
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # :::::::::::::: Step 1: Generate Latent Gaussian Samples ::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    R_hat = corr_matrix.to_numpy()
    Z = np.random.multivariate_normal(np.zeros(R_hat.shape[0]), R_hat, size=n_samples)

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # :::::::::::::: Step 2: Initialize DataFrame for Samples ::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    generated_samples = pd.DataFrame(columns=perturbed_data.columns)

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # :::::::::::::: Step 3: Transform Continuous Columns ::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    numeric_columns = perturbed_data.select_dtypes(include=['float', 'int']).columns
    for i, col in enumerate(numeric_columns):
        # Convert Z scores to uniform
        U = norm.cdf(Z[:, i])
        
        # Use the perturbed marginals
        sorted_vals = np.sort(perturbed_data[col].values)
        indices = (U * (len(sorted_vals) - 1)).astype(int)
        generated_samples[col] = sorted_vals[indices]

    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # :::::::::::::: Step 4: Transform Categorical Columns :::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    categorical_columns = perturbed_data.select_dtypes(include=['object']).columns
    offset = len(numeric_columns)
    for j, col in enumerate(categorical_columns):
        U = norm.cdf(Z[:, offset + j])  # Convert Z scores to uniform
        
        # Get perturbed proportions
        proportions = perturbed_data[col].value_counts(normalize=True).sort_index()
        thresholds = np.cumsum(proportions.values)
        categories = proportions.index.tolist()

        # Map each sample to a category
        samples = []
        for u in U:
            for k, threshold in enumerate(thresholds):
                if u <= threshold:
                    samples.append(categories[k])
                    break
        
        generated_samples[col] = samples

    return generated_samples

##################################################################################################

def custom_one_hot_encoding_with_protected(df):
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Define Categorical Structure :::::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    discrete_columns = {
        "workclass": 7, 
        "education": 16, 
        "marital_status": 7, 
        "occupation": 14, 
        "relationship": 6, 
        "race": 5, 
        "native_country": 41, 
        "income": 2, 
        "sex": 2  # Treat 'sex' as protected
    }
    categorical_columns = list(discrete_columns.keys())
    
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: One-Hot Encoding for Categorical :::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    categories = {
        "workclass": ['Federal-gov', 'Local-gov', 'Private', 'Self-emp-inc',
                      'Self-emp-not-inc', 'State-gov', 'Without-pay'],
        "education": ['10th', '11th', '12th', '1st-4th', '5th-6th', '7th-8th', '9th',
                      'Assoc-acdm', 'Assoc-voc', 'Bachelors', 'Doctorate', 'HS-grad',
                      'Masters', 'Preschool', 'Prof-school', 'Some-college'],
        "marital_status": ['Divorced', 'Married-AF-spouse', 'Married-civ-spouse',
                           'Married-spouse-absent', 'Never-married', 'Separated', 'Widowed'],
        "occupation": ['Adm-clerical', 'Armed-Forces', 'Craft-repair', 'Exec-managerial',
                       'Farming-fishing', 'Handlers-cleaners', 'Machine-op-inspct',
                       'Other-service', 'Priv-house-serv', 'Prof-specialty',
                       'Protective-serv', 'Sales', 'Tech-support', 'Transport-moving'],
        "relationship": ['Husband', 'Not-in-family', 'Other-relative', 'Own-child',
                         'Unmarried', 'Wife'],
        "race": ['Amer-Indian-Eskimo', 'Asian-Pac-Islander', 'Black', 'Other', 'White'],
        "native_country": ['Cambodia', 'Canada', 'China', 'Columbia', 'Cuba',
                           'Dominican-Republic', 'Ecuador', 'El-Salvador', 'England',
                           'France', 'Germany', 'Greece', 'Guatemala', 'Haiti',
                           'Holand-Netherlands', 'Honduras', 'Hong', 'Hungary', 'India',
                           'Iran', 'Ireland', 'Italy', 'Jamaica', 'Japan', 'Laos', 'Mexico',
                           'Nicaragua', 'Outlying-US(Guam-USVI-etc)', 'Peru', 'Philippines',
                           'Poland', 'Portugal', 'Puerto-Rico', 'Scotland', 'South', 'Taiwan',
                           'Thailand', 'Trinadad&Tobago', 'United-States', 'Vietnam',
                           'Yugoslavia'],
        "income": ['<=50K', '>50K'],
        "sex": ['Female', 'Male']  # Protected attribute
    }
    
    # Prepare the final output DataFrame
    one_hot_df = pd.DataFrame()

    # Encode each discrete column
    for col, category_list in categories.items():
        # Create a zero matrix for the one-hot encoded vectors
        one_hot_matrix = np.zeros((df.shape[0], len(category_list)), dtype=int)
        
        # Set the correct positions to 1
        for i, category in enumerate(category_list):
            one_hot_matrix[df[col] == category, i] = 1
        
        # Add to the final DataFrame
        one_hot_column_names = [f"{col}_{cat}" for cat in category_list]
        one_hot_df = pd.concat([one_hot_df, pd.DataFrame(one_hot_matrix, columns=one_hot_column_names)], axis=1)
    
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Quantile Scaling for Continuous ::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    df_int = df.select_dtypes(['float', 'integer']).values
    continuous_columns_list = list(df.select_dtypes(['float', 'integer']).columns)
    scaler = QuantileTransformer(n_quantiles=2000, output_distribution='uniform')
    
    if df_int.shape[1] > 0:  # Ensure there are numerical columns to transform
        df_int = scaler.fit_transform(df_int)
        df_int = 2 * df_int - 1  # Scale to [-1, 1]
    
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # ::::::::::::::::::: Handle Protected Attribute :::::::::::::::::::::
    # :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
    # Extract the 'sex' column as the protected attribute
    num_protected_label = discrete_columns['sex']
    protected_one_hot = one_hot_df.iloc[:, -num_protected_label:].values
    protected_indices = np.argmax(protected_one_hot, axis=1).reshape(-1, 1)
    
    # Remove the protected attribute from the final array
    final_array = np.hstack([df_int, one_hot_df.iloc[:, :-num_protected_label].values, protected_indices])
    
    # Check the final shape
    #assert final_array.shape[1] == 6 + 100, f"Expected 6 continuous + 100 binary, got {final_array.shape[1]}"
    
    return final_array

