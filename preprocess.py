import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, chi2, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SELECTED_FEATURES = None

def preprocess_data(df):
    df = df.drop_duplicates()

    # Manual cleanup for rarely used columns
    drop_candidates = ['Id', 'ID', 'Species']
    df = df.drop(columns=[col for col in drop_candidates if col in df.columns], errors='ignore')

    # Binary columns
    binary_cols = ['Diabetes', 'Family History', 'Obesity',
                   'Previous Heart Problems', 'Alcohol Consumption',
                   'Medication Use', 'Heart Attack Risk']
    for col in binary_cols:
        mode_val = df[col].mode()[0]
        df.loc[:, col] = df[col].apply(lambda x: x if x in [0, 1] else mode_val)

    # Remove quotes, commas
    df = df.replace('"', '', regex=True)
    df = df.replace(',', '', regex=True)

    # Strip spaces from object columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()

    # Sex → binary
    df['Sex'] = df['Sex'].str.lower().str.strip()
    df['Sex'] = df['Sex'].replace({'m': 1, 'male': 1, 'f': 0, 'female': 0})
    df['Sex'] = df['Sex'].fillna(df['Sex'].mode()[0])

    # Diet → 0,1,2 (Unhealthy, Average, Healthy)
    diet_mapping = {'UNHEALTHY': 0, 'AVERAGE': 1, 'HEALTHY': 2}
    df['Diet'] = df['Diet'].str.upper().map(diet_mapping)
    df['Diet'] = df['Diet'].fillna(1)  # default to average

    # Blood Pressure → Systolic_BP and Diastolic_BP
    if 'Blood Pressure' in df.columns:
        bp_series = df['Blood Pressure'].astype(str)
        bp_split = bp_series.str.split('/', expand=True)
        systolic_raw = pd.to_numeric(bp_split[0], errors='coerce')
        diastolic_raw = pd.to_numeric(bp_split[1], errors='coerce') if bp_split.shape[1] > 1 else pd.Series(dtype=float)
        df['Systolic_BP'] = systolic_raw.fillna(systolic_raw.mean())
        df['Diastolic_BP'] = diastolic_raw.fillna(diastolic_raw.mean())
        df = df.drop(columns=['Blood Pressure'], errors='ignore')
    else:
        if 'Systolic_BP' not in df.columns:
            df['Systolic_BP'] = np.nan
        if 'Diastolic_BP' not in df.columns:
            df['Diastolic_BP'] = np.nan

    # Numeric columns
    num_cols = ['Age', 'Cholesterol', 'Heart Rate', 'Diabetes', 'Family History',
                'Smoking', 'Obesity', 'Alcohol Consumption', 'Previous Heart Problems',
                'Medication Use', 'Stress Level', 'Sedentary Hours Per Day',
                'Income', 'BMI', 'Triglycerides', 'Physical Activity Days Per Week',
                'Sleep Hours Per Day', 'Sex', 'Diet',
                'Systolic_BP', 'Diastolic_BP']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(r'[^0-9.]', '', regex=True), errors='coerce')
        df[col] = df[col].fillna(df[col].mean())

    # Encode geographic categorical columns instead of dropping
    geo_cols = ['Country', 'Continent', 'Hemisphere']
    for col in geo_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].fillna(df[col].mode()[0])
            le_geo = LabelEncoder()
            df[col] = le_geo.fit_transform(df[col])

    # Encode target
    le = LabelEncoder()
    df['Heart Attack Risk'] = le.fit_transform(df['Heart Attack Risk'])  # 0 = No, 1 = Yes

    y = df['Heart Attack Risk']
    X = df.drop(columns=['Heart Attack Risk', 'Patient ID'], errors='ignore')
    original_X = X.copy()

    # --- Feature engineering pipeline ---
    if not X.empty:
        X = remove_highly_correlated(X, threshold=0.9)
        X = select_chi2(X, y, k=max(1, min(15, X.shape[1])))
        X = select_anova(X, y, k=max(1, min(15, X.shape[1])))
        X = select_rfe(X, y, k=max(1, min(10, X.shape[1])))
        X = select_decision_tree_features(X, y, top_n=max(1, min(8, X.shape[1])))

    if X.shape[1] == 0:
        X = original_X

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    if X.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=42)
        components = pca.fit_transform(X)
        X = X.copy()
        X['PCA1'] = components[:, 0]
        X['PCA2'] = components[:, 1]

    X = align_features(X)

    return X, y


def remove_highly_correlated(X, threshold=0.9):
    if X.shape[1] <= 1:
        return X
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return X.drop(columns=to_drop, errors='ignore')


def select_chi2(X, y, k=10):
    if X.shape[1] <= k:
        return X
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    selector = SelectKBest(score_func=chi2, k=k)
    selector.fit(X_scaled, y)
    selected_cols = X.columns[selector.get_support()]
    return X[selected_cols]


def select_anova(X, y, k=10):
    if X.shape[1] <= k:
        return X
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X, y)
    selected_cols = X.columns[selector.get_support()]
    return X[selected_cols]


def select_rfe(X, y, k=10):
    if X.shape[1] <= k or X.shape[1] == 0:
        return X
    model = LogisticRegression(max_iter=1000, solver='liblinear')
    rfe = RFE(estimator=model, n_features_to_select=k)
    rfe.fit(X, y)
    selected_cols = X.columns[rfe.get_support()]
    return X[selected_cols]


def select_decision_tree_features(X, y, top_n=8):
    if X.empty:
        return X
    tree = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree.fit(X, y)
    importances = pd.Series(tree.feature_importances_, index=X.columns)
    important_cols = importances[importances > importances.mean()].index
    if len(important_cols) == 0:
        important_cols = importances.nlargest(top_n).index
    return X[important_cols]


def align_features(X):
    global SELECTED_FEATURES
    if SELECTED_FEATURES is None:
        SELECTED_FEATURES = list(X.columns)
        return X

    missing_cols = [col for col in SELECTED_FEATURES if col not in X.columns]
    for col in missing_cols:
        X[col] = 0.0

    extra_cols = [col for col in X.columns if col not in SELECTED_FEATURES]
    if extra_cols:
        X = X.drop(columns=extra_cols)

    return X[SELECTED_FEATURES]
