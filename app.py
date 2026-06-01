import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════
st.set_page_config(
    page_title="Healthcare Fraud Detection",
    page_icon="🏥",
    layout="wide"
)

# ══════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════
st.title("🏥 Healthcare Provider Fraud Detection")
st.markdown("**Predicting potentially fraudulent insurance providers using Machine Learning**")
st.markdown("---")

# ══════════════════════════════════════════
# SIDEBAR — FILE UPLOAD
# ══════════════════════════════════════════
st.sidebar.title(" Upload Your Data Files")
st.sidebar.markdown("Upload all 7 dataset files below")

train_bene_file = st.sidebar.file_uploader("Train Beneficiary CSV",    type="csv", key="tb")
train_inp_file  = st.sidebar.file_uploader("Train Inpatient CSV",      type="csv", key="ti")
train_out_file  = st.sidebar.file_uploader("Train Outpatient CSV",     type="csv", key="to")
train_lbl_file  = st.sidebar.file_uploader("Train Labels CSV",         type="csv", key="tl")
test_bene_file  = st.sidebar.file_uploader("Test Beneficiary CSV",     type="csv", key="tsb")
test_inp_file   = st.sidebar.file_uploader("Test Inpatient CSV",       type="csv", key="tsi")
test_out_file   = st.sidebar.file_uploader("Test Outpatient CSV",      type="csv", key="tso")

# ══════════════════════════════════════════
# CHECK ALL FILES UPLOADED
# ══════════════════════════════════════════
all_uploaded = all([
    train_bene_file, train_inp_file, train_out_file, train_lbl_file,
    test_bene_file,  test_inp_file,  test_out_file
])

if not all_uploaded:
    st.info(" Please upload all 7 CSV files in the sidebar to get started.")
    st.stop()

# ══════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════
@st.cache_data
def load_and_process(tb, ti, to, tl, tsb, tsi, tso):

    # Load
    train_bene = pd.read_csv(tb)
    train_inp  = pd.read_csv(ti)
    train_out  = pd.read_csv(to)
    train_lbl  = pd.read_csv(tl)
    test_bene  = pd.read_csv(tsb)
    test_inp   = pd.read_csv(tsi)
    test_out   = pd.read_csv(tso)

    # Merge train
    train_claims = pd.concat([train_inp, train_out], ignore_index=True)
    train_data   = pd.merge(train_claims, train_bene, on='BeneID', how='left')
    train_data   = pd.merge(train_data,   train_lbl,  on='Provider', how='left')

    # Merge test
    test_claims  = pd.concat([test_inp, test_out], ignore_index=True)
    test_data    = pd.merge(test_claims, test_bene, on='BeneID', how='left')

    # Parse dates — train
    date_cols = ['DOB','DOD','ClaimStartDt','ClaimEndDt','AdmissionDt','DischargeDt']
    for col in date_cols:
        if col in train_data.columns:
            train_data[col] = pd.to_datetime(train_data[col], errors='coerce')
        if col in test_data.columns:
            test_data[col]  = pd.to_datetime(test_data[col],  errors='coerce')

    # Encode target
    train_data['PotentialFraud'] = train_data['PotentialFraud'].map({'Yes': 1, 'No': 0})

    # Chronic conditions — train
    chronic_cols = [
        'ChronicCond_Alzheimer','ChronicCond_Heartfailure','ChronicCond_KidneyDisease',
        'ChronicCond_Cancer','ChronicCond_ObstrPulmonary','ChronicCond_Depression',
        'ChronicCond_Diabetes','ChronicCond_IschemicHeart','ChronicCond_Osteoporasis',
        'ChronicCond_rheumatoidarthritis','ChronicCond_stroke'
    ]
    for col in chronic_cols:
        train_data[col] = (train_data[col] == 1).astype(int)
        test_data[col]  = (test_data[col]  == 1).astype(int)

    # New columns — train
    train_data['Length_of_Stay']  = (train_data['DischargeDt'] - train_data['AdmissionDt']).dt.days.fillna(0)
    train_data['Claim_Duration']  = (train_data['ClaimEndDt']  - train_data['ClaimStartDt']).dt.days.fillna(0)
    train_data['Age']             = ((train_data['ClaimStartDt'] - train_data['DOB']).dt.days / 365).fillna(0)
    train_data['Is_Dead']         = train_data['DOD'].notnull().astype(int)
    train_data['Chronic_Score']   = train_data[chronic_cols].sum(axis=1)
    train_data['RenalDisease']    = (train_data['RenalDiseaseIndicator'] == 'Y').astype(int)

    # New columns — test
    test_data['Length_of_Stay']   = (test_data['DischargeDt'] - test_data['AdmissionDt']).dt.days.fillna(0)
    test_data['Claim_Duration']   = (test_data['ClaimEndDt']  - test_data['ClaimStartDt']).dt.days.fillna(0)
    test_data['Age']              = ((test_data['ClaimStartDt'] - test_data['DOB']).dt.days / 365).fillna(0)
    test_data['Is_Dead']          = test_data['DOD'].notnull().astype(int)
    test_data['Chronic_Score']    = test_data[chronic_cols].sum(axis=1)
    test_data['RenalDisease']     = (test_data['RenalDiseaseIndicator'] == 'Y').astype(int)

    # Feature engineering — train
    grp = train_data.groupby('Provider')
    train_features = pd.DataFrame()
    train_features['Provider']            = grp['Provider'].first()
    train_features['Total_Claims']        = grp['ClaimID'].count()
    train_features['Unique_Patients']     = grp['BeneID'].nunique()
    train_features['Claims_per_Patient']  = train_features['Total_Claims'] / (train_features['Unique_Patients'] + 1)
    train_features['Avg_Reimbursement']   = grp['InscClaimAmtReimbursed'].mean()
    train_features['Total_Reimbursement'] = grp['InscClaimAmtReimbursed'].sum()
    train_features['Max_Reimbursement']   = grp['InscClaimAmtReimbursed'].max()
    train_features['Avg_Deductible']      = grp['DeductibleAmtPaid'].mean()
    train_features['Avg_Length_of_Stay']  = grp['Length_of_Stay'].mean()
    train_features['Max_Length_of_Stay']  = grp['Length_of_Stay'].max()
    train_features['Avg_Claim_Duration']  = grp['Claim_Duration'].mean()
    train_features['Avg_Patient_Age']     = grp['Age'].mean()
    train_features['Dead_Patient_Rate']   = grp['Is_Dead'].mean()
    train_features['Unique_Attending']    = grp['AttendingPhysician'].nunique()
    train_features['Unique_Operating']    = grp['OperatingPhysician'].nunique()
    train_features['Avg_Chronic_Score']   = grp['Chronic_Score'].mean()
    train_features['Renal_Disease_Rate']  = grp['RenalDisease'].mean()
    train_features['IPAnnualReimb_Avg']   = grp['IPAnnualReimbursementAmt'].mean()
    train_features['OPAnnualReimb_Avg']   = grp['OPAnnualReimbursementAmt'].mean()
    train_features = train_features.reset_index(drop=True).fillna(0)

    # Attach labels
    provider_labels = train_data[['Provider','PotentialFraud']].drop_duplicates()
    train_features  = pd.merge(train_features, provider_labels, on='Provider', how='left')

    # Feature engineering — test
    grp_test = test_data.groupby('Provider')
    test_features = pd.DataFrame()
    test_features['Provider']            = grp_test['Provider'].first()
    test_features['Total_Claims']        = grp_test['ClaimID'].count()
    test_features['Unique_Patients']     = grp_test['BeneID'].nunique()
    test_features['Claims_per_Patient']  = test_features['Total_Claims'] / (test_features['Unique_Patients'] + 1)
    test_features['Avg_Reimbursement']   = grp_test['InscClaimAmtReimbursed'].mean()
    test_features['Total_Reimbursement'] = grp_test['InscClaimAmtReimbursed'].sum()
    test_features['Max_Reimbursement']   = grp_test['InscClaimAmtReimbursed'].max()
    test_features['Avg_Deductible']      = grp_test['DeductibleAmtPaid'].mean()
    test_features['Avg_Length_of_Stay']  = grp_test['Length_of_Stay'].mean()
    test_features['Max_Length_of_Stay']  = grp_test['Length_of_Stay'].max()
    test_features['Avg_Claim_Duration']  = grp_test['Claim_Duration'].mean()
    test_features['Avg_Patient_Age']     = grp_test['Age'].mean()
    test_features['Dead_Patient_Rate']   = grp_test['Is_Dead'].mean()
    test_features['Unique_Attending']    = grp_test['AttendingPhysician'].nunique()
    test_features['Unique_Operating']    = grp_test['OperatingPhysician'].nunique()
    test_features['Avg_Chronic_Score']   = grp_test['Chronic_Score'].mean()
    test_features['Renal_Disease_Rate']  = grp_test['RenalDisease'].mean()
    test_features['IPAnnualReimb_Avg']   = grp_test['IPAnnualReimbursementAmt'].mean()
    test_features['OPAnnualReimb_Avg']   = grp_test['OPAnnualReimbursementAmt'].mean()
    test_features = test_features.reset_index(drop=True).fillna(0)

    return train_data, test_data, train_features, test_features

# Load with spinner
with st.spinner("Loading and processing data... please wait"):
    train_data, test_data, train_features, test_features = load_and_process(
        train_bene_file, train_inp_file, train_out_file, train_lbl_file,
        test_bene_file,  test_inp_file,  test_out_file
    )

st.success(" Data loaded and processed successfully!")

# ══════════════════════════════════════════
# TABS
# ══════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    " EDA",
    "Feature Engineering",
    " Model Results",
    " Predictions",
    " Recommendations"
])

# ══════════════════════════════════════════
# TAB 1 — EDA
# ══════════════════════════════════════════
with tab1:
    st.header("Exploratory Data Analysis")
    st.markdown("Understanding what makes a fraudulent provider different")
    st.markdown("---")

    # EDA 1 — Fraud Distribution
    st.subheader("1. Fraud vs Non-Fraud Providers")
    provider_level = train_data[['Provider','PotentialFraud']].drop_duplicates()
    fraud_counts   = provider_level['PotentialFraud'].value_counts()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Providers",    len(provider_level))
    col2.metric("Fraud Providers",    fraud_counts[1])
    col3.metric("Non-Fraud Providers",fraud_counts[0])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        fraud_counts,
        labels=['No Fraud','Fraud'],
        autopct='%1.1f%%',
        colors=['steelblue','tomato'],
        startangle=90,
        explode=(0, 0.05),
        shadow=True
    )
    ax.set_title('Fraud vs Non-Fraud Providers', fontweight='bold')
    st.pyplot(fig)
    plt.close()
    st.info(" Only 9.4% of providers are fraudulent — this is called class imbalance. We use SMOTE to fix this during modelling.")

    st.markdown("---")

    # EDA 2 — Reimbursement
    st.subheader("2. Average Claim Reimbursement")
    avg_reimb = train_data.groupby('PotentialFraud')['InscClaimAmtReimbursed'].mean()

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(['No Fraud','Fraud'], avg_reimb.values, color=['steelblue','tomato'], width=0.4, edgecolor='black')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 10, f'${height:.0f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_title('Average Claim Reimbursement: Fraud vs Non-Fraud', fontweight='bold')
    ax.set_ylabel('Average Amount ($)')
    st.pyplot(fig)
    plt.close()
    st.info(" Fraud providers bill nearly DOUBLE — $1389 vs $755. They inflate claim amounts systematically.")

    st.markdown("---")

    # EDA 3 — Length of Stay
    st.subheader("3. Length of Stay (Inpatient Only)")
    train_data['Length_of_Stay'] = (train_data['DischargeDt'] - train_data['AdmissionDt']).dt.days.fillna(0)
    inpatient_only = train_data[train_data['Length_of_Stay'] > 0]
    no_fraud_stay  = inpatient_only[inpatient_only['PotentialFraud'] == 0]['Length_of_Stay']
    fraud_stay     = inpatient_only[inpatient_only['PotentialFraud'] == 1]['Length_of_Stay']

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(
        [no_fraud_stay, fraud_stay],
        labels=['No Fraud','Fraud'],
        patch_artist=True,
        boxprops=dict(facecolor='steelblue', alpha=0.7),
        medianprops=dict(color='red', linewidth=2)
    )
    ax.set_title('Length of Stay: Fraud vs Non-Fraud', fontweight='bold')
    ax.set_ylabel('Number of Days')
    st.pyplot(fig)
    plt.close()
    st.info(f" Avg Stay — No Fraud: {no_fraud_stay.mean():.1f} days | Fraud: {fraud_stay.mean():.1f} days. Fraud providers keep patients longer to inflate billing.")

    st.markdown("---")

    # EDA 4 — Claims per Provider
    st.subheader("4. Claims per Provider Distribution")
    claims_per_provider = train_data.groupby('Provider')['ClaimID'].count().reset_index()
    claims_per_provider.columns = ['Provider','Claim_Count']
    claims_per_provider = pd.merge(claims_per_provider, provider_level, on='Provider', how='left')

    no_fraud_claims = claims_per_provider[claims_per_provider['PotentialFraud'] == 0]['Claim_Count']
    fraud_claims    = claims_per_provider[claims_per_provider['PotentialFraud'] == 1]['Claim_Count']

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(no_fraud_claims, bins=40, color='steelblue', alpha=0.7, label='No Fraud')
    ax.hist(fraud_claims,    bins=40, color='tomato',    alpha=0.7, label='Fraud')
    ax.set_title('Claims per Provider Distribution', fontweight='bold')
    ax.set_xlabel('Number of Claims')
    ax.set_ylabel('Number of Providers')
    ax.legend()
    st.pyplot(fig)
    plt.close()
    st.info(f" Avg Claims — No Fraud: {no_fraud_claims.mean():.0f} | Fraud: {fraud_claims.mean():.0f}. Fraud providers file 6x more claims!")

    st.markdown("---")

    # EDA 5 — Chronic Conditions
    st.subheader("5. Chronic Conditions: Fraud vs Non-Fraud")
    chronic_cols = [
        'ChronicCond_Alzheimer','ChronicCond_Heartfailure','ChronicCond_KidneyDisease',
        'ChronicCond_Cancer','ChronicCond_ObstrPulmonary','ChronicCond_Depression',
        'ChronicCond_Diabetes','ChronicCond_IschemicHeart','ChronicCond_Osteoporasis',
        'ChronicCond_rheumatoidarthritis','ChronicCond_stroke'
    ]
    fraud_chronic   = train_data[train_data['PotentialFraud'] == 1][chronic_cols].mean()
    nofraud_chronic = train_data[train_data['PotentialFraud'] == 0][chronic_cols].mean()
    chronic_df = pd.DataFrame({'Fraud': fraud_chronic, 'No Fraud': nofraud_chronic})
    chronic_df.index = ['Alzheimer','HeartFailure','Kidney','Cancer','Pulmonary',
                        'Depression','Diabetes','IschemicHeart','Osteoporasis','Arthritis','Stroke']

    fig, ax = plt.subplots(figsize=(10, 6))
    chronic_df.plot(kind='barh', color=['tomato','steelblue'], alpha=0.85, edgecolor='black', width=0.6, ax=ax)
    ax.set_title('Chronic Conditions: Fraud vs Non-Fraud', fontweight='bold')
    ax.set_xlabel('Proportion of Patients with Condition')
    ax.legend()
    st.pyplot(fig)
    plt.close()
    st.info(" Fraud providers treat patients with more chronic conditions. Complex patients are harder to audit — making them easy targets.")

# ══════════════════════════════════════════
# TAB 2 — FEATURE ENGINEERING
# ══════════════════════════════════════════
with tab2:
    st.header("⚙️ Feature Engineering")
    st.markdown("We summarized all claim-level data into **one row per provider**")
    st.markdown("---")

    st.subheader("Train Feature Table")
    st.write(f"Shape: {train_features.shape}  —  {train_features.shape[0]} providers × {train_features.shape[1]} features")
    st.dataframe(train_features.head(10))

    st.markdown("---")
    st.subheader("What each feature means")
    feature_explain = pd.DataFrame({
        'Feature': [
            'Total_Claims','Unique_Patients','Claims_per_Patient',
            'Avg_Reimbursement','Total_Reimbursement','Max_Reimbursement',
            'Avg_Deductible','Avg_Length_of_Stay','Max_Length_of_Stay',
            'Avg_Claim_Duration','Avg_Patient_Age','Dead_Patient_Rate',
            'Unique_Attending','Unique_Operating','Avg_Chronic_Score'
        ],
        'Meaning': [
            'Total number of claims filed by this provider',
            'How many unique patients this provider treated',
            'Average claims filed per patient',
            'Average reimbursement amount per claim',
            'Total money collected from insurance',
            'Highest single claim amount',
            'Average deductible paid per claim',
            'Average hospital stay in days',
            'Longest hospital stay recorded',
            'Average days a claim was open',
            'Average age of patients treated',
            'Proportion of patients who died',
            'Number of unique attending doctors',
            'Number of unique operating doctors',
            'Average chronic conditions per patient'
        ]
    })
    st.dataframe(feature_explain, use_container_width=True)

# ══════════════════════════════════════════
# TRAIN MODELS
# ══════════════════════════════════════════
feature_cols = [
    'Total_Claims','Unique_Patients','Claims_per_Patient',
    'Avg_Reimbursement','Total_Reimbursement','Max_Reimbursement',
    'Avg_Deductible','Avg_Length_of_Stay','Max_Length_of_Stay',
    'Avg_Claim_Duration','Avg_Patient_Age','Dead_Patient_Rate',
    'Unique_Attending','Unique_Operating','Avg_Chronic_Score',
    'Renal_Disease_Rate','IPAnnualReimb_Avg','OPAnnualReimb_Avg'
]

@st.cache_resource
def train_models(train_features, feature_cols):
    X = train_features[feature_cols]
    y = train_features['PotentialFraud'].astype(int)

    # Feature importance
    rf_sel = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_sel.fit(X, y)
    importance_df = pd.DataFrame({'Feature': feature_cols, 'Importance': rf_sel.feature_importances_})
    importance_df = importance_df.sort_values('Importance', ascending=False).reset_index(drop=True)
    top_features  = importance_df['Feature'].head(15).tolist()

    X = train_features[top_features]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_res)
    X_val_sc   = scaler.transform(X_val)

    lr  = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_sc, y_train_res)
    lr_pred = lr.predict(X_val_sc)
    lr_prob = lr.predict_proba(X_val_sc)[:, 1]

    rf  = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    rf.fit(X_train_res, y_train_res)
    rf_pred = rf.predict(X_val)
    rf_prob = rf.predict_proba(X_val)[:, 1]

    xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, eval_metric='logloss', random_state=42)
    xgb.fit(X_train_res, y_train_res)
    xgb_pred = xgb.predict(X_val)
    xgb_prob = xgb.predict_proba(X_val)[:, 1]

    return lr, rf, xgb, scaler, top_features, importance_df, X_val, y_val, lr_pred, rf_pred, xgb_pred, lr_prob, rf_prob, xgb_prob

with st.spinner("Training models... this takes a moment"):
    lr, rf, xgb, scaler, top_features, importance_df, X_val, y_val, lr_pred, rf_pred, xgb_pred, lr_prob, rf_prob, xgb_prob = train_models(train_features, feature_cols)

# ══════════════════════════════════════════
# TAB 3 — MODEL RESULTS
# ══════════════════════════════════════════
with tab3:
    st.header(" Model Results")
    st.markdown("---")

    # Feature importance chart
    st.subheader("Feature Importance (Random Forest)")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(importance_df['Feature'].head(15), importance_df['Importance'].head(15), color='steelblue')
    ax.set_xlabel('Importance Score')
    ax.set_title('Top 15 Features', fontweight='bold')
    ax.invert_yaxis()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Model comparison
    st.subheader("Model Comparison Table")
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    comparison = pd.DataFrame({
        'Model'    : ['Logistic Regression', 'Random Forest', 'XGBoost'],
        'Accuracy' : [round(accuracy_score(y_val, lr_pred), 4),  round(accuracy_score(y_val, rf_pred), 4),  round(accuracy_score(y_val, xgb_pred), 4)],
        'Recall'   : [round(recall_score(y_val, lr_pred), 4),    round(recall_score(y_val, rf_pred), 4),    round(recall_score(y_val, xgb_pred), 4)],
        'Precision': [round(precision_score(y_val, lr_pred), 4), round(precision_score(y_val, rf_pred), 4), round(precision_score(y_val, xgb_pred), 4)],
        'F1'       : [round(f1_score(y_val, lr_pred), 4),        round(f1_score(y_val, rf_pred), 4),        round(f1_score(y_val, xgb_pred), 4)],
        'ROC_AUC'  : [round(roc_auc_score(y_val, lr_prob), 4),   round(roc_auc_score(y_val, rf_prob), 4),   round(roc_auc_score(y_val, xgb_prob), 4)]
    })
    st.dataframe(comparison, use_container_width=True)
    st.info(" Random Forest gives the best balance of Recall and Precision. We use it for final predictions.")

    st.markdown("---")

    # Confusion matrices
    st.subheader("Confusion Matrices")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, pred, title in zip(axes,
                                [lr_pred, rf_pred, xgb_pred],
                                ['Logistic Regression', 'Random Forest', 'XGBoost']):
        cm = confusion_matrix(y_val, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Fraud','Fraud'],
                    yticklabels=['No Fraud','Fraud'])
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ROC Curve
    st.subheader("ROC Curve")
    fpr_lr,  tpr_lr,  _ = roc_curve(y_val, lr_prob)
    fpr_rf,  tpr_rf,  _ = roc_curve(y_val, rf_prob)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_val, xgb_prob)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(fpr_lr,  tpr_lr,  label=f'Logistic Regression (AUC={round(roc_auc_score(y_val, lr_prob), 3)})',  color='blue')
    ax.plot(fpr_rf,  tpr_rf,  label=f'Random Forest       (AUC={round(roc_auc_score(y_val, rf_prob), 3)})',  color='green')
    ax.plot(fpr_xgb, tpr_xgb, label=f'XGBoost             (AUC={round(roc_auc_score(y_val, xgb_prob), 3)})', color='red')
    ax.plot([0,1],[0,1],'k--', label='Random Guess')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve Comparison', fontweight='bold')
    ax.legend()
    st.pyplot(fig)
    plt.close()

# ══════════════════════════════════════════
# TAB 4 — PREDICTIONS
# ══════════════════════════════════════════
with tab4:
    st.header("🔮 Predictions on Test Data")
    st.markdown("---")

    X_test     = test_features[top_features].fillna(0)
    test_prob  = xgb.predict_proba(X_test)[:, 1]
    test_class = xgb.predict(X_test)

    result = pd.DataFrame()
    result['Provider']       = test_features['Provider']
    result['Probability']    = test_prob.round(4)
    result['PredictedClass'] = ['Yes' if x == 1 else 'No' for x in test_class]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Providers",     len(result))
    col2.metric("Predicted Fraud",     (result['PredictedClass'] == 'Yes').sum())
    col3.metric("Predicted No Fraud",  (result['PredictedClass'] == 'No').sum())

    st.markdown("---")
    st.subheader("Full Prediction Table")
    st.dataframe(result, use_container_width=True)

    st.markdown("---")
    st.subheader("Top 20 High Risk Providers")
    top_risk = result.sort_values('Probability', ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['tomato' if p == 'Yes' else 'steelblue' for p in top_risk['PredictedClass']]
    ax.barh(top_risk['Provider'].astype(str), top_risk['Probability'], color=colors, edgecolor='black')
    ax.set_xlabel('Fraud Probability')
    ax.set_title('Top 20 High Risk Providers', fontweight='bold')
    ax.invert_yaxis()
    ax.axvline(x=0.5, color='black', linestyle='--', label='Threshold 0.5')
    ax.legend()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Download button
    csv = result.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=" Download Submission CSV",
        data=csv,
        file_name="Submission.csv",
        mime="text/csv"
    )

# ══════════════════════════════════════════
# TAB 5 — RECOMMENDATIONS
# ══════════════════════════════════════════
with tab5:
    st.header(" Business Recommendations")
    st.markdown("---")

    st.subheader(" Key Findings From The Data")
    st.markdown("""
    1. **Fraud providers file more claims** — they submit a very high number of claims compared to normal providers to get more money from insurance. Average claims: Fraud = 420 vs Non-Fraud = 70.

    2. **They bill higher amounts** — average reimbursement is nearly double for fraud providers (\$1389 vs \$755).

    3. **Longer hospital stays** — fraud providers keep patients admitted for more days than necessary just to increase the billing amount.

    4. **Many physicians involved** — fraud providers work with many different attending and operating physicians which shows it is an organised crime not done alone.

    5. **They target sick patients** — patients with multiple chronic conditions like diabetes, kidney disease, heart failure are targeted because their claims are complex and hard to audit.
    """)

    st.markdown("---")
    st.subheader(" Recommendations To The Insurance Company")
    st.markdown("""
    1. **Flag high risk providers automatically** — any provider with fraud probability above 0.6 should be held for review before releasing payment.

    2. **Weekly audit list** — create a list of top 50 highest risk providers every week and assign an investigation team to check them manually.

    3. **Set alert on sudden billing jump** — if any provider's average claim amount increases by more than 30% compared to their last 3 months, automatically trigger a review.

    4. **Track physician networks** — build a map showing which physicians appear together across fraud providers to identify fraud rings.

    5. **Monitor dead patient claims** — some fraud providers file claims for patients who are already dead which should be auto rejected.

    6. **Retrain model every 6 months** — fraud patterns change over time so the model needs to be updated regularly with new data to stay accurate.
    """)
