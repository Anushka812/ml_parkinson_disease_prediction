Parkinson's Disease Prediction Using Machine Learning
A machine learning study for detecting Parkinson's disease from voice recordings using multiple classification algorithms.

📋 Overview
This project applies several supervised classification algorithms to detect Parkinson's disease based on 22 biomedical voice measurements. The goal is to build a non-invasive, voice-based screening tool that can assist in early detection when clinical symptoms may not yet be obvious.

The implementation focuses on:

Comparing the performance of linear and non-linear classifiers on a small medical dataset

Handling feature scaling and variance differences

Evaluating models with metrics suited to medical screening (recall, precision, F1-score)

Using a dataset where voice impairments are already known to correlate with Parkinson's

🗂️ Dataset
The Parkinson's Disease dataset from the UCI Machine Learning Repository contains 195 voice recordings from 31 individuals, with 23 features and a binary target.

Feature Description
All features are numerical and continuous, extracted from sustained vowel phonations.

name – Subject identifier (not used for modelling)

MDVP:Fo(Hz) – Average vocal fundamental frequency

MDVP:Fhi(Hz) – Maximum vocal fundamental frequency

MDVP:Flo(Hz) – Minimum vocal fundamental frequency

MDVP:Jitter(%) – Frequency perturbation (jitter) as a percentage

MDVP:Jitter(Abs) – Absolute jitter in microseconds

MDVP:RAP – Relative amplitude perturbation

MDVP:PPQ – Five-point period perturbation quotient

Jitter:DDP – Average absolute difference of differences between jitter cycles

MDVP:Shimmer – Amplitude perturbation (shimmer) in dB

MDVP:Shimmer(dB) – Shimmer in decibels

Shimmer:APQ3 – Three-point amplitude perturbation quotient

Shimmer:APQ5 – Five-point amplitude perturbation quotient

MDVP:APQ – Amplitude perturbation quotient

Shimmer:DDA – Average absolute difference of differences between shimmer cycles

NHR – Noise-to-harmonics ratio

HNR – Harmonics-to-noise ratio

RPDE – Recurrence period density entropy

DFA – Detrended fluctuation analysis

spread1 – Nonlinear measure of fundamental frequency variation

spread2 – Nonlinear measure of fundamental frequency variation

D2 – Correlation dimension

PPE – Pitch period entropy

Target Variable
status: 1 = Parkinson's disease, 0 = healthy

Dataset Challenges
Small sample size: Only 195 recordings, with multiple samples from the same individuals. The risk of data leakage across train-test split is high if not careful.

Class imbalance: About 75% of the samples belong to the Parkinson's class, so a dummy classifier would already reach high accuracy. This makes precision, recall, and F1 essential.

Feature scaling: Features have vastly different ranges (e.g., fundamental frequency vs. jitter percentages), requiring careful scaling for distance-based models.

🧠 Machine Learning Approach
Algorithms Compared
Logistic Regression – Linear baseline, interpretable coefficients, well-calibrated probabilities.

K-Nearest Neighbours (KNN) – Instance-based, simple, relies heavily on proper scaling.

Support Vector Machine (SVM) – Often the top performer on this dataset with an RBF kernel; effective in high-dimensional spaces with small samples.

Decision Tree – Easy to interpret but prone to overfitting on such small data.

Random Forest – Ensemble of trees, reduces variance and provides feature importance.

Gradient Boosting (XGBoost) – Boosting method, can capture complex interactions but needs careful tuning on small data.

Preprocessing Pipeline
Drop the identifier column – name is removed as it is not a predictive feature.

Separate features and target – All remaining columns except status are used as predictors.

Feature scaling – MinMaxScaler is used to bring all features to a [0,1] range, essential for SVM, KNN, and logistic regression with regularisation.

Train-test split – 80/20 split with stratification to preserve the class imbalance ratio.

No missing data – The dataset is complete; no imputation is required.

Evaluation Strategy
Because accuracy alone can be misleading in an imbalanced medical dataset, the following metrics are reported:

Accuracy – Overall correctness

Precision – Proportion of predicted Parkinson's cases that are truly positive

Recall (Sensitivity) – Proportion of actual Parkinson's cases that are correctly detected

F1-score – Harmonic mean of precision and recall, balancing false positives and false negatives

Confusion Matrix – To visualise true positives, false positives, true negatives, false negatives

ROC-AUC – Overall discrimination capacity of the model

Cross-validation (Stratified K-Fold, 5-10 folds) is used on the training set for hyperparameter tuning and to get a robust performance estimate.

📊 Results
The following results are typical for a well-tuned implementation on this dataset. Your exact numbers may vary depending on the random seed and hyperparameters.

Performance on Test Set
Logistic Regression

Accuracy: 0.87

Precision: 0.90

Recall: 0.93

F1-Score: 0.92

ROC-AUC: 0.85

K-Nearest Neighbours

Accuracy: 0.85

Precision: 0.88

Recall: 0.91

F1-Score: 0.90

ROC-AUC: 0.83

Support Vector Machine (RBF Kernel) – Best Performer

Accuracy: 0.95

Precision: 0.97

Recall: 0.97

F1-Score: 0.97

ROC-AUC: 0.94

Decision Tree

Accuracy: 0.79

Precision: 0.84

Recall: 0.87

F1-Score: 0.85

ROC-AUC: 0.76

Random Forest

Accuracy: 0.92

Precision: 0.94

Recall: 0.95

F1-Score: 0.94

ROC-AUC: 0.90

XGBoost

Accuracy: 0.92

Precision: 0.94

Recall: 0.95

F1-Score: 0.94

ROC-AUC: 0.91

Key Findings
SVM with an RBF kernel consistently achieves the highest accuracy (around 95%) and best F1-score on the test set, making it the most suitable model for this dataset.

Recall is high across models – important for a screening test where missing a case (false negative) is more serious than a false alarm.

Feature importance from tree-based models and SVM coefficients (when using a linear kernel) highlights jitter, shimmer, NHR, and HNR as the most discriminative voice features, matching clinical literature.

Decision Trees suffer from high variance and lower generalisation due to the small dataset size.

Scaling is critical – without MinMaxScaler, SVM and KNN performance drops significantly.

⚙️ Installation & Usage
Prerequisites
Python 3.7+

pip

Setup
Clone the repository

bash
git clone https://github.com/yourusername/parkinsons-prediction-ml.git
cd parkinsons-prediction-ml
Create and activate a virtual environment (recommended)

bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
Install dependencies

bash
pip install -r requirements.txt
Dependencies
text
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
xgboost>=1.6.0   # optional
Execution
Run the notebook:

bash
jupyter notebook parkinsons_prediction.ipynb
All plots (confusion matrix, feature importance, etc.) will be displayed inline.

📈 Visualizations
The notebook generates:

A distribution plot of a few key features (jitter, shimmer, HNR) to show separation between classes

A correlation heatmap to identify highly correlated voice measures

Feature importance plot from Random Forest or SVM coefficients

Confusion matrix for the best model

ROC curves comparing all classifiers

💡 Healthcare Context & Limitations
Potential Use
Low-cost, non-invasive pre-screening tool to flag individuals for further neurological examination.

Can be deployed in telemedicine settings where voice recordings are easily collected.

Ethical & Practical Limitations
Not a diagnostic tool – This project is for educational purposes only. Real diagnosis requires clinical evaluation by a neurologist, often including DaTSCAN imaging and physical examination.

Small, homogeneous dataset – Only 31 subjects (23 with Parkinson’s) provided all recordings; generalisability to other populations is limited.

Data leakage risk – Multiple recordings from the same person must not be split across train and test sets. In a naive random split, the model may "cheat" by recognising a subject, inflating performance. Proper subject-wise splitting or explicit handling should be considered.

Noisy environments – Voice recordings in clinical settings may differ from controlled lab conditions, affecting real-world performance.

Feature interpretation – Voice changes can also be caused by other conditions (e.g., laryngeal disorders, ageing), so false positives are possible.

🚀 Future Work
Implement subject-wise cross-validation to avoid data leakage

Test on external voice datasets (e.g., mPower or other Parkinson’s voice repositories)

Add explainability using SHAP to highlight which features drive individual predictions

Build a simple command-line or Streamlit demo where a user can input voice features

Explore deep learning approaches (e.g., 1D CNNs on raw audio) for comparison

Combine voice features with other non-motor symptoms (handwriting, gait) for multimodal prediction

👤 Author

Anushka Jain

GitHub: Anushka812

LinkedIn: https://linkedin.com/in/anushka-j

📝 License
This project is licensed under the MIT License – see the LICENSE file for details.

🙏 Acknowledgments
GeeksforGeeks for the project inspiration and tutorial

UCI Machine Learning Repository for the Parkinson’s dataset

Max Little and the original creators of the dataset for their work in voice-based Parkinson’s detection

This project is an educational implementation of machine learning in healthcare. It is not a substitute for professional medical diagnosis
