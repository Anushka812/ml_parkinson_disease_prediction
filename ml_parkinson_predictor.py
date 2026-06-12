import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from tqdm.notebook import tqdm
from sklearn import metrics
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

import warnings
warnings.filterwarnings("ignore")

#step 2: importing the dataset
df = pd.read_csv("parkinson_disease.csv")
pd.set_option('display.max_columns', 10)
df.sample(5)

#step 3: data exploration and cleaning
df.info()
df.describe().T
df.isnull().sum().sum()

#step 4: data wrangling
df = df.groupby('id').mean().reset_index()
df.drop('id', axis=1, inplace=True)

columns = list(df.columns)
for col in columns:
    if col == 'class':
        continue

    filtered_columns = [col]
    for col1 in df.columns:
        if((col == col1) | (col == 'class')):
            continue

        val = df[col].corr(df[col1])
        if val > 0.7:
            columns.remove(col1)
            continue
        else:
            filtered_columns.append(col1)

    df = df[filtered_columns]
df.shape

#step 5: feature selection
X = df.drop('class', axis=1)
X_norm = MinMaxScaler().fit_transform(X)
selector = SelectKBest(chi2, k=30)
selector.fit(X_norm, df['class'])
filtered_columns = selector.get_support()
filtered_data = X.loc[:, filtered_columns]
filtered_data['class'] = df['class']
df = filtered_data
df.shape

#step 6: handling class imbalance and splitting data
x = df['class'].value_counts()
plt.pie(x.values, labels=x.index, autopct='%1.1f%%')
plt.show()

features = df.drop('class', axis=1)
target = df['class']
X_train, X_val, y_train, y_val = train_test_split(features, target, test_size=0.2, random_state=10)
ros = RandomOverSampler(sampling_strategy=1.0, random_state=0)
X_resampled, y_resampled = ros.fit_resample(X_train, y_train)
X_resampled.shape, y_resampled.value_counts()

#step 7: model training and evaluation
from sklearn.metrics import roc_auc_score as ras

models = [LogisticRegression(class_weight='balanced'), SVC(kernel='rbf', probability=True), XGBClassifier()]
for model in models:
    model.fit(X_resampled, y_resampled)
    print(f'{model} : ')

    train_preds = model.predict(X_resampled)
    print('Training accuracy : ', ras(y_resampled, train_preds))
    val_preds = model.predict(X_val)
    print('Validation accuracy : ', ras(y_val, val_preds))
    print()

#step 8: analysing model performance
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay.from_estimator(models[0], X_val, y_val)
plt.show()

from sklearn.metrics import classification_report
print(classification_report(y_val, models[0].predict(X_val)))
