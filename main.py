import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from tabulate import tabulate
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,f1_score,classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


df= pd.read_csv(r"heart.csv")
# print(df.head())
# print(df.info())
# print(df.isnull().sum())
# print(df.describe())
# print(df.columns)


# non_numerical=['Sex','ChestPainType','RestingECG','ExerciseAngina','ST_Slope']
# for col in non_numerical:
#     sns.countplot(x=df[col])
# #     plt.show()

# print(df.shape)

ch_mean=df.loc[df['Cholesterol']!=0,'Cholesterol'].mean()
df['Cholesterol']=df['Cholesterol'].replace(0,ch_mean)

# numerical_value=['Age','RestingBP','Cholesterol','FastingBS','MaxHR','Oldpeak','HeartDisease']
# for col in numerical_value:
#     plt.figure(figsize=(8,6))
#     sns.histplot(df[col],kde=True,bins=20)
#     plt.show()


df_cl =df.copy()
# df_cl.drop_duplicates(inplace=True)
# print(df_cl.shape)

df_cl['Sex']=df_cl['Sex'].map({"M":1,"F":0})
print(df_cl.head())

categorical_columns = ['ChestPainType', 'RestingECG', 'ST_Slope']
df_cl = pd.get_dummies(df_cl, columns=categorical_columns, drop_first=True,dtype=int)


df_cl['ExerciseAngina']=df_cl['ExerciseAngina'].map({'N':0,'Y':1})

# print(tabulate(df_cl.head(),headers='keys',tablefmt='grid'))

numerical_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
scaler = StandardScaler()
df_cl[numerical_cols] = scaler.fit_transform(df_cl[numerical_cols])
print(df_cl.head())

x=df_cl.drop('HeartDisease',axis=1)
y=df_cl['HeartDisease']
X_train,X_test ,y_train,y_test =train_test_split(x,y,test_size =0.20, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM (RBF Kernel)": SVC(probability=True)
}
result=[]

for name ,model in models.items():

    model.fit(X_train,y_train) 
    y_pred =model.predict(X_test)
    acc=accuracy_score(y_test,y_pred)
    f1=f1_score(y_test,y_pred)
    result.append({
        'Model':name,
        'Accuracy':round(acc,4),
        'f1 Score':round(f1,4)
    })

print(result)

import joblib
joblib.dump(models['KNN'],'KNN_heart.pkl')
joblib.dump(scaler,'scaler.pkl')
joblib.dump(x.columns.tolist(),'columns.pkl')
