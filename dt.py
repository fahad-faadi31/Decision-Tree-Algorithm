import numpy as np 
import pandas as pd 
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

df=pd.read_csv("loan_approval.csv")

le=LabelEncoder()
df['Gender']=le.fit_transform(df['Gender'])
df['Education']=le.fit_transform(df['Education'])
df['Married']=le.fit_transform(df['Married'])
df['Employment']=le.fit_transform(df['Employment'])
df['LoanApproved']=le.fit_transform(df['LoanApproved'])
X=df.drop('LoanApproved',axis=1)
y=df['LoanApproved']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=tree.DecisionTreeClassifier(criterion="gini",random_state=42)
model.fit(X_train,y_train)
predictions=model.predict(X_test)
print(predictions)
print(model.score(X_test,y_test))


plt.figure(figsize=(18,10))
plot_tree(model,feature_names=X.columns,class_names=["No", "Yes"],
            filled=True,rounded=True,fontsize=10)
plt.tight_layout()
plt.show()