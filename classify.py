import matplotlib.pyplot as plt
import pandas as pd
from sklearn import linear_model,model_selection,tree
df=pd.read_csv("hf://datasets/VarunKumarGupta2003/Car-Price-Dataset/car_sales_data.csv")
threshold = df["Price"].quantile(0.25)
df["Sell Fast"] = (df["Price"] < threshold).astype(int)
print(df.head())
data = df.drop(["Model","Fuel Type","Transmission","Make"],axis=1)
label = df["Sell Fast"]
train_data,test_data,train_label,test_label = model_selection.train_test_split(data,label,test_size=0.2,random_state=1)
#Logistic Regression 
modellm = linear_model.LogisticRegression(max_iter=1000)
modellm.fit(train_data,train_label)
print(modellm.score(test_data,test_label))
print(modellm.predict(test_data))

# DecisionTreeClassifier
modeldtc=tree.DecisionTreeClassifier()
modeldtc.fit(train_data,train_label)
print(modeldtc.score(test_data,test_label))
print(modeldtc.predict(test_data))

# Logistic Regression predictions
lm_preds = modellm.predict(test_data)
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.scatter(range(len(test_label)), test_label, color='blue', label='Actual')
plt.scatter(range(len(lm_preds)), lm_preds, color='red', alpha=0.5, label='Predicted')
plt.title('Logistic Regression Predictions')
plt.xlabel('Sample')
plt.ylabel('Sell Fast')
plt.legend()

# Decision Tree predictions
dtc_preds = modeldtc.predict(test_data)
plt.subplot(1,2,2)
plt.scatter(range(len(test_label)), test_label, color='blue', label='Actual')
plt.scatter(range(len(dtc_preds)), dtc_preds, color='green', alpha=0.5, label='Predicted')
plt.title('Decision Tree Predictions')
plt.xlabel('Sample')
plt.ylabel('Sell Fast')
plt.legend()

plt.tight_layout()
plt.savefig("classification.png")
