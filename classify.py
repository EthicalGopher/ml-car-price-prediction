import pandas as pd
from sklearn import linear_model,model_selection
df=pd.read_csv("hf://datasets/VarunKumarGupta2003/Car-Price-Dataset/car_sales_data.csv")
threshold = df["Price"].quantile(0.25)
df["Sell Fast"] = (df["Price"] < threshold).astype(int)
print(df.head())
data = df.drop(["Model","Fuel Type","Transmission","Make"],axis=1)
label = df["Sell Fast"]
train_data,test_data,train_label,test_label = model_selection.train_test_split(data,label,test_size=0.2,random_state=1)
modellm = linear_model.LogisticRegression(max_iter=1000)
modellm.fit(train_data,train_label)
print(modellm.score(test_data,test_label))

# If Selling_Price is below 25th percentile → assume it sells fast
print(modellm.predict(test_data))

