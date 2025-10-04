import pandas as pd
import numpy as np
df = pd.read_csv("hf://datasets/VarunKumarGupta2003/Car-Price-Dataset/car_sales_data.csv")
print(df.isna().sum())
data = {
    "Price":df["Price"]
}
price = pd.DataFrame(data)
y = df["Price"]
x=df.drop(["Price","Make","Transmission","Fuel Type","Model"],axis=1)
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=1)

#LinearRegression

from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(x_train,y_train)
y_pred_lr=model.predict(x_test)
score_lr = model.score(x_test,y_test)

#KNeighborsRegressor
from sklearn.neighbors import KNeighborsRegressor
modelk = KNeighborsRegressor()
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train=scaler.fit_transform(x_train)
print(x_train)
x_test = scaler.fit_transform(x_test)
modelk.fit(x_train,y_train)
y_pred_knn=modelk.predict(x_test)
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 5))

# Subplot 1: LinearRegression
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_lr, color='blue', alpha=0.5, label='Predictions')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='Ideal Fit')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Linear Regression: Predicted vs Actual Price')
plt.legend()
plt.grid(True)

# Subplot 2: KNeighborsRegressor
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_knn, color='green', alpha=0.5, label='Predictions')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='Ideal Fit')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('KNeighbors Regressor: Predicted vs Actual Price')
plt.suptitle(f"KNeighborsRegressor R^2: {modelk.score(x_test,y_test)},LinearRegression R^2: {score_lr}")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("plot.png")
plt.close()

