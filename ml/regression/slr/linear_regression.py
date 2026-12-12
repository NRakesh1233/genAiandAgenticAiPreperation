# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


data=pd.read_csv(r"C:\Users\RAKESH\Desktop\GENAI_AGEAI\ml\regression\slr\Salary_Data.csv")
x= data.iloc[:,0].values.reshape(-1,1)
y=data.iloc[:,-1].values

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,test_size=0.2)

from sklearn.linear_model import LinearRegression

regression =LinearRegression()

regression.fit(x_train,y_train)

y_pridict= regression.predict(x_test)

compare= pd.DataFrame({'actual':y_test,'pridicted':y_pridict})


plt.scatter(x_test, y_pridict, color='red')
plt.plot(x_train,regression.predict(x_train),color='blue')
plt.title("exp vs salary")
plt.show()


print(regression.coef_)
print(regression.intercept_)


print(f"bias {regression.score(x_train,y_train)}")

print(f'variance {regression.score(x_test,y_test)}')















