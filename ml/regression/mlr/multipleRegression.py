# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 22:56:56 2026

@author: RAKESH
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data= pd.read_csv(r"C:\Users\RAKESH\Desktop\N_Batch -- 10.00AM_ DEC25\3. Aug\20th - mlr\MLR\Investment.csv")

x=data.iloc[:,:-1]

x=pd.get_dummies(x,dtype=int)
y=data.iloc[:,-1]

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=1/3 ,train_size=2/3)

from sklearn.linear_model import LinearRegression

regression = LinearRegression()

regression.fit(x_train,y_train)

y_pridict=regression.predict(x_test)
m=regression.coef_
intercept=regression.intercept_
print(m)
print(intercept)

x=np.append(arr=np.full((50,1),48150).astype( dtype=int), values=x,axis=1)


x_opt=x[:,:-1]

import statsmodels.api as sm 

reg_ols=sm.OLS(endog=y,exog=x_opt).fit()
reg_ols.summary()

x_opt=x[:,[0,1,2,4]]

import statsmodels.api as sm 

reg_ols=sm.OLS(endog=y,exog=x_opt).fit()
reg_ols.summary()



x_opt=x[:,[0,1,2]]

import statsmodels.api as sm 

reg_ols=sm.OLS(endog=y,exog=x_opt).fit()
reg_ols.summary()

x_opt=x[:,[0,1]]

import statsmodels.api as sm 

reg_ols=sm.OLS(endog=y,exog=x_opt).fit()
reg_ols.summary()

bias=regression.score(x_train, y_train)
print(bias)
variance=regression.score(x_test, y_test)
print(variance)










