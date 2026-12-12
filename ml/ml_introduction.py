# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 17:13:56 2026

@author: RAKESH
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer

data = pd.read_csv(r"C:\Users\RAKESH\Desktop\N_Batch -- 10.00AM_ DEC25\3. Aug\13th- ML\5. Data preprocessing\Data.csv")

x= data.iloc[:, :-1].values
y=data.iloc[:,-1].values
imputer=SimpleImputer()
imputer.fit(x[:,1:3])
x[:,1:3]=imputer.transform(x[:,1:3])
from sklearn.preprocessing import LabelEncoder

lx=LabelEncoder()
x[:,0]=lx.fit_transform(x[:,0])
ly=LabelEncoder()
y=ly.fit_transform(y)

from sklearn.model_selection import train_test_split

y_train,y_test,x_train,x_test=train_test_split(y,x,test_size=0.2,train_size=0.8 )