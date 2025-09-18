# -*- coding: utf-8 -*-
"""
Parkinson's Model Training
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
parkinsons_data = pd.read_csv('parkinsons.csv')

# Split features and target
X = parkinsons_data.drop(columns=['name','status'], axis=1)
Y = parkinsons_data['status']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

# Standardize
scaler = StandardScaler()
scaler.fit(X_train)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVM model
model = svm.SVC(kernel='linear')
model.fit(X_train, Y_train)

# Accuracy
print("Training Accuracy:", accuracy_score(Y_train, model.predict(X_train)))
print("Testing Accuracy:", accuracy_score(Y_test, model.predict(X_test)))

pickle.dump(model, open('saved_files/parkinson_model.sav', 'wb'))
pickle.dump(scaler, open('saved_files/parkinson_scaler.sav', 'wb'))

print("✅ Parkinson's model and scaler saved successfully!")

####
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn import svm
# from sklearn.metrics import accuracy_score
# # loading the data from csv file to a Pandas DataFrame
# parkinsons_data = pd.read_csv('/content/parkinsons.data')
# parkinsons_data['status'].value_counts()
# # grouping the data bas3ed on the target variable
# # Drop non-numeric columns like 'name' before grouping and averaging
# parkinsons_data.drop(columns='name').groupby('status').mean()
# X = parkinsons_data.drop(columns=['name','status'], axis=1)
# Y = parkinsons_data['status']
# print(X)
# print(Y)
# X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
# print(X.shape, X_train.shape, X_test.shape)
# scaler = StandardScaler()
# scaler.fit(X_train)
# print(X_train)
# model = svm.SVC(kernel='linear')
# # training the SVM model with training data
# model.fit(X_train, Y_train)
# X_train_prediction = model.predict(X_train)
# test_data_accuracy = accuracy_score(Y_train, X_train_prediction)

# print('Accuracy score of test data : ', test_data_accuracy)
# input_data = (197.07600,206.89600,192.05500,0.00289,0.00001,0.00166,0.00168,0.00498,0.01098,0.09700,0.00563,0.00680,0.00802,0.01689,0.00339,26.77500,0.422229,0.741367,-7.348300,0.177551,1.743867,0.085569)

# # changing input data to a numpy array
# input_data_as_numpy_array = np.asarray(input_data)

# # reshape the numpy array
# input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

# # standardize the data
# std_data = scaler.transform(input_data_reshaped)

# prediction = model.predict(std_data)
# print(prediction)


# if (prediction[0] == 0):
#   print("The Person does not have Parkinsons Disease")

# else:
#   print("The Person has Parkinsons")
