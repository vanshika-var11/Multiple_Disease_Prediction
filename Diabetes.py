# -*- coding: utf-8 -*-
"""
Diabetes Model Training
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
diabetes_dataset = pd.read_csv('diabetes.csv')

# Split features and target
X = diabetes_dataset.drop(columns='Outcome', axis=1)
Y = diabetes_dataset['Outcome']

# Standardize
scaler = StandardScaler()
scaler.fit(X)
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# Train SVM model
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)

# Accuracy
print("Training Accuracy:", accuracy_score(Y_train, classifier.predict(X_train)))
print("Testing Accuracy:", accuracy_score(Y_test, classifier.predict(X_test)))

pickle.dump(classifier, open('saved_files/diabetes_model.sav', 'wb'))
pickle.dump(scaler, open('saved_files/diabetes_scaler.sav', 'wb'))

########
# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# from sklearn import svm
# from sklearn.metrics import accuracy_score
# diabetes_dataset = pd.read_csv('/content/diabetes.csv')
# diabetes_dataset.head()
# # rows and  columns
# diabetes_dataset.shape
# # statistical measures of data
# diabetes_dataset.describe()
# diabetes_dataset['Outcome'].value_counts()
# diabetes_dataset.groupby('Outcome').mean()
# # separating the data and labels
# X = diabetes_dataset.drop(columns='Outcome', axis=1)
# Y= diabetes_dataset['Outcome']
# print(X)
# print(Y)
# scaler = StandardScaler()
# scaler.fit(X)
# standarized_data= scaler.transform(X)
# print(standarized_data)
# X = standarized_data
# Y = diabetes_dataset['Outcome']

# print(X)
# print(Y)

# X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2, stratify=Y, random_state=2)
# print(X.shape, X_train.shape, X_test.shape)
# classifier = svm.SVC(kernel='linear')
# #training the support vector Machine Classifier
# classifier.fit(X_train, Y_train)
# # accuracy score on the training data
# X_train_prediction = classifier.predict(X_train)
# training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
# print('Accuracy score of the training data : ', training_data_accuracy)
# # accuracy score on the test data
# X_test_prediction = classifier.predict(X_test)
# test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
# print('Accuracy score of the test data : ', test_data_accuracy)
# input_data = (5,166,72,19,175,25.8,0.587,51)

# # changing the input_data to numpy array
# input_data_as_numpy_array = np.asarray(input_data)

# # reshape the array as we are predicting for one instance
# input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

# # standardize the input data
# std_data = scaler.transform(input_data_reshaped)
# print(std_data)

# prediction = classifier.predict(std_data)
# print(prediction)

# if (prediction[0] == 0):
#   print('The person is not diabetic')
# else:
#   print('The person is diabetic')