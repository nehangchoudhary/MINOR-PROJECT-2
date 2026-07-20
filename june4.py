import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("--- Part 1, Question 1 ---")

data_matrix = np.random.randn(3, 100)
num_observations = 100

means = np.mean(data_matrix, axis=1, keepdims=True)

centered_data = data_matrix - means

math_cov = np.dot(centered_data, centered_data.T) / (num_observations - 1)

print("My math covariance matrix:")
print(math_cov)

numpy_cov = np.cov(data_matrix)
print("\nNumpy's built-in covariance matrix:")
print(numpy_cov)