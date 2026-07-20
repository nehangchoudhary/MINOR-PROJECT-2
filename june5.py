import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("\n--- Part 1, Question 2 ---")
weather_states = ['Sunny', 'Cloudy', 'Rainy']

transition_matrix = np.array([
    [0.6, 0.3, 0.1],
    [0.2, 0.5, 0.3],
    [0.1, 0.4, 0.5]
])

current_weather_index = 0
weather_history = []
weather_history.append(weather_states[current_weather_index])

for i in range(50):
    probs = transition_matrix[current_weather_index]
    current_weather_index = np.random.choice([0, 1, 2], p=probs)
    weather_history.append(weather_states[current_weather_index])

print("Simulated weather for first 10 days:")
print(weather_history[:10])

transposed_matrix = transition_matrix.T
eigenvals, eigenvecs = np.linalg.eig(transposed_matrix)

index_of_one = np.argmin(np.abs(eigenvals - 1.0))
steady_vector = np.real(eigenvecs[:, index_of_one])

final_probs = steady_vector / np.sum(steady_vector)

print("\nSteady-state probabilities:")
print("Sunny:", final_probs[0])
print("Cloudy:", final_probs[1])
print("Rainy:", final_probs[2])