#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
print("Numpy version:", np.__version__)
print("Pandas version:", pd.__version__)


# In[2]:


# Step 0: Import and update libraries to avoid compatibility issues
# Run the following lines only if you're facing compatibility issues
# Uncomment and run in your environment if necessary:
# !pip install --upgrade numpy pandas

# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.decomposition import PCA
import networkx as nx

# Step 1: Synthetic Data Generation
# Generate synthetic data (Gaussian distribution) for visualization
np.random.seed(42)
synthetic_data = np.random.normal(loc=0, scale=1, size=(1000, 2))

# Visualize synthetic data
plt.figure(figsize=(8, 6))
plt.scatter(synthetic_data[:, 0], synthetic_data[:, 1], alpha=0.5, label="Synthetic Data")
plt.title("Synthetic Data Distribution")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()

# Step 2: Anomaly Detection in Time Series with LSTM
# Generate synthetic time series data
time_series_data = np.sin(np.linspace(0, 100, 1000)) + np.random.normal(0, 0.1, 1000)

# Prepare data for LSTM (reshape for input shape)
X = np.array([time_series_data[i:i+10] for i in range(len(time_series_data) - 10)])
y = np.array([time_series_data[i+10] for i in range(len(time_series_data) - 10)])

# Reshape X for LSTM
X = X.reshape(-1, 10, 1)

# Build and train LSTM model for anomaly detection
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=10, verbose=1)

# Predict anomalies based on error threshold
predicted = model.predict(X)
errors = np.abs(predicted.flatten() - y)
anomaly_threshold = np.percentile(errors, 95)  # Set threshold at the 95th percentile
anomalies = errors > anomaly_threshold

# Plot the time series data and highlight anomalies
plt.figure(figsize=(10, 6))
plt.plot(time_series_data, label="Time Series Data")
plt.scatter(range(10, len(time_series_data)), anomalies * time_series_data[10:], color='red', label="Anomalies")
plt.legend()
plt.title("Anomaly Detection in Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# Step 3: Graph Neural Networks (GNNs) for Multivariate Dependency Detection
# Generate multivariate synthetic data and reduce dimensions using PCA
multivariate_data = np.random.rand(50, 5)  # 50 samples, 5 features
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(multivariate_data)

# Create a graph with nodes representing samples and edges based on proximity
G = nx.Graph()
for i in range(len(reduced_data)):
    for j in range(i + 1, len(reduced_data)):
        distance = np.linalg.norm(reduced_data[i] - reduced_data[j])
        if distance < 0.5:  # threshold for connection
            G.add_edge(i, j)

# Visualize the graph (GNN connections)
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)  # positions for all nodes
nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.title("Graph Neural Network Representation of Multivariate Dependencies")
plt.show()


# In[3]:


# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Section 1: Artistic Pattern Generation (Abstract Art using Perlin Noise)
def generate_art_pattern(size=100, scale=10):
    np.random.seed(42)
    grid_x, grid_y = np.meshgrid(np.linspace(0, 10, size), np.linspace(0, 10, size))
    noise = np.sin(grid_x * scale + np.random.rand()) + np.cos(grid_y * scale + np.random.rand())
    return noise

# Generate and visualize abstract pattern
plt.figure(figsize=(6, 6))
art_pattern = generate_art_pattern(size=200, scale=5)
plt.imshow(art_pattern, cmap='viridis')
plt.title("AI-Generated Abstract Art Pattern")
plt.axis('off')
plt.show()

# Section 2: Ethical Decision Tree Visualization (Simulating Ethical Analysis in AI Art)
# Create a simple decision tree-like structure with networkx
G = nx.DiGraph()
G.add_edges_from([
    ("Start", "Data Collection"),
    ("Data Collection", "Privacy Check"),
    ("Privacy Check", "Ethical Use"),
    ("Ethical Use", "Transparency"),
    ("Transparency", "Approved for Use"),
    ("Transparency", "Adjust Parameters"),
    ("Ethical Use", "Rejected"),
    ("Privacy Check", "Rejected")
])

# Draw the decision tree
plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=2000, font_size=10, font_weight="bold")
plt.title("Ethical Decision Tree for AI Art")
plt.show()

# Section 3: Future Trend Projection in AI Adoption in Art & Design (Growth Curve Simulation)
# Synthetic data generation for AI adoption rates
years = np.array(range(2020, 2031)).reshape(-1, 1)
adoption_rate = np.array([5, 10, 15, 20, 30, 45, 60, 70, 80, 85, 90])  # example data

# Polynomial Regression for growth curve
poly = PolynomialFeatures(degree=3)
years_poly = poly.fit_transform(years)
model = LinearRegression()
model.fit(years_poly, adoption_rate)
future_years = np.array(range(2020, 2040)).reshape(-1, 1)
future_years_poly = poly.transform(future_years)
predicted_adoption = model.predict(future_years_poly)

# Visualize adoption rate
plt.figure(figsize=(8, 6))
plt.plot(future_years, predicted_adoption, label="Predicted AI Adoption Rate", color='purple')
plt.scatter(years, adoption_rate, color='blue', label="Current Data")
plt.xlabel("Year")
plt.ylabel("Adoption Rate (%)")
plt.title("Future Trend Projection of AI Adoption in Art & Design")
plt.legend()
plt.grid(True)
plt.show()


# In[4]:


# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm

# Section 1: Generative Art using Random Walks
def generate_random_walk(size=10000):
    steps = np.random.choice([-1, 1], size=size)
    walk = np.cumsum(steps)
    return walk

# Generate and visualize generative art pattern
plt.figure(figsize=(10, 5))
random_walk = generate_random_walk()
plt.plot(random_walk, color='orange')
plt.title("Generative Art using Random Walks")
plt.xlabel("Step")
plt.ylabel("Position")
plt.grid(True)
plt.show()

# Section 2: Ethics Heatmap
# Define categories and ethical concerns
categories = ['Data Privacy', 'Bias', 'Transparency', 'Authenticity', 'Accessibility']
concerns = np.array([[8, 7, 5, 6, 3],
                     [6, 9, 5, 4, 2],
                     [5, 4, 8, 7, 6],
                     [7, 6, 3, 9, 4],
                     [4, 3, 5, 8, 7]])

# Create a heatmap for ethical concerns
plt.figure(figsize=(8, 6))
sns.heatmap(concerns, annot=True, cmap='coolwarm', xticklabels=categories, yticklabels=categories, cbar_kws={'label': 'Concern Level (1-10)'})
plt.title("Ethical Concerns Heatmap in AI Art and Design")
plt.xlabel("Ethical Categories")
plt.ylabel("Ethical Categories")
plt.show()

# Section 3: Future Readiness Radar Chart
# Define readiness scores for different dimensions
labels = np.array(['Technology', 'Creativity', 'Ethics', 'Public Perception', 'Collaboration'])
scores = np.array([8, 7, 6, 5, 6])  # Example readiness scores (1-10)

# Create radar chart
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()

# The plot is a circle, so we need to "complete the loop" and append the start
scores = np.concatenate((scores,[scores[0]]))
angles += angles[:1]

plt.figure(figsize=(8, 8))
ax = plt.subplot(111, polar=True)
ax.fill(angles, scores, color='skyblue', alpha=0.25)
ax.plot(angles, scores, color='blue', linewidth=2)

# Labels and title
ax.set_yticklabels([])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)
plt.title("Future Readiness of AI in Art and Design")
plt.show()


# In[ ]:




