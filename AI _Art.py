#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.decomposition import PCA
import networkx as nx

# Step 1: Synthetic Data Generation with GAN
# Synthetic data example: Generate a simple Gaussian data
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

# Step 2: Anomaly Detection in Time Series with Quantile LSTM
# Generating synthetic time series data
time_series_data = np.sin(np.linspace(0, 100, 1000)) + np.random.normal(0, 0.1, 1000)

# Prepare data for LSTM (reshape for input shape)
X = np.array([time_series_data[i:i+10] for i in range(len(time_series_data) - 10)])
y = np.array([time_series_data[i+10] for i in range(len(time_series_data) - 10)])

# LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X.reshape(-1, 10, 1), y, epochs=10, verbose=1)

# Predict anomalies (based on error threshold)
predicted = model.predict(X.reshape(-1, 10, 1))
errors = np.abs(predicted.flatten() - y)
anomaly_threshold = np.percentile(errors, 95)
anomalies = errors > anomaly_threshold

# Plot anomalies
plt.figure(figsize=(10, 6))
plt.plot(time_series_data, label="Time Series Data")
plt.scatter(range(10, len(time_series_data)), anomalies * time_series_data[10:], color='red', label="Anomalies")
plt.legend()
plt.title("Anomaly Detection in Time Series")
plt.show()

# Step 3: Graph Neural Networks (GNNs) for Multivariate Dependency Detection
# Sample multivariate data (PCA for dimension reduction)
multivariate_data = np.random.rand(50, 5)  # 50 samples, 5 features
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(multivariate_data)

# Create a graph (nodes as samples, edges based on proximity)
G = nx.Graph()
for i in range(len(reduced_data)):
    for j in range(i+1, len(reduced_data)):
        distance = np.linalg.norm(reduced_data[i] - reduced_data[j])
        if distance < 0.5:  # threshold for connection
            G.add_edge(i, j)

# Visualize the GNN connections
plt.figure(figsize=(8, 6))
nx.draw(G, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.title("Graph Neural Network Representation of Multivariate Dependencies")
plt.show()


# In[3]:


# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.decomposition import PCA
import networkx as nx

# Step 1: Synthetic Data Generation with GAN
# Synthetic data example: Generate a simple Gaussian data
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

# Step 2: Anomaly Detection in Time Series with Quantile LSTM
# Generating synthetic time series data
time_series_data = np.sin(np.linspace(0, 100, 1000)) + np.random.normal(0, 0.1, 1000)

# Prepare data for LSTM (reshape for input shape)
X = np.array([time_series_data[i:i+10] for i in range(len(time_series_data) - 10)])
y = np.array([time_series_data[i+10] for i in range(len(time_series_data) - 10)])

# LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X.reshape(-1, 10, 1), y, epochs=10, verbose=1)

# Predict anomalies (based on error threshold)
predicted = model.predict(X.reshape(-1, 10, 1))
errors = np.abs(predicted.flatten() - y)
anomaly_threshold = np.percentile(errors, 95)
anomalies = errors > anomaly_threshold

# Plot anomalies
plt.figure(figsize=(10, 6))
plt.plot(time_series_data, label="Time Series Data")
plt.scatter(range(10, len(time_series_data)), anomalies * time_series_data[10:], color='red', label="Anomalies")
plt.legend()
plt.title("Anomaly Detection in Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# Step 3: Graph Neural Networks (GNNs) for Multivariate Dependency Detection
# Sample multivariate data (PCA for dimension reduction)
multivariate_data = np.random.rand(50, 5)  # 50 samples, 5 features
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(multivariate_data)

# Create a graph (nodes as samples, edges based on proximity)
G = nx.Graph()
for i in range(len(reduced_data)):
    for j in range(i + 1, len(reduced_data)):
        distance = np.linalg.norm(reduced_data[i] - reduced_data[j])
        if distance < 0.5:  # threshold for connection
            G.add_edge(i, j)

# Visualize the GNN connections
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)  # positions for all nodes
nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.title("Graph Neural Network Representation of Multivariate Dependencies")
plt.show()


# In[4]:


# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.decomposition import PCA
import networkx as nx

# Step 1: Synthetic Data Generation with GAN
# Synthetic data example: Generate a simple Gaussian data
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

# Step 2: Anomaly Detection in Time Series with Quantile LSTM
# Generating synthetic time series data
time_series_data = np.sin(np.linspace(0, 100, 1000)) + np.random.normal(0, 0.1, 1000)

# Prepare data for LSTM (reshape for input shape)
X = np.array([time_series_data[i:i+10] for i in range(len(time_series_data) - 10)])
y = np.array([time_series_data[i+10] for i in range(len(time_series_data) - 10)])

# LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X.reshape(-1, 10, 1), y, epochs=10, verbose=1)

# Predict anomalies (based on error threshold)
predicted = model.predict(X.reshape(-1, 10, 1))
errors = np.abs(predicted.flatten() - y)
anomaly_threshold = np.percentile(errors, 95)
anomalies = errors > anomaly_threshold

# Plot anomalies
plt.figure(figsize=(10, 6))
plt.plot(time_series_data, label="Time Series Data")
plt.scatter(range(10, len(time_series_data)), anomalies * time_series_data[10:], color='red', label="Anomalies")
plt.legend()
plt.title("Anomaly Detection in Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# Step 3: Graph Neural Networks (GNNs) for Multivariate Dependency Detection
# Sample multivariate data (PCA for dimension reduction)
multivariate_data = np.random.rand(50, 5)  # 50 samples, 5 features
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(multivariate_data)

# Create a graph (nodes as samples, edges based on proximity)
G = nx.Graph()
for i in range(len(reduced_data)):
    for j in range(i + 1, len(reduced_data)):
        distance = np.linalg.norm(reduced_data[i] - reduced_data[j])
        if distance < 0.5:  # threshold for connection
            G.add_edge(i, j)

# Visualize the GNN connections
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)  # positions for all nodes
nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.title("Graph Neural Network Representation of Multivariate Dependencies")
plt.show()


# In[5]:


# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.decomposition import PCA
import networkx as nx

# Step 1: Synthetic Data Generation with GAN
# Synthetic data example: Generate a simple Gaussian data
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

# Step 2: Anomaly Detection in Time Series with Quantile LSTM
# Generating synthetic time series data
time_series_data = np.sin(np.linspace(0, 100, 1000)) + np.random.normal(0, 0.1, 1000)

# Prepare data for LSTM (reshape for input shape)
X = np.array([time_series_data[i:i+10] for i in range(len(time_series_data) - 10)])
y = np.array([time_series_data[i+10] for i in range(len(time_series_data) - 10)])

# LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X.reshape(-1, 10, 1), y, epochs=10, verbose=1)

# Predict anomalies (based on error threshold)
predicted = model.predict(X.reshape(-1, 10, 1))
errors = np.abs(predicted.flatten() - y)
anomaly_threshold = np.percentile(errors, 95)
anomalies = errors > anomaly_threshold

# Plot anomalies
plt.figure(figsize=(10, 6))
plt.plot(time_series_data, label="Time Series Data")
plt.scatter(range(10, len(time_series_data)), anomalies * time_series_data[10:], color='red', label="Anomalies")
plt.legend()
plt.title("Anomaly Detection in Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# Step 3: Graph Neural Networks (GNNs) for Multivariate Dependency Detection
# Sample multivariate data (PCA for dimension reduction)
multivariate_data = np.random.rand(50, 5)  # 50 samples, 5 features
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(multivariate_data)

# Create a graph (nodes as samples, edges based on proximity)
G = nx.Graph()
for i in range(len(reduced_data)):
    for j in range(i + 1, len(reduced_data)):
        distance = np.linalg.norm(reduced_data[i] - reduced_data[j])
        if distance < 0.5:  # threshold for connection
            G.add_edge(i, j)

# Visualize the GNN connections
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)  # positions for all nodes
nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.title("Graph Neural Network Representation of Multivariate Dependencies")
plt.show()


# In[6]:


# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.decomposition import PCA
import networkx as nx

# Step 1: Synthetic Data Generation
# Synthetic data example: Generate a simple Gaussian data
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
# Generating synthetic time series data
time_series_data = np.sin(np.linspace(0, 100, 1000)) + np.random.normal(0, 0.1, 1000)

# Prepare data for LSTM (reshape for input shape)
X = np.array([time_series_data[i:i+10] for i in range(len(time_series_data) - 10)])
y = np.array([time_series_data[i+10] for i in range(len(time_series_data) - 10)])

# Reshape X for LSTM
X = X.reshape(-1, 10, 1)

# LSTM model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X.shape[1], 1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=10, verbose=1)

# Predict anomalies (based on error threshold)
predicted = model.predict(X)
errors = np.abs(predicted.flatten() - y)
anomaly_threshold = np.percentile(errors, 95)
anomalies = errors > anomaly_threshold

# Plot anomalies
plt.figure(figsize=(10, 6))
plt.plot(time_series_data, label="Time Series Data")
plt.scatter(range(10, len(time_series_data)), anomalies * time_series_data[10:], color='red', label="Anomalies")
plt.legend()
plt.title("Anomaly Detection in Time Series")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()

# Step 3: Graph Neural Networks (GNNs) for Multivariate Dependency Detection
# Sample multivariate data (PCA for dimension reduction)
multivariate_data = np.random.rand(50, 5)  # 50 samples, 5 features
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(multivariate_data)

# Create a graph (nodes as samples, edges based on proximity)
G = nx.Graph()
for i in range(len(reduced_data)):
    for j in range(i + 1, len(reduced_data)):
        distance = np.linalg.norm(reduced_data[i] - reduced_data[j])
        if distance < 0.5:  # threshold for connection
            G.add_edge(i, j)

# Visualize the GNN connections
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)  # positions for all nodes
nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.title("Graph Neural Network Representation of Multivariate Dependencies")
plt.show()


# In[ ]:


import numpy as np
import pandas as pd
print("Numpy version:", np.__version__)
print("Pandas version:", pd.__version__)

