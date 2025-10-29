#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Define the ethical concern categories and sample data
categories = ['Bias', 'Transparency', 'Data Privacy', 'Authenticity', 'Accessibility']
concern_levels = ['Low', 'Moderate', 'High', 'Very High']

# Simulated data: concern scores (0-100) for each category
data = np.array([
    [80, 60, 40, 90],  # Bias
    [60, 50, 30, 70],  # Transparency
    [70, 85, 60, 95],  # Data Privacy
    [55, 65, 75, 85],  # Authenticity
    [30, 45, 50, 55],  # Accessibility
])

# Convert data to a pandas DataFrame for seaborn
import pandas as pd
df = pd.DataFrame(data, index=categories, columns=concern_levels)

# Plotting the heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df, annot=True, cmap="YlOrRd", linewidths=0.5, linecolor='black', fmt="d", cbar_kws={'label': 'Concern Level'})

# Labels and title
plt.title("Ethical Concerns in AI Art and Design")
plt.xlabel("Concern Level")
plt.ylabel("Categories")

# Display the heatmap
plt.show()
 


# In[2]:


import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Define categories and sample data
categories = ['Bias', 'Transparency', 'Data Privacy', 'Authenticity', 'Accessibility']
concern_levels = ['Low', 'Moderate', 'High', 'Very High']
data = np.array([
    [80, 60, 40, 90],
    [60, 50, 30, 70],
    [70, 85, 60, 95],
    [55, 65, 75, 85],
    [30, 45, 50, 55],
])

# Convert data to DataFrame for seaborn
df = pd.DataFrame(data, index=categories, columns=concern_levels)

# Plotting the heatmap with a blue-green colormap
plt.figure(figsize=(8, 6))
sns.heatmap(df, annot=True, cmap="BuGn", linewidths=0.5, linecolor='black', fmt="d", cbar_kws={'label': 'Concern Level'})

# Labels and title
plt.title("Ethical Concerns in AI Art and Design (Cool Tone)")
plt.xlabel("Concern Level")
plt.ylabel("Categories")

plt.show()


# In[3]:


import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Define categories and sample data
categories = ['Bias', 'Transparency', 'Data Privacy', 'Authenticity', 'Accessibility']
concern_levels = ['Low', 'Moderate', 'High', 'Very High']
data = np.array([
    [80, 60, 40, 90],
    [60, 50, 30, 70],
    [70, 85, 60, 95],
    [55, 65, 75, 85],
    [30, 45, 50, 55],
])

# Convert data to DataFrame
df = pd.DataFrame(data, index=categories, columns=concern_levels)

# Plot with grayscale colormap
plt.figure(figsize=(8, 6))
sns.heatmap(df, annot=True, cmap="Greys", linewidths=0.5, linecolor='white', fmt="d", cbar_kws={'label': 'Concern Level'})

# Labels and title
plt.title("Ethical Concerns in AI Art and Design (Grayscale)")
plt.xlabel("Concern Level")
plt.ylabel("Categories")

plt.show()


# In[4]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Define categories and concern levels
categories = ['Bias', 'Transparency', 'Data Privacy', 'Authenticity', 'Accessibility']
concern_levels = ['Low', 'Moderate', 'High', 'Very High']
data = np.array([
    [80, 60, 40, 90],
    [60, 50, 30, 70],
    [70, 85, 60, 95],
    [55, 65, 75, 85],
    [30, 45, 50, 55],
])

# Plotting
plt.figure(figsize=(10, 6))
plt.title("Ethical Concerns in AI Art and Design (Circular Visuals)")
plt.xlabel("Concern Level")
plt.ylabel("Categories")
plt.xticks(ticks=np.arange(len(concern_levels)), labels=concern_levels)
plt.yticks(ticks=np.arange(len(categories)), labels=categories)

# Scatter plot
for i, category in enumerate(categories):
    for j, level in enumerate(concern_levels):
        plt.scatter(j, i, s=data[i][j] * 2, color=plt.cm.YlOrRd(data[i][j] / 100), edgecolor='black')

plt.show()


# In[5]:


import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Define categories and data
categories = ['Bias', 'Transparency', 'Data Privacy', 'Authenticity', 'Accessibility']
concern_levels = ['Low', 'Moderate', 'High', 'Very High']
data = np.array([
    [80, 60, 40, 90],
    [60, 50, 30, 70],
    [70, 85, 60, 95],
    [55, 65, 75, 85],
    [30, 45, 50, 55],
])

# Data to DataFrame
df = pd.DataFrame(data, index=categories, columns=concern_levels)

# Plot with a diverging colormap
plt.figure(figsize=(8, 6))
sns.heatmap(df, annot=True, cmap="coolwarm", linewidths=0.5, linecolor='black', fmt="d", cbar_kws={'label': 'Concern Level'})

# Labels and title
plt.title("Ethical Concerns in AI Art and Design (Diverging Colors)")
plt.xlabel("Concern Level")
plt.ylabel("Categories")

plt.show()


# In[6]:


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ethical categories and example concern levels (scale of 1 to 10)
categories = ['Bias', 'Transparency', 'Data Privacy', 'Authenticity', 'Accountability', 'Fairness']
concern_levels = [8, 7, 9, 6, 5, 7]  # Example concern levels for each category

# Create data array for the heatmap (1 row, n columns)
data = np.array([concern_levels]).reshape(1, len(concern_levels))

# Set up the color map from light yellow to dark red
cmap = sns.color_palette("YlOrRd", as_cmap=True)

# Create the plot
plt.figure(figsize=(10, 2))  # Make it wider to fit all categories clearly
ax = sns.heatmap(data, annot=True, cmap=cmap, cbar=False, linewidths=1, linecolor='black',
                 xticklabels=categories, yticklabels=['Concern Level'])

# Adjust the appearance
plt.title("Ethical Concerns in AI Art and Design", pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

# Show the heatmap
plt.show()


# In[ ]:




