#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from math import pi

# Categories and their readiness scores (Example values)
categories = ['Creativity', 'Ethics', 'Technology', 'Public Perception', 'Collaboration']
readiness_scores = [7, 5, 8, 6, 7]  # Adjust these values as needed, with scores from 0 to 10

# Number of variables we're plotting
num_vars = len(categories)

# Compute angle for each category on the radar chart
angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]
angles += angles[:1]  # Repeat the first angle at the end to close the circle

# Radar chart setup
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
ax.set_theta_offset(pi / 2)  # Rotate chart to start from top
ax.set_theta_direction(-1)

# Plot the categories and scores
readiness_scores += readiness_scores[:1]  # Repeat the first score at the end to close the loop
ax.plot(angles, readiness_scores, linewidth=2, linestyle='solid', color='purple', label='AI Readiness Level')
ax.fill(angles, readiness_scores, color='purple', alpha=0.25)

# Add labels and title
ax.set_yticklabels([])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, color='black', size=10)

# Customize grid and appearance
ax.spines['polar'].set_visible(False)
plt.title('Future Readiness of AI Across Key Dimensions', size=14, color='black', pad=20)
plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))

plt.show()


# In[2]:


import numpy as np
import matplotlib.pyplot as plt

# Categories and their readiness scores
categories = ['Creativity', 'Ethics', 'Technology', 'Public Perception', 'Collaboration']
readiness_scores = [7, 5, 8, 6, 7]  # Scores from 0 to 10

# Bar chart setup
plt.figure(figsize=(10, 5))
plt.bar(categories, readiness_scores, color='purple', alpha=0.7)
plt.ylim(0, 10)  # Set y-axis limit from 0 to 10
plt.xlabel('Categories', size=12)
plt.ylabel('Readiness Score', size=12)
plt.title('AI Readiness Level Across Key Dimensions', size=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Show the plot
plt.show()


# In[3]:


import numpy as np
import matplotlib.pyplot as plt

# Categories and their readiness scores
categories = ['Creativity', 'Ethics', 'Technology', 'Public Perception', 'Collaboration']
readiness_scores = [7, 5, 8, 6, 7]  # Scores from 0 to 10

# Line chart setup
plt.figure(figsize=(10, 5))
plt.plot(categories, readiness_scores, marker='o', color='purple', linewidth=2)
plt.ylim(0, 10)  # Set y-axis limit from 0 to 10
plt.xlabel('Categories', size=12)
plt.ylabel('Readiness Score', size=12)
plt.title('AI Readiness Level Across Key Dimensions', size=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Show the plot
plt.show()


# In[4]:


import numpy as np
import matplotlib.pyplot as plt

# Categories and their readiness scores
categories = ['Creativity', 'Ethics', 'Technology', 'Public Perception', 'Collaboration']
readiness_scores = [7, 5, 8, 6, 7]  # Scores from 0 to 10

# Pie chart setup
plt.figure(figsize=(8, 8))
plt.pie(readiness_scores, labels=categories, autopct='%1.1f%%', startangle=140, colors=plt.cm.Purples(np.linspace(0.3, 1, len(categories))))
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.title('AI Readiness Distribution Across Key Dimensions', size=14)

# Show the plot
plt.show()


# In[ ]:




