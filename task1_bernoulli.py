import numpy as np
import matplotlib.pyplot as plt

# Step 1: define the probability
p = 0.74
q = 1 - p

# Step 2: set up the figure with two panels side by side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Step 3: left panel - a bar chart
labels = ['Against (X = 0)', 'For (X = 1)']
probs = [q, p]
colors = ['#c0504d', '#4f81bd']

ax1.bar(labels, probs, color=colors, edgecolor='black')
ax1.set_ylim(0, 1.0)
ax1.set_ylabel('Probability P(X = k)')
ax1.set_title('Bernoulli PMF, p = 0.74')

# write the percentage above each bar
for i, value in enumerate(probs):
    ax1.text(i, value + 0.02, f'{value*100:.0f}%',
             ha='center', fontsize=12, fontweight='bold')

# Step 4: right panel - a pie chart
ax2.pie(probs, labels=['Against 26%', 'For 74%'],
        colors=colors, startangle=90)
ax2.set_title('Proportion of probabilities')

# Step 5: save the figure as a PNG file
plt.tight_layout()
plt.savefig('task1_bernoulli.png', dpi=150)
plt.show()