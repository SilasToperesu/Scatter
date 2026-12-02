import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Sample data
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)  # Reshape for sklearn
y = np.array([2.1, 3.9, 6.2, 8.1, 9.8, 12.2, 14.1, 16.0, 18.2, 20.1])

# Create and fit the model
model = LinearRegression()
model.fit(x, y)

# Get predictions
y_pred = model.predict(x)

# Extract slope and intercept
slope = model.coef_[0]
intercept = model.intercept_
r_squared = r2_score(y, y_pred)

# Generate points for the line
line_x = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
line_y = model.predict(line_x)

# Create the plot
plt.figure(figsize=(10, 6))
plt.scatter(x, y, color='blue', alpha=0.6, s=50, label='Data points')
plt.plot(line_x, line_y, color='red', linewidth=2, label='Line of best fit')

# Add equation and R-squared
equation_text = f'y = {slope:.2f}x + {intercept:.2f}\nR² = {r_squared:.3f}'
plt.text(0.05, 0.95, equation_text, transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.xlabel('X values')
plt.ylabel('Y values')
plt.title('Scatter Plot with Line of Best Fit (using sklearn)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()