"""
Comprehensive test suite for the redesigned braille_backend
"""

import pandas as pd
import numpy as np

# Use the new redesigned backend
import braille_backend_v2 as bb

print("=" * 90)
print("REDESIGNED BRAILLE BACKEND - TEST SUITE")
print("=" * 90)

# Set pandas backend
pd.options.plotting.backend = 'braille_backend_v2'

print("\n" + "=" * 90)
print("TEST 1: Basic Series Plot")
print("=" * 90)
series = pd.Series([1, 4, 2, 8, 5, 7, 3], name="Temperature")
series.plot()

print("\n" + "=" * 90)
print("TEST 2: Series Without Name (should have no title)")
print("=" * 90)
pd.Series([1, 2, 3, 4, 5, 4, 3, 2, 1]).plot()

print("\n" + "=" * 90)
print("TEST 3: DataFrame with Numeric Column Names (no auto-title)")
print("=" * 90)
df_numeric = pd.DataFrame([1, 2, 3, 4, 5, 6, 7, 8, 9])
df_numeric.plot()

print("\n" + "=" * 90)
print("TEST 4: Scatter Plot")
print("=" * 90)
np.random.seed(42)
scatter_df = pd.DataFrame({
    'x': np.random.randn(100) * 10,
    'y': np.random.randn(100) * 10
})
scatter_df.plot(kind='scatter', x='x', y='y')

print("\n" + "=" * 90)
print("TEST 5: Sine Wave")
print("=" * 90)
x = np.linspace(0, 4 * np.pi, 200)
y = np.sin(x)
pd.Series(y, name="sin(x)").plot(width=80, height=12)

print("\n" + "=" * 90)
print("TEST 6: Multiple Overlapping Sine Waves")
print("=" * 90)
x = np.linspace(0, 2 * np.pi, 100)
y = np.sin(x) + 0.5 * np.sin(3 * x)
pd.Series(y, name="f(x) = sin(x) + 0.5·sin(3x)").plot(width=70, height=15)

print("\n" + "=" * 90)
print("TEST 7: Random Walk (Large Dataset - 10,000 points)")
print("=" * 90)
np.random.seed(123)
large_data = pd.Series(np.random.randn(10000).cumsum(), name="Random Walk")
large_data.plot(height=14, width=75)

print("\n" + "=" * 90)
print("TEST 8: Exponential Growth")
print("=" * 90)
x = np.linspace(0, 5, 100)
y = np.exp(x / 2)
pd.Series(y, name="e^(x/2)").plot(height=12, width=70)

print("\n" + "=" * 90)
print("TEST 9: Custom Title and Size")
print("=" * 90)
df = pd.DataFrame({
    'time': np.arange(50),
    'speed': np.random.randn(50).cumsum() + 50
})
df.plot(x='time', y='speed', title="Vehicle Speed Over Time", width=60, height=10)

print("\n" + "=" * 90)
print("TEST 10: Noisy Data with Outliers")
print("=" * 90)
np.random.seed(999)
x = np.arange(100)
y = np.sin(x / 10) * 10 + np.random.randn(100) * 2
# Add some outliers
y[20] = 50
y[50] = -45
y[80] = 40
pd.Series(y, name="Noisy Sine + Outliers").plot(width=70, height=14)

print("\n" + "=" * 90)
print("TEST 11: Step Function")
print("=" * 90)
x = np.arange(100)
y = np.floor(x / 10) * 5
pd.Series(y, name="Step Function").plot(height=10)

print("\n" + "=" * 90)
print("TEST 12: Scatter Plot - Correlation Pattern")
print("=" * 90)
np.random.seed(42)
n = 80
x = np.random.randn(n) * 5
y = 2 * x + np.random.randn(n) * 3 + 10
scatter_df = pd.DataFrame({'x': x, 'y': y})
scatter_df.plot.scatter(x='x', y='y', title="Correlation Example", width=65, height=12)

print("\n" + "=" * 90)
print("TEST 13: Empty/Single Point Edge Cases")
print("=" * 90)
print("Empty series:")
pd.Series([]).plot(title="Empty Data", height=8)

print("\nSingle point:")
pd.Series([42]).plot(title="Single Point", height=8)

print("\n" + "=" * 90)
print("TEST 14: Direct API (non-pandas)")
print("=" * 90)
print("Using quick_plot function:")
x = np.linspace(0, 10, 100)
y = np.cos(x) * np.exp(-x / 10)
print(bb.quick_plot(x, y, title="Damped Cosine", width=70, height=12))

print("\n" + "=" * 90)
print("TEST 15: Comparison - Connect vs Scatter Mode")
print("=" * 90)
x = np.linspace(0, 10, 30)
y = np.sin(x)
df_comp = pd.DataFrame({'x': x, 'y': y})

print("Connected line plot:")
df_comp.plot(x='x', y='y', title="Connected", height=10, width=70)

print("\nScatter (unconnected):")
df_comp.plot.scatter(x='x', y='y', title="Scatter", height=10, width=70)

def f(t):
    return np.exp(-t) * np.cos(2*np.pi*t)

t1 = np.arange(0.0, 5.0, 0.1)
t2 = np.arange(0.0, 5.0, 0.02)

print(bb.quick_plot(t1, f(t1)))