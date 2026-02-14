# Braille Backend

A clean pandas plotting backend that creates beautiful terminal plots using Unicode braille characters.

## What it does

Turn your pandas data into gorgeous terminal plots with just one line of code. Perfect for quick data visualization when you don't need a GUI.

## Quick start

```python
import pandas as pd
import numpy as np

# Set the backend
pd.set_option("plotting.backend", "braille_backend_v2")

# Plot a series
pd.Series([1, 2, 3, 4, 5], name="Temperature").plot()

# Or use directly
import braille_backend_v2 as bb
x = np.linspace(0, 10, 100)
y = np.sin(x)
print(bb.quick_plot(x, y, title="Sine Wave"))
```

## Why it's better

- **Clean code** - Each component has one job
- **No bugs** - Fixed title overlap and tick positioning
- **Smart downsampling** - Keeps important visual features
- **Beautiful output** - Proper spacing and formatting
- **Easy to extend** - Add new features without breaking existing code

## Options

| Option | What it does | Default |
|--------|--------------|---------|
| `width` | Plot width in characters | 70 |
| `height` | Plot height in characters | 12 |
| `title` | Plot title | None |
| `connect` | Connect points with lines | True |

## Examples

```python
# Custom sizing
df.plot(title="My Plot", width=80, height=15)

# Scatter plot
df.plot.scatter(x='x', y='y')

# Direct API without pandas
bb.quick_plot(x_data, y_data, title="Custom Plot", width=60)
```
