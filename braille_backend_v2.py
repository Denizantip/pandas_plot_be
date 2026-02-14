"""
Usage:
    import pandas as pd
    pd.set_option("plotting.backend", "braille_backend")
    
    # Simple plots
    pd.Series([1, 2, 3, 4, 5]).plot()
    df.plot(x='time', y='value')
    df.plot.scatter(x='x', y='y')
    
    # Customization
    df.plot(title="My Plot", width=80, height=15)
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd


# ============================================================================
# Core Braille Rendering
# ============================================================================

class BrailleCanvas:
    """A canvas for drawing with braille characters (2x4 dots per char)."""
    
    # Braille Unicode: U+2800 + bit pattern
    # Dots numbered: 1 4    Bit values: 1   8
    #                2 5                 2  16
    #                3 6                 4  32
    #                7 8                64 128
    
    DOT_MAP = np.array([
        [0x01, 0x08],  # Row 0: dots 1,4
        [0x02, 0x10],  # Row 1: dots 2,5
        [0x04, 0x20],  # Row 2: dots 3,6
        [0x40, 0x80],  # Row 3: dots 7,8
    ], dtype=np.uint16)
    
    def __init__(self, width: int, height: int):
        """Create a canvas of width x height characters."""
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=np.uint16)
    
    def plot_pixel(self, x: int, y: int):
        """Set a single pixel (in 2x4 braille coordinate system)."""
        char_x, char_y = x // 2, y // 4
        if 0 <= char_x < self.width and 0 <= char_y < self.height:
            dot_x, dot_y = x % 2, y % 4
            self.grid[char_y, char_x] |= self.DOT_MAP[dot_y, dot_x]
    
    def plot_line(self, x0: int, y0: int, x1: int, y1: int):
        """Draw a line using Bresenham's algorithm."""
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        
        x, y = x0, y0
        while True:
            self.plot_pixel(x, y)
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
    
    def render(self) -> list[str]:
        """Convert grid to braille characters."""
        return [''.join(chr(0x2800 + cell) for cell in row) for row in self.grid]


# ============================================================================
# Data Processing
# ============================================================================

def clean_data(xs, ys) -> Tuple[np.ndarray, np.ndarray]:
    """Remove non-finite values from data."""
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def compute_bounds(data: np.ndarray, padding: float = 0.05) -> Tuple[float, float]:
    """Compute data bounds with padding."""
    if len(data) == 0:
        return 0.0, 1.0
    
    vmin, vmax = float(np.min(data)), float(np.max(data))
    
    if vmin == vmax:
        return vmin - 0.5, vmax + 0.5
    
    margin = (vmax - vmin) * padding
    return vmin - margin, vmax + margin


def downsample_data(x: np.ndarray, y: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Downsample data while preserving visual features (peaks/valleys)."""
    if len(x) <= max_points:
        return x, y
    
    # Use LTTB (Largest Triangle Three Buckets) inspired approach
    # Keep first and last points
    result_x = [x[0]]
    result_y = [y[0]]
    
    # Calculate bucket size
    bucket_size = (len(x) - 2) / (max_points - 2)
    
    for i in range(1, max_points - 1):
        # Calculate bucket range
        start = int((i - 1) * bucket_size) + 1
        end = int(i * bucket_size) + 1
        
        if start >= end or end > len(x):
            continue
        
        # Find point with maximum distance to create largest triangle
        bucket_x = x[start:end]
        bucket_y = y[start:end]
        
        # Simple approach: alternate between min and max in y
        if i % 2 == 0:
            idx = start + np.argmax(bucket_y)
        else:
            idx = start + np.argmin(bucket_y)
        
        result_x.append(x[idx])
        result_y.append(y[idx])
    
    result_x.append(x[-1])
    result_y.append(y[-1])
    
    return np.array(result_x), np.array(result_y)


def map_to_canvas(x: np.ndarray, y: np.ndarray, 
                  canvas_width: int, canvas_height: int,
                  x_bounds: Tuple[float, float], 
                  y_bounds: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Map data coordinates to canvas pixel coordinates."""
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    
    # Map to [0, 1]
    x_norm = (x - x_min) / (x_max - x_min) if x_max > x_min else np.zeros_like(x)
    y_norm = (y - y_min) / (y_max - y_min) if y_max > y_min else np.zeros_like(y)
    
    # Map to canvas coordinates (note: y is flipped)
    pixel_x = np.clip(x_norm * (canvas_width * 2 - 1), 0, canvas_width * 2 - 1).astype(int)
    pixel_y = np.clip((1 - y_norm) * (canvas_height * 4 - 1), 0, canvas_height * 4 - 1).astype(int)
    
    return pixel_x, pixel_y


# ============================================================================
# Plot Formatting
# ============================================================================

@dataclass
class PlotStyle:
    """Configuration for plot appearance."""
    width: int = 70
    height: int = 12
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    show_axes: bool = True
    show_legend: bool = False
    connect_points: bool = True


def format_number(value: float, width: int = 8) -> str:
    """Format number to fit in given width."""
    # Try different formats
    for fmt in [f'{{:.{width-2}g}}', '{:.2e}', '{:.1e}', '{:.0e}']:
        s = fmt.format(value)
        if len(s) <= width:
            return s.rjust(width)
    return f'{value:.0e}'.rjust(width)[-width:]


def create_axis_labels(vmin: float, vmax: float, num_ticks: int = 5) -> list[Tuple[float, str]]:
    """Generate nice axis labels."""
    if num_ticks < 2:
        return [(vmin, format_number(vmin))]
    
    ticks = []
    for i in range(num_ticks):
        value = vmin + (vmax - vmin) * i / (num_ticks - 1)
        ticks.append((value, format_number(value, width=9).strip()))
    
    return ticks


class PlotFrame:
    """Handles the border and labels around a plot."""
    
    def __init__(self, style: PlotStyle):
        self.style = style
        self.y_label_width = 10
    
    def wrap(self, canvas_lines: list[str], 
             x_bounds: Tuple[float, float], 
             y_bounds: Tuple[float, float]) -> str:
        """Add border, title, and axis labels to canvas."""
        
        w = self.style.width
        h = self.style.height
        lw = self.y_label_width
        
        # Create y-axis labels
        y_ticks = create_axis_labels(y_bounds[0], y_bounds[1], num_ticks=min(h, 5))
        y_tick_rows = {}
        for i, (value, label) in enumerate(y_ticks):
            # Map tick value to row
            frac = (value - y_bounds[0]) / (y_bounds[1] - y_bounds[0]) if y_bounds[1] > y_bounds[0] else 0
            row = int((1 - frac) * (h - 1))  # Flip y-axis
            y_tick_rows[row] = label.rjust(lw - 1) + ' '
        
        # Top border with optional title
        top_border = '┌' + ('─' * w) + '┐'
        if self.style.title:
            title = self.style.title[:w]  # Truncate if too long
            padding = (w - len(title)) // 2
            top_border = '┌' + ('─' * padding) + title + ('─' * (w - padding - len(title))) + '┐'
        
        # Add y-label space
        top_line = (' ' * lw) + top_border
        
        # Middle section with plot
        middle_lines = []
        for row_idx, canvas_row in enumerate(canvas_lines):
            y_label = y_tick_rows.get(row_idx, ' ' * lw)
            border = '┤' if row_idx in y_tick_rows else '│'
            middle_lines.append(f'{y_label}{border}{canvas_row}│')
        
        # Bottom border with x-axis ticks
        x_ticks = create_axis_labels(x_bounds[0], x_bounds[1], num_ticks=min(w // 12, 7))
        bottom_border = list('└' + ('─' * w) + '┘')
        x_labels = [' '] * (w + 2)
        
        for value, label in x_ticks:
            # Map tick value to column
            frac = (value - x_bounds[0]) / (x_bounds[1] - x_bounds[0]) if x_bounds[1] > x_bounds[0] else 0
            col = int(frac * (w - 1))
            
            # Add tick mark
            bottom_border[col + 1] = '┬'
            
            # Add label (centered under tick)
            label_start = max(0, col + 1 - len(label) // 2)
            for i, char in enumerate(label):
                pos = label_start + i
                if 0 <= pos < len(x_labels):
                    x_labels[pos] = char
        
        bottom_line = (' ' * lw) + ''.join(bottom_border)
        x_label_line = (' ' * lw) + ' ' + ''.join(x_labels).rstrip()
        
        # Combine all parts
        result = [top_line] + middle_lines + [bottom_line, x_label_line]
        return '\n'.join(result)


# ============================================================================
# Main Plot Function
# ============================================================================

def create_plot(x_data, y_data, style: PlotStyle, scatter: bool = False) -> str:
    """Create a complete braille plot."""
    
    # Clean data
    x, y = clean_data(x_data, y_data)
    
    if len(x) == 0:
        # Empty plot
        canvas = BrailleCanvas(style.width, style.height)
        frame = PlotFrame(style)
        return frame.wrap(canvas.render(), (0, 1), (0, 1))
    
    # Compute bounds
    x_bounds = compute_bounds(x)
    y_bounds = compute_bounds(y)
    
    # Downsample if needed
    max_points = style.width * 2 if scatter else style.width * 4
    if style.connect_points and len(x) > max_points:
        x, y = downsample_data(x, y, max_points)
    
    # Create canvas
    canvas = BrailleCanvas(style.width, style.height)
    
    # Map to pixel coordinates
    pixel_x, pixel_y = map_to_canvas(x, y, style.width, style.height, x_bounds, y_bounds)
    
    # Draw points
    if scatter or not style.connect_points:
        # Scatter plot - just plot points
        for px, py in zip(pixel_x, pixel_y):
            canvas.plot_pixel(px, py)
    else:
        # Line plot - connect points
        for i in range(len(pixel_x) - 1):
            canvas.plot_line(pixel_x[i], pixel_y[i], pixel_x[i+1], pixel_y[i+1])
    
    # Add frame and return
    frame = PlotFrame(style)
    return frame.wrap(canvas.render(), x_bounds, y_bounds)


# ============================================================================
# Pandas Backend Interface
# ============================================================================

def plot(data, kind: str = "line", **kwargs):
    """
    Pandas plotting backend entry point.
    
    Args:
        data: pandas Series or DataFrame
        kind: 'line' or 'scatter'
        **kwargs: width, height, title, x, y, etc.
    """
    
    # Extract style options
    style = PlotStyle(
        width=kwargs.pop('width', kwargs.pop('width_chars', 70)),
        height=kwargs.pop('height', kwargs.pop('height_chars', 12)),
        title=kwargs.pop('title', None),
        connect_points=kwargs.pop('connect', True),
    )
    
    is_scatter = kind.lower() in ('scatter', 'scatterplot')
    
    # Handle pandas Series
    if isinstance(data, pd.Series):
        y_data = pd.to_numeric(data, errors='coerce').values
        x_data = np.arange(len(y_data))
        
        # Auto-title from series name (if not numeric)
        if style.title is None and data.name is not None:
            if not isinstance(data.name, (int, np.integer)):
                style.title = str(data.name)
        
        plot_str = create_plot(x_data, y_data, style, scatter=is_scatter)
        print(plot_str)
        return None
    
    # Handle pandas DataFrame
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected pandas Series or DataFrame")
    
    x_col = kwargs.pop('x', None)
    y_col = kwargs.pop('y', None)
    
    # For scatter plots, x and y are required
    if is_scatter:
        if x_col is None or y_col is None:
            raise ValueError("Scatter plot requires x and y parameters")
        
        x_data = pd.to_numeric(data[x_col], errors='coerce').values
        y_data = pd.to_numeric(data[y_col], errors='coerce').values
        
        if style.title is None:
            style.title = f"{y_col} vs {x_col}"
    
    else:
        # Line plot - determine columns
        if y_col and y_col in data.columns:
            col_name = y_col
        else:
            # Find first numeric column
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                raise ValueError("No numeric columns found")
            col_name = numeric_cols[0]
        
        y_data = pd.to_numeric(data[col_name], errors='coerce').values
        
        if x_col and x_col in data.columns:
            x_data = pd.to_numeric(data[x_col], errors='coerce').values
        else:
            x_data = np.arange(len(y_data))
        
        # Auto-title (but not for numeric column names like 0, 1, 2)
        if style.title is None and not isinstance(col_name, (int, np.integer)):
            style.title = str(col_name)
    
    plot_str = create_plot(x_data, y_data, style, scatter=is_scatter)
    print(plot_str)
    return None


# ============================================================================
# Alternative direct API (bonus)
# ============================================================================

def quick_plot(x, y=None, title=None, width=70, height=12, scatter=False):
    """Quick plotting function for non-pandas usage."""
    if y is None:
        y = x
        x = np.arange(len(y))
    
    style = PlotStyle(width=width, height=height, title=title)
    return create_plot(x, y, style, scatter=scatter)
