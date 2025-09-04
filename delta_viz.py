import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
import math

# Define mu values
mus = np.linspace(0, 25, 100)

# Initial l value
l0 = 10

# Define the delta function
def delta(mu, l):
    return (np.exp(-mu)/l) * sum([(l-k)/math.factorial(k) * mu**k for k in range(1, l)])

def lower_bound(mu, l):
    return (l-1)/l * mu * np.exp(-mu)

def upper_bound(mu, l):
    trials = 10000
    Sj = np.random.poisson(mu, trials)
    return 1/1000 * sum(1 if 1 <= k <= l-1 else 0 for k in Sj)

# Compute initial values
deltas = np.vectorize(lambda mu: delta(mu, l0))(mus)
lower_bounds = np.vectorize(lambda mu: lower_bound(mu, l0))(mus)
upper_bounds = np.vectorize(lambda mu: upper_bound(mu, l0))(mus)

# Set up the figure and axis
fig, ax = plt.subplots()
plt.subplots_adjust(left=0.25, bottom=0.25)
[line]   = ax.plot(mus, deltas,      label=r'$\Delta_j$' + f' (l={l0})')
[lowerb] = ax.plot(mus, lower_bounds, label=r'Lower bound')
[upperb] = ax.plot(mus, upper_bounds, label=r'Upper bound')

ax.set_xlabel(r'$\mu$')
ax.set_ylabel(r'$\Delta$')
ax.legend(loc="upper right")

# Add a slider for l
ax_l = plt.axes([0.25, 0.1, 0.65, 0.03])
l_slider = Slider(ax_l, 'load: $\ell$', 2, 100, valinit=l0, valstep=1)

# Add check buttons
rax = plt.axes([0.05, 0.4, 0.15, 0.15])
check = CheckButtons(rax, ['Lower bound', 'Upper bound'], [True, True])

# Helper: rescale axes only for visible series
def rescale_axes():
    ymin, ymax = np.inf, -np.inf
    for ln in [line, lowerb, upperb]:
        if ln.get_visible():
            ydata = ln.get_ydata()
            ymin = min(ymin, np.nanmin(ydata))
            ymax = 1.05*max(ymax, np.nanmax(ydata))
    if ymin < ymax:  # update only if valid
        ax.set_ylim(ymin, ymax)

# Toggle callback
def toggle_visibility(label):
    if label == 'Lower bound':
        lowerb.set_visible(not lowerb.get_visible())
    elif label == 'Upper bound':
        upperb.set_visible(not upperb.get_visible())
    rescale_axes()
    fig.canvas.draw_idle()

check.on_clicked(toggle_visibility)

# Slider update callback
def update(val):
    l_val = int(l_slider.val)
    deltas = np.vectorize(lambda mu: delta(mu, l_val))(mus)
    lower_bounds = np.vectorize(lambda mu: lower_bound(mu, l_val))(mus)
    upper_bounds = np.vectorize(lambda mu: upper_bound(mu, l_val))(mus)

    line.set_ydata(deltas)
    lowerb.set_ydata(lower_bounds)
    upperb.set_ydata(upper_bounds)

    # Update legend label with l
    line.set_label(r'$\Delta_j$' + f' (l={l_val})')
    ax.legend(loc="upper right")

    rescale_axes()
    fig.canvas.draw_idle()

l_slider.on_changed(update)

plt.show()

#for commit git
#again






