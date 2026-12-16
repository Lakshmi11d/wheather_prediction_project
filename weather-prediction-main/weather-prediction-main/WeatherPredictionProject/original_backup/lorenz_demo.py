"""
Lorenz system: the butterfly effect demo.
Run: pip install numpy scipy matplotlib
     python lorenz_demo.py

dx/dt = sigma * (y - x)
dy/dt = x * (rho - z) - y
dz/dt = x * y - beta * z
(x = convection speed, y = temp difference, z = vertical temp variation)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

sigma, rho, beta = 10, 28, 8 / 3

def lorenz(t, s):
    x, y, z = s
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

t_end = 40
t = np.linspace(0, t_end, 8000)

# warm-up: run 30 time units first so we start ON the attractor
# (otherwise the early error growth is slower than the real rate)
warm = solve_ivp(lorenz, (0, 30), [1.0, 1.0, 1.0], rtol=1e-9, atol=1e-9).y[:, -1]

# two starts differing by 0.001 (the "butterfly flap")
a0 = list(warm)
b0 = [warm[0] + 0.001, warm[1], warm[2]]

A = solve_ivp(lorenz, (0, t_end), a0, t_eval=t, rtol=1e-9, atol=1e-9).y
B = solve_ivp(lorenz, (0, t_end), b0, t_eval=t, rtol=1e-9, atol=1e-9).y

dist = np.linalg.norm(A - B, axis=0)

fig = plt.figure(figsize=(14, 9))

# 1. the attractor
ax1 = fig.add_subplot(2, 2, 1, projection="3d")
ax1.plot(*A, lw=0.5, color="tab:blue", label="Run A")
ax1.plot(*B, lw=0.5, color="tab:red", label="Run B")
ax1.set_title("Lorenz attractor (two runs)")
ax1.legend()

# 2. x vs time
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(t, A[0], color="tab:blue", label="Run A")
ax2.plot(t, B[0], color="tab:red", label="Run B", alpha=0.8)
ax2.set_title("x(t): same start up to 0.001, then they split")
ax2.set_xlabel("time")
ax2.legend()

# 3. error growth (log scale shows exponential growth)
ax3 = fig.add_subplot(2, 1, 2)
ax3.semilogy(t, dist, color="black")
ax3.axhline(1, ls="--", color="gray")
ax3.set_title("Distance between runs (log scale): error grows exponentially")
ax3.set_xlabel("time")
ax3.set_ylabel("distance")

plt.tight_layout()
plt.savefig("lorenz_demo.png", dpi=150)
plt.show()

# when did the forecast "fail"? (error > 1)
fail = t[np.argmax(dist > 1)]
print(f"Forecast breaks down at t = {fail:.1f}")
