"""
Markov chain rain predictor (Bengaluru).
Run: pip install numpy pandas matplotlib requests
     python markov_rain.py

States: 0 = Dry, 1 = Rain (>= 1 mm that day)
Idea: P(tomorrow | today) only depends on today -> 2x2 transition matrix.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAIN_MM = 1.0
NAMES = ["Dry", "Rain"]

# ---------- 1. get data ----------
def load_data():
    # real daily rainfall for Bengaluru from Open-Meteo (free, no key)
    try:
        import requests
        url = ("https://archive-api.open-meteo.com/v1/archive"
               "?latitude=12.97&longitude=77.59"
               "&start_date=2015-01-01&end_date=2024-12-31"
               "&daily=precipitation_sum&timezone=Asia%2FKolkata")
        d = requests.get(url, timeout=20).json()["daily"]
        df = pd.DataFrame({"date": d["time"], "rain": d["precipitation_sum"]})
        df = df.dropna()
        print(f"Loaded REAL data: {len(df)} days")
        return df
    except Exception as e:
        print("Could not download data:", e)
    # fallback: your own CSV with columns date,rain
    try:
        df = pd.read_csv("bengaluru_rain.csv").dropna()
        print(f"Loaded CSV: {len(df)} days")
        return df
    except Exception:
        pass
    # last resort: fake data so the code still runs (DON'T present this)
    print("WARNING: using SYNTHETIC data. Replace with real data!")
    rng = np.random.default_rng(0)
    s, out = 0, []
    for _ in range(3650):
        s = int(rng.random() < (0.6 if s else 0.2))
        out.append(rng.exponential(8) if s else 0.0)
    return pd.DataFrame({"date": pd.date_range("2015-01-01", periods=3650),
                         "rain": out})

df = load_data()
states = (df["rain"].values >= RAIN_MM).astype(int)

# ---------- 2. train / test split ----------
split = int(0.8 * len(states))
train, test = states[:split], states[split:]

# ---------- 3. build transition matrix ----------
counts = np.zeros((2, 2))
for today, tomorrow in zip(train[:-1], train[1:]):
    counts[today, tomorrow] += 1
P = counts / counts.sum(axis=1, keepdims=True)

print("\nTransition matrix (row = today, col = tomorrow):")
print(pd.DataFrame(P, index=["Today Dry", "Today Rain"],
                   columns=["Tomorrow Dry", "Tomorrow Rain"]).round(3))

# ---------- 4. predict + measure error ----------
pred = [int(P[t, 1] > 0.5) for t in test[:-1]]   # predict most likely state
actual = test[1:]
acc = np.mean(np.array(pred) == actual)
baseline = np.mean(actual == 0)                  # "always say dry"
persist = np.mean(test[:-1] == actual)           # "same as today"
print(f"\nMarkov accuracy:        {acc:.1%}")
print(f"'Always dry' accuracy:  {baseline:.1%}")
print(f"'Same as today':        {persist:.1%}")

# ---------- 5. long-run behaviour ----------
# stationary distribution: pi P = pi  (left eigenvector for eigenvalue 1)
vals, vecs = np.linalg.eig(P.T)
pi = np.real(vecs[:, np.argmax(np.real(vals))])
pi = pi / pi.sum()
print(f"\nLong-run: {pi[0]:.1%} dry days, {pi[1]:.1%} rainy days")

# n-day ahead forecast: P^n
print("\nIf it rains today, P(rain) in n days:")
for n in [1, 2, 3, 5, 10]:
    print(f"  {n:>2} days: {np.linalg.matrix_power(P, n)[1, 1]:.1%}")

# ---------- 6. plots ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

im = ax[0].imshow(P, cmap="Blues", vmin=0, vmax=1)
ax[0].set_xticks([0, 1], NAMES)
ax[0].set_yticks([0, 1], NAMES)
ax[0].set_xlabel("Tomorrow")
ax[0].set_ylabel("Today")
ax[0].set_title("Transition matrix")
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, f"{P[i, j]:.2f}", ha="center", va="center",
                   fontsize=16, color="black")
plt.colorbar(im, ax=ax[0])

days = np.arange(0, 11)
start_rain = [np.linalg.matrix_power(P, n)[1, 1] for n in days]
start_dry = [np.linalg.matrix_power(P, n)[0, 1] for n in days]
ax[1].plot(days, start_rain, "o-", label="Rain today")
ax[1].plot(days, start_dry, "s-", label="Dry today")
ax[1].axhline(pi[1], ls="--", color="gray", label="Long-run average")
ax[1].set_xlabel("Days ahead")
ax[1].set_ylabel("P(rain)")
ax[1].set_title("Memory fades: forecast converges to climate average")
ax[1].legend()

plt.tight_layout()
plt.savefig("markov_rain.png", dpi=150)
plt.show()
