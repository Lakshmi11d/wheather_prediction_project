"""
Season-wise Markov chain rain predictor (Bengaluru).
Run: pip install numpy pandas matplotlib requests
     python markov_seasonal.py

One 2x2 matrix per season instead of one for the whole year.
States: 0 = Dry, 1 = Rain (>= 1 mm)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAIN_MM = 1.0
SEASONS = {
    "Winter (Dec-Feb)": [12, 1, 2],
    "Summer (Mar-May)": [3, 4, 5],
    "Monsoon (Jun-Sep)": [6, 7, 8, 9],
    "Post-monsoon (Oct-Nov)": [10, 11],
}

def season_of(month):
    for name, months in SEASONS.items():
        if month in months:
            return name

# ---------- 1. data ----------
def load_data():
    try:
        import requests
        url = ("https://archive-api.open-meteo.com/v1/archive"
               "?latitude=12.97&longitude=77.59"
               "&start_date=2015-01-01&end_date=2024-12-31"
               "&daily=precipitation_sum&timezone=Asia%2FKolkata")
        d = requests.get(url, timeout=20).json()["daily"]
        df = pd.DataFrame({"date": d["time"], "rain": d["precipitation_sum"]})
        print(f"Loaded REAL data: {len(df.dropna())} days")
        return df.dropna()
    except Exception as e:
        print("Could not download data:", e)
    try:
        df = pd.read_csv("bengaluru_rain.csv").dropna()
        print(f"Loaded CSV: {len(df)} days")
        return df
    except Exception:
        pass
    print("WARNING: SYNTHETIC data. Replace with real data before presenting!")
    rng = np.random.default_rng(0)
    s, out = 0, []
    for _ in range(3650):
        s = int(rng.random() < (0.6 if s else 0.2))
        out.append(rng.exponential(8) if s else 0.0)
    return pd.DataFrame({"date": pd.date_range("2015-01-01", periods=3650),
                         "rain": out})

df = load_data()
df["date"] = pd.to_datetime(df["date"])
df["state"] = (df["rain"] >= RAIN_MM).astype(int)
df["season"] = df["date"].dt.month.map(season_of)

# ---------- 2. split by time ----------
split = int(0.8 * len(df))
train, test = df.iloc[:split], df.iloc[split:]

def build_matrix(states):
    c = np.ones((2, 2)) * 0.5            # tiny smoothing so no row is empty
    for a, b in zip(states[:-1], states[1:]):
        c[a, b] += 1
    return c / c.sum(axis=1, keepdims=True)

# one global matrix + one per season
P_all = build_matrix(train["state"].values)
P_season = {}
for name in SEASONS:
    # use consecutive days only inside the season
    s = train[train["season"] == name]
    states = s["state"].values
    dates = s["date"].values
    c = np.ones((2, 2)) * 0.5
    for i in range(len(states) - 1):
        if (dates[i + 1] - dates[i]) == np.timedelta64(1, "D"):
            c[states[i], states[i + 1]] += 1
    P_season[name] = c / c.sum(axis=1, keepdims=True)

# ---------- 3. print matrices ----------
print("\nP(rain tomorrow | today):")
print(f"{'':<24}{'if dry today':>14}{'if rain today':>15}")
print(f"{'Whole year':<24}{P_all[0,1]:>14.2f}{P_all[1,1]:>15.2f}")
for name, P in P_season.items():
    print(f"{name:<24}{P[0,1]:>14.2f}{P[1,1]:>15.2f}")

# ---------- 4. compare accuracy ----------
# Brier score = mean (predicted prob - actual)^2, lower is better.
# Better than plain accuracy for rare events like rain.
t = test.reset_index(drop=True)
p_global, p_seasonal, actual = [], [], []
for i in range(len(t) - 1):
    today = t.loc[i, "state"]
    p_global.append(P_all[today, 1])
    p_seasonal.append(P_season[t.loc[i, "season"]][today, 1])
    actual.append(t.loc[i + 1, "state"])
p_global, p_seasonal, actual = map(np.array, (p_global, p_seasonal, actual))

brier_g = np.mean((p_global - actual) ** 2)
brier_s = np.mean((p_seasonal - actual) ** 2)
acc_g = np.mean((p_global > 0.5) == actual)
acc_s = np.mean((p_seasonal > 0.5) == actual)
print(f"\nBrier score  whole-year: {brier_g:.4f}   season-wise: {brier_s:.4f}  (lower = better)")
print(f"Accuracy     whole-year: {acc_g:.1%}   season-wise: {acc_s:.1%}")

# ---------- 5. long-run rainy-day share per season ----------
def stationary(P):
    vals, vecs = np.linalg.eig(P.T)
    v = np.real(vecs[:, np.argmax(np.real(vals))])
    return v / v.sum()

print("\nLong-run share of rainy days (stationary distribution):")
for name, P in P_season.items():
    print(f"  {name:<24}{stationary(P)[1]:.1%}")

# ---------- 6. plot ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

names = list(SEASONS)
x = np.arange(len(names))
axes[0].bar(x - 0.2, [P_season[n][0, 1] for n in names], 0.4, label="Dry today")
axes[0].bar(x + 0.2, [P_season[n][1, 1] for n in names], 0.4, label="Rain today")
axes[0].set_xticks(x, [n.split(" ")[0] for n in names])
axes[0].set_ylabel("P(rain tomorrow)")
axes[0].set_title("Rain chance depends heavily on the season")
axes[0].legend()

for name in names:
    P = P_season[name]
    axes[1].plot(range(11), [np.linalg.matrix_power(P, n)[1, 1] for n in range(11)],
                 "o-", label=name.split(" ")[0])
axes[1].set_xlabel("Days ahead (given rain today)")
axes[1].set_ylabel("P(rain)")
axes[1].set_title("Each season forgets today at its own speed")
axes[1].legend()

plt.tight_layout()
plt.savefig("markov_seasonal.png", dpi=150)
plt.show()
