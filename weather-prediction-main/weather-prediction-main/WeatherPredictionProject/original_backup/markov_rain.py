
"""
Weather Prediction Using Mathematics
Model 1: Markov Chain Rainfall Predictor

Location: Bengaluru
Data: Historical daily rainfall (2015-2024)
States: 0 = Dry, 1 = Rain (>= 1 mm)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

# -------------------- SETTINGS --------------------

RAIN_MM = 1.0
ALPHA = 1.0

LATITUDE = 12.97
LONGITUDE = 77.59

START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

NAMES = ["Dry", "Rain"]


# -------------------- 1. LOAD WEATHER DATA --------------------

def load_data():

    try:
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={LATITUDE}&longitude={LONGITUDE}"
            f"&start_date={START_DATE}&end_date={END_DATE}"
            "&daily=precipitation_sum"
            "&timezone=Asia%2FKolkata"
        )

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        data = response.json()["daily"]

        df = pd.DataFrame({
            "date": data["time"],
            "rain": data["precipitation_sum"]
        })

        print("Loaded REAL weather data from Open-Meteo.")

    except Exception as error:

        print("Online data download failed:", error)
        print("Trying local CSV file...")

        try:
            df = pd.read_csv("bengaluru_rain.csv")

            if not {"date", "rain"}.issubset(df.columns):
                raise ValueError(
                    "CSV must contain date and rain columns."
                )

            print("Loaded weather data from CSV.")

        except Exception as csv_error:
            raise RuntimeError(
                "Could not load real weather data. "
                "Check your internet or provide bengaluru_rain.csv."
            ) from csv_error

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["rain"] = pd.to_numeric(df["rain"], errors="coerce")

    df = df.dropna(subset=["date", "rain"])
    df = df.sort_values("date")
    df = df.drop_duplicates(subset="date")
    df = df.reset_index(drop=True)

    if (df["rain"] < 0).any():
        raise ValueError("Rainfall cannot be negative.")

    if len(df) < 100:
        raise ValueError("Not enough historical weather data.")

    print(f"Total valid observations: {len(df)} days")

    return df


# -------------------- 2. DEFINE WEATHER STATES --------------------

df = load_data()

df["state"] = (df["rain"] >= RAIN_MM).astype(int)

print("\nWeather states:")
print("0 = Dry day")
print("1 = Rainy day (rainfall >= 1 mm)")


# -------------------- 3. TRAIN / TEST SPLIT --------------------

split = int(0.8 * len(df))

print("\nData division:")
print(f"Training observations: {split}")
print(f"Testing observations: {len(df) - split}")

# First 80% = Training
# Last 20% = Testing

train = df.iloc[:split]
test = df.iloc[split:]


# -------------------- 4. BUILD TRANSITION MATRIX --------------------

def build_transition_matrix(data, alpha=1.0):

    counts = np.full((2, 2), alpha)

    states = data["state"].values
    dates = data["date"].values

    for i in range(len(states) - 1):

        # Only consider consecutive days
        if dates[i + 1] - dates[i] == np.timedelta64(1, "D"):

            today = states[i]
            tomorrow = states[i + 1]

            counts[today, tomorrow] += 1

    probabilities = counts / counts.sum(axis=1, keepdims=True)

    return probabilities


P = build_transition_matrix(train, ALPHA)


# -------------------- 5. DISPLAY TRANSITION MATRIX --------------------

print("\nTRANSITION PROBABILITY MATRIX")
print("--------------------------------")

print(pd.DataFrame(
    P,
    index=["Today: Dry", "Today: Rain"],
    columns=["Tomorrow: Dry", "Tomorrow: Rain"]
).round(4))

print("\nProbability of rain tomorrow:")

print(f"If today is dry:  {P[0, 1] * 100:.2f}%")
print(f"If today is rainy: {P[1, 1] * 100:.2f}%")


# -------------------- 6. TEST THE MODEL --------------------

probabilities = []
actual = []
today_states = []

for i in range(split, len(df) - 1):

    today = df.iloc[i]
    tomorrow = df.iloc[i + 1]

    # Avoid using non-consecutive observations
    if tomorrow["date"] - today["date"] != pd.Timedelta(days=1):
        continue

    state = int(today["state"])

    probabilities.append(P[state, 1])
    actual.append(int(tomorrow["state"]))
    today_states.append(state)

probabilities = np.array(probabilities)
actual = np.array(actual)
today_states = np.array(today_states)

if len(actual) == 0:
    raise RuntimeError("No consecutive test observations available.")


# -------------------- 7. COMPARE BASELINES --------------------

# Markov probability prediction
markov_pred = (probabilities >= 0.5).astype(int)

# Always predict dry
dry_pred = np.zeros(len(actual), dtype=int)

# Predict tomorrow will be the same as today
persistence_pred = today_states

# Training-set rainy-day frequency
climate_probability = train["state"].mean()

# Brier score measures probability prediction error
def brier_score(predicted, observed):
    return np.mean((predicted - observed) ** 2)


markov_brier = brier_score(probabilities, actual)

climate_brier = brier_score(
    np.full(len(actual), climate_probability), actual
)

persistence_brier = brier_score(
    today_states.astype(float), actual
)

markov_accuracy = np.mean(markov_pred == actual)
dry_accuracy = np.mean(dry_pred == actual)
persistence_accuracy = np.mean(persistence_pred == actual)

print("\nMODEL PERFORMANCE")
print("--------------------------------")

print(f"Test observations: {len(actual)}")

print(f"\nMarkov accuracy:       {markov_accuracy:.2%}")
print(f"Always-dry accuracy:   {dry_accuracy:.2%}")
print(f"Persistence accuracy:  {persistence_accuracy:.2%}")

print(f"\nMarkov Brier score:    {markov_brier:.4f}")
print(f"Climate Brier score:   {climate_brier:.4f}")
print(f"Persistence Brier:     {persistence_brier:.4f}")


# -------------------- 8. STATIONARY DISTRIBUTION --------------------

def stationary_distribution(matrix):

    values, vectors = np.linalg.eig(matrix.T)

    index = np.argmin(np.abs(values - 1))

    vector = np.real(vectors[:, index])

    vector = vector / vector.sum()

    return vector


pi = stationary_distribution(P)

print("\nLONG-RUN WEATHER DISTRIBUTION")
print("--------------------------------")

print(f"Dry days: {pi[0]:.2%}")
print(f"Rainy days: {pi[1]:.2%}")


# -------------------- 9. MULTI-DAY FORECAST --------------------

print("\nRAIN PROBABILITY OVER FUTURE DAYS")
print("--------------------------------")

for n in [1, 2, 3, 5, 10]:

    future_matrix = np.linalg.matrix_power(P, n)

    rain_probability = future_matrix[1, 1]

    print(f"After {n:2} days: {rain_probability:.2%}")


# -------------------- 10. VISUALIZATION --------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Graph 1: Transition matrix

im = axes[0].imshow(P, cmap="Blues", vmin=0, vmax=1)

axes[0].set_xticks([0, 1], NAMES)
axes[0].set_yticks([0, 1], NAMES)

axes[0].set_xlabel("Tomorrow")
axes[0].set_ylabel("Today")

axes[0].set_title("Markov Transition Matrix")

for i in range(2):
    for j in range(2):

        axes[0].text(
            j, i,
            f"{P[i, j]:.3f}",
            ha="center",
            va="center",
            fontsize=15
        )

fig.colorbar(im, ax=axes[0])


# Graph 2: Future rainfall probabilities

days = np.arange(0, 11)

rain_start = [
    np.linalg.matrix_power(P, n)[1, 1]
    for n in days
]

dry_start = [
    np.linalg.matrix_power(P, n)[0, 1]
    for n in days
]

axes[1].plot(days, rain_start, "o-", label="Rain today")
axes[1].plot(days, dry_start, "s-", label="Dry today")

axes[1].axhline(
    pi[1],
    linestyle="--",
    color="gray",
    label="Long-run rainy-day share"
)

axes[1].set_xlabel("Days ahead")
axes[1].set_ylabel("Probability of rain")

axes[1].set_title("Multi-Day Rainfall Probability")

axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig("markov_rain_improved.png", dpi=200)

plt.show()

print("\nGraph saved as markov_rain_improved.png")
