import pandas as pd
import numpy as np
from scipy.signal import butter, sosfilt
import matplotlib.pyplot as plt

# -------------------------------------------------
# File path
# -------------------------------------------------

path = r"C:\Users\Ishant\Desktop\Data\SDS5034X_Binary_4_Analog_Trace.csv"

# -------------------------------------------------
# Filter parameters
# -------------------------------------------------

fs = 50000          # Sampling frequency (Hz)
lowcut = 1075.280       # Lower cutoff frequency (Hz)
highcut = 1075.320      # Upper cutoff frequency (Hz)
order = 6           # Butterworth filter order

sos = butter(
    order,
    [lowcut, highcut],
    fs=fs,
    btype="bandpass",
    output="sos"
)

chunksize = 500000

# -------------------------------------------------
# Count total samples
# -------------------------------------------------

N = 0

for chunk in pd.read_csv(
        path,
        skiprows=5,
        usecols=["Volt"],
        chunksize=chunksize):

    N += len(chunk)

print(f"Total samples = {N}")

if N == 0:
    raise ValueError("No samples found. Check the CSV file.")

# -------------------------------------------------
# Allocate memory-mapped arrays
# -------------------------------------------------

time = np.memmap(
    "time4.dat",
    dtype=np.float32,
    mode="w+",
    shape=(N,)
)

y_original = np.memmap(
    "ori4_signal.dat",
    dtype=np.float32,
    mode="w+",
    shape=(N,)
)

y_filtered = np.memmap(
    "filter4_signal.dat",
    dtype=np.float32,
    mode="w+",
    shape=(N,)
)

# -------------------------------------------------
# Filtering
# -------------------------------------------------

zi = np.zeros((sos.shape[0], 2), dtype=np.float32)

index = 0

for chunk in pd.read_csv(
        path,
        skiprows=5,
        usecols=["Second", "Volt"],
        dtype=np.float32,
        chunksize=chunksize):

    t = chunk["Second"].to_numpy()
    y = chunk["Volt"].to_numpy()

    # Uncomment if you want to remove DC from each chunk
    # y = y - np.mean(y)

    yf, zi = sosfilt(sos, y, zi=zi)

    n = len(y)

    time[index:index+n] = t
    y_original[index:index+n] = y
    y_filtered[index:index+n] = yf

    index += n

print("Filtering completed.")

# Flush memmaps
time.flush()
y_original.flush()
y_filtered.flush()

print("Shapes:")
print("Time:", time.shape)
print("Original:", y_original.shape)
print("Filtered:", y_filtered.shape)

# -------------------------------------------------
# Plot (every 2000th sample)
# -------------------------------------------------

step = 1000

plt.figure(figsize=(14, 6))

plt.plot(
    time[::step],
    y_original[::step],
    color="gray",
    alpha=0.5,
    linewidth=0.7,
    label="Original Signal"
)

plt.plot(
    time[::step],
    y_filtered[::step],
    color="red",
    linewidth=1.2,
    label=f"{lowcut}-{highcut} Hz Filtered"
)

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Band-pass Filtered Signal")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
