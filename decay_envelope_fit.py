import pandas as pd
import numpy as np
from scipy.signal import butter, sosfilt
import matplotlib.pyplot as plt
import os

# -------------------------------------------------
# File settings
# -------------------------------------------------

path = r"C:\Users\Ishant\Desktop\Data\SDS5034X_Binary_4_Analog_Trace.csv"

fs = 50000          # Sampling frequency (Hz)

lowcut = 1050
highcut = 1100
order = 6

chunksize = 500000


# -------------------------------------------------
# Design band-pass filter
# -------------------------------------------------

sos = butter(order,
             [lowcut, highcut],
             fs=fs,
             btype='bandpass',
             output='sos')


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

print("Total samples =", N)

if N <= 0:
    raise ValueError("No samples counted. Check CSV format.")


# -------------------------------------------------
# Create memory mapped arrays
# -------------------------------------------------

original_signal = np.memmap(
    "original_signal.dat",
    dtype=np.float32,
    mode="w+",
    shape=(N,)
)

filtered_signal = np.memmap(
    "filtered_signal.dat",
    dtype=np.float32,
    mode="w+",
    shape=(N,)
)

time = np.memmap(
    "time.dat",
    dtype=np.float32,
    mode="w+",
    shape=(N,)
)


# -------------------------------------------------
# Filtering in chunks
# -------------------------------------------------

zi = np.zeros((sos.shape[0], 2))

index = 0


for chunk in pd.read_csv(
        path,
        skiprows=5,
        usecols=["Second", "Volt"],
        dtype=np.float32,
        chunksize=chunksize):

    t = chunk["Second"].to_numpy()
    y = chunk["Volt"].to_numpy()

    # Remove DC offset
    y = y - np.mean(y)

    # Band-pass filter
    yf, zi = sosfilt(sos, y, zi=zi)

    n = len(y)

    time[index:index+n] = t
    original_signal[index:index+n] = y
    filtered_signal[index:index+n] = yf

    index += n


print("Filtering complete")


# -------------------------------------------------
# Plot (downsampled for speed)
# -------------------------------------------------

step = 1000

plt.figure(figsize=(12,5))

plt.plot(time[::step],
         original_signal[::step],
         color="gray",
         alpha=0.5,
         label="Original Signal")

plt.plot(time[::step],
         filtered_signal[::step],
         color="red",
         linewidth=1.2,
         label="1050–1100 Hz Filtered")

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Band-pass Filtered Signal")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

# --------------------------------------------
# Downsample for plotting
# --------------------------------------------

step = 1000          # Plot every 1000th sample

t_plot = time[::step]
y_plot = filtered_signal[::step]

# Initial amplitude
A0 = np.max(np.abs(filtered_signal))

# Time constant (seconds)
tau = 0.01

# Exponential envelope
A_plot = A0 * np.exp(-(t_plot - t_plot[0]) / tau)

# --------------------------------------------
# Plot
# --------------------------------------------

plt.figure(figsize=(14,6))

plt.plot(t_plot,
         y_plot,
         color='red',
         linewidth=1,
         label='Filtered Signal')

plt.plot(t_plot,
         A_plot,
         'b--',
         linewidth=2,
         label='Decay Envelope')

plt.plot(t_plot,
         -A_plot,
         'b--',
         linewidth=2)

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Band-pass Filtered Signal with Exponential Envelope")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# -------------------------------------------------
# FFT check (optional)
# -------------------------------------------------

fft = np.fft.rfft(filtered_signal)

freq = np.fft.rfftfreq(N, 1/fs)

amp = np.abs(fft)/N
amp[1:-1] *= 2


plt.figure(figsize=(12,5))

plt.plot(freq, amp)

plt.xlim(900,1200)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")

plt.title("FFT of Filtered Signal")

plt.grid(True)

plt.show()
