import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import  os
from numpy.fft import rfft, rfftfreq
from scipy.signal import find_peaks, peak_widths
from scipy.signal import butter, sosfilt

import time


# USER PARAMETERS

csv_path = r"C:\Users\Ishant\Desktop\Data\SDS5034X_Binary_4_Analog_Trace.csv"

# Sampling frequency of oscilloscope
fs = 50000
# CSV settings
skip_rows = 5
column_name = "Volt"
# Memory management
chunksize = 500000
# FFT analysis
analysis_samples = 5000000
# FFT search range
frequency_low = 1000
frequency_high = 1150
# Filter
filter_order = 6
filter_margin = 2.0
# Files
raw_memmap_file = "raw1_signal.dat"
filtered_memmap_file = "filtered1_signal.dat"


# COUNT TOTAL SAMPLES

total_samples = 0

for chunk in pd.read_csv(
        csv_path,
        skiprows=skip_rows,
        usecols=[column_name],
        chunksize=chunksize):

    total_samples += len(chunk)

print("Total samples:", total_samples)

memory_gb = total_samples * 4 / (1024**3)

print(
    f"Float32 memory required: {memory_gb:.2f} GB"
)


# CREATE MEMORY MAP

print("\nCreating memory map...")

signal = np.memmap(
    raw_memmap_file,
    dtype=np.float32,
    mode="w+",
    shape=(total_samples,)
)

# LOAD CSV INTO MEMMAP

print("\nLoading CSV...")

index = 0
for chunk in pd.read_csv(
        csv_path,
        skiprows=skip_rows,
        usecols=[column_name],
        dtype=np.float32,
        chunksize=chunksize):


    values = chunk[column_name].to_numpy(
        dtype=np.float32
    )

    n = len(values)

    signal[index:index+n] = values

    index += n


signal.flush()

print("Loading complete")

# REMOVE DC OFFSET

print("\nCalculating DC offset...")

total = 0.0
count = 0


for start in range(0, total_samples, chunksize):

    block = signal[start:start+chunksize]

    total += np.sum(block)

    count += len(block)



dc_offset = total / count


print(
    "DC offset:",
    dc_offset)

# FFT FREQUENCY ANALYSIS
print("\nPerforming FFT...")

fft_length = min(
    analysis_samples,
    total_samples)


x = np.array(
    signal[:fft_length],
    dtype=np.float32)
# Remove DC
x -= dc_offset
# Windowing
window = np.hanning(len(x))

x *= window

# FFT

fft_result = np.abs(
    rfft(x)
)


freq = rfftfreq(
    len(x),
    1/fs
)

# SEARCH FREQUENCY RANGE

mask = (
    (freq >= frequency_low) &
    (freq <= frequency_high)
)
freq_roi = freq[mask]

fft_roi = fft_result[mask]

# FIND MAIN PEAK

peaks, _ = find_peaks(
    fft_roi
)
if len(peaks) == 0:
    raise Exception(
        "No frequency peak found"
    )

peak_index = peaks[
    np.argmax(
        fft_roi[peaks]
    )
]
peak_frequency = freq_roi[peak_index]


print("\n==============================")
print("Dominant Frequency")
print("==============================")

print(
    f"{peak_frequency:.3f} Hz"
)

# FIND PEAK BANDWIDTH

width = peak_widths(
    fft_roi,
    [peak_index],
    rel_height=0.5
)
left = int(
    np.floor(width[2][0])
)
right = int(
    np.ceil(width[3][0])
)


lowcut = freq_roi[left]

highcut = freq_roi[right]


print("\n==============================")
print("Detected Frequency Band")
print("==============================")

print(
    f"{lowcut:.3f} Hz  -  {highcut:.3f} Hz"
)

# FILTER DESIGN

print("\nDesigning band-pass filter...")


lowcut_filter = max(
    0,
    lowcut - filter_margin
)


highcut_filter = highcut + filter_margin



print(
    "Filter range:",
    f"{lowcut_filter:.3f} Hz - {highcut_filter:.3f} Hz"
)



sos = butter(
    filter_order,
    [
        lowcut_filter,
        highcut_filter
    ],
    btype="bandpass",
    fs=fs,
    output="sos"
)

# CREATE FILTERED MEMMAP

filtered = np.memmap(
    filtered_memmap_file,
    dtype=np.float32,
    mode="w+",
    shape=(total_samples,)
)

# FILTER FULL DATASET IN CHUNKS
print("\nFiltering full dataset...")

# Initial filter state

zi = np.zeros(
    (
        sos.shape[0],
        2
    ),
    dtype=np.float32
)

filter_block = 100000
processed = 0
for start in range(
        0,
        total_samples,
        filter_block):
    end = min(
        start + filter_block,
        total_samples
    )
    # Copy block from memmap
    x_block = np.array(
        signal[start:end],
        dtype=np.float32,
        copy=True
    )
    # Remove DC offset
    x_block -= dc_offset
    # Apply filter
    y_block, zi = sosfilt(
        sos,
        x_block,
        zi=zi
    )
    filtered[start:end] = y_block
    processed += len(x_block)
    if processed % 1000000 < filter_block:

        filtered.flush()

    # Small CPU relief
    time.sleep(0.005)

filtered.flush()


print("\nFiltering complete")

# SAVE INFORMATION

print("\n==============================")
print("Processing Finished")
print("==============================")

print(
    "Raw data file:",
    raw_memmap_file
)

print(
    "Filtered data file:",
    filtered_memmap_file
)
# FFT SPECTRUM PLOT

plt.figure(figsize=(12, 5))
plt.semilogy(
    freq_roi,
    fft_roi,
    color="blue"
)
plt.axvline(
    peak_frequency,
    color="red",
    linewidth=2,
    label=f"Peak {peak_frequency:.3f} Hz"
)
plt.axvspan(
    lowcut,
    highcut,
    color="orange",
    alpha=0.3,
    label="Detected bandwidth"
)
plt.xlabel("Frequency (Hz)")
plt.ylabel("FFT Magnitude")

plt.title(
    "FFT Spectrum"
)

plt.grid(True)

plt.legend()

plt.show()

# FILTERED SIGNAL PLOT

plot_samples = min(
    200000,
    total_samples
)

time_axis = np.arange(
    plot_samples
) / fs

plt.figure(figsize=(12, 5))
plt.plot(
    time_axis,
    filtered[:plot_samples],
    color="red"
)
plt.xlabel(
    "Time (seconds)"
)
plt.ylabel(
    "Voltage"
)
plt.title(
    "Filtered Signal"
)
plt.grid(True)
plt.show()

# OPTIONAL: CHECK FILTERED FREQUENCY

print("\nChecking filtered frequency...")


check_samples = min(
    1000000,
    total_samples
)

test_signal = np.array(
    filtered[:check_samples],
    dtype=np.float32
)

test_fft = np.abs(
    rfft(test_signal)
)

test_freq = rfftfreq(
    len(test_signal),
    1/fs
)

mask = (
    (test_freq >= frequency_low) &
    (test_freq <= frequency_high)
)

final_frequency = test_freq[mask][
    np.argmax(
        test_fft[mask]
    )]
print("==============================")
print("Final Filtered Frequency")
print("==============================")

print(
    f"{final_frequency:.3f} Hz")
