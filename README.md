# binary-signal-analysis
It was  a 5 GB File and I had to separate the data into chunks.
# Analysis of an Oscilloscope Binary Capture

Python scripts for analysing a long signal recorded on a Siglent SDS5034X oscilloscope
(exported as CSV, 50 kHz sampling). The signal contains a narrow frequency component
near 1075 Hz that decays over time. The scripts find that component, isolate it with a
band-pass filter and look at how its amplitude decays.

The CSV files are very large, so the scripts read them in chunks and use memory-mapped
arrays (`np.memmap`) instead of loading everything into RAM.

## Scripts

| File | What it does |
|------|--------------|
| `fft_peak_detection.py` | Computes the FFT, finds the dominant peak and its half-height bandwidth, designs a band-pass filter around it and filters the whole dataset in chunks. |
| `bandpass_time_series.py` | Applies a narrow band-pass filter (1075.280–1075.320 Hz) and plots the original and filtered signals together. |
| `decay_envelope_fit.py` | Filters 1050–1100 Hz, overlays an exponential decay envelope and plots an FFT of the filtered signal. |

## Usage

```bash
pip install -r requirements.txt
```

1. Edit the CSV path near the top of each script (`csv_path` / `path`).
2. The CSV is expected to have 5 header rows to skip, then columns including `Second` and `Volt`.
3. Run a script, e.g. `python fft_peak_detection.py`.

The scripts write large `.dat` memory-map files next to themselves. These are listed
in `.gitignore` and should not be committed.

## Example results

**Raw trace**

![Raw trace](images/01_raw_trace.png)

**FFT spectrum**

![FFT spectrum](images/02_fft_spectrum.png)

**Band-pass filtered signal (1050–1100 Hz)**

![Band-pass filtered signal](images/03_bandpass_filtered_signal.png)

**Exponential decay fit of the RMS envelope**

![Exponential decay fit](images/04_exponential_decay_fit.png)

**Linearized decay, ln(amplitude) vs time**

![Linearized decay](images/05_linearized_decay.png)
