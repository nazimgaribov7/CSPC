# PW5 — Seismic Data Analysis

## Project Description
This project analyzes two earthquake seismograms using Python and Snakemake. It processes seismic signals, identifies P-wave and S-wave arrivals, estimates earthquake distances, calculates peak ground velocity (PGV), and estimates earthquake magnitude.

## Project Structure
```text
PW5/
├── data/
│   ├── seismogram_A.csv
│   └── seismogram_B.csv
├── results/
│   ├── 01_record.png
│   ├── 02a_fft_index_vs_freq.png
│   ├── 02b_spectrum_loglog.png
│   ├── 03_filter.png
│   ├── 04_envelopes.png
│   ├── 05_arrivals.png
│   ├── 07_spectrogram.png
│   ├── events.csv
│   └── report.txt
├── analyse.py
├── explore.py
├── report.py
├── Snakefile
└── README.md
```

## Methods
- Loading and inspecting seismic data.
- Fourier Transform (FFT) and frequency spectrum analysis.
- Band-pass filtering (0.5–10 Hz).
- Signal envelope calculation.
- P-wave and S-wave arrival detection.
- Earthquake distance estimation using P–S arrival time differences.
- Peak Ground Velocity (PGV) calculation.
- Earthquake magnitude estimation.
- Spectrogram visualization.

## Results

| Parameter | Seismogram A | Seismogram B |
|---|---:|---:|
| Sampling frequency | 100 Hz | 100 Hz |
| P-wave arrival (s) | 108.42 | 84.25 |
| S-wave arrival (s) | 144.08 | 102.43 |
| Estimated distance (km) | 306.13 | 156.07 |
| Origin time (s) | 59.05 | 59.08 |
| PGV (cm/s) | 1.510 | 0.571 |
| Estimated magnitude | 6.66 | 5.36 |

Seismogram B represents the closer earthquake, while Seismogram A has the higher estimated magnitude.

## Requirements
- Python 3
- NumPy
- Pandas
- SciPy
- Matplotlib
- Snakemake

## How to Run

Activate the environment and execute:

```bash
snakemake --cores 1
```

The workflow generates:
- `results/events.csv`
- `results/report.txt`

Exploratory plots can be generated using:

```bash
python explore.py
```
```
