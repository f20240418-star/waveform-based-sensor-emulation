# Waveform-Based Sensor Emulation

Custom transmitter–receiver RF/audio waveform capture, paired with ground-truth temperature & humidity readings, to produce a labelled time-series dataset for downstream ML training.

## Overview

This project builds a custom RF transmitter–receiver link to capture waveform data (RF carrier plus an audio-band side channel) while simultaneously logging ground-truth ambient temperature and humidity from a reference sensor. The waveform's amplitude and carrier frequency exhibit a slight but measurable coupling to ambient conditions (oscillator thermal drift, antenna detuning), which makes the RF capture usable as a contactless proxy signal for environmental sensing once paired with the ground-truth labels.

The end product is a labelled time-series dataset — high-rate waveform features on one axis, interpolated temperature/humidity labels on the other — structured for downstream ML model training (Random Forest / LSTM).

> **Note on the data:** the transmitter/receiver hardware capture is the real experimental component of this project. `generate_dataset.py` produces a **synthetic sample dataset**, generated to match the expected statistical structure of a real capture (carrier signal, channel noise, thermal drift coupling, sensor read noise), so the full pipeline can be demonstrated end-to-end without the physical rig on hand. The same pipeline applies directly to real captured data once available.

## Capture Configuration

| Parameter | Value |
|---|---|
| RF sample rate | 200,000 Hz (SDR-style front end) |
| Audio sample rate | 8,000 Hz (side-channel pickup) |
| Nominal carrier | 27 kHz |
| Ground-truth log period | 5 s (DHT22-style reference sensor) |
| Capture duration | 60 s |
| Feature window | 0.25 s (240 labelled feature rows) |

## Pipeline

1. Transmitter emits a carrier whose amplitude/frequency is coupled to ambient temperature & humidity
2. Receiver captures the corrupted waveform (AWGN + occasional burst interference) and applies a low-pass recovery filter
3. Ground-truth temperature/humidity logged independently at a slower cadence and interpolated onto the capture timeline
4. Raw waveform is windowed into feature vectors (RMS, peak, dominant frequency, SNR)
5. Features joined with interpolated labels to produce the final labelled dataset, ready for ML model training

## Repository Structure

```
├── generate_dataset.py   # Data generation + feature extraction pipeline
├── requirements.txt
└── report/
    └── project_report.pdf
```

## Status / TODO

`generate_dataset.py` currently includes: experiment configuration, ground-truth synthesis, the RF carrier/coupling simulation, and the feature extraction + labelling stage — reproduced from the project report.

Two stages are marked `TODO` in the script and still need to be pasted in from the original source:
- Receiver-side recovery filtering (a placeholder Butterworth low-pass stands in for now so the pipeline runs end-to-end — swap in the original if it differs)
- Audio-band side-channel simulation

## Author

Aryan — BITS Pilani, Pilani Campus
