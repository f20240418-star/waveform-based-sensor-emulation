"""
Waveform-Based Sensor Emulation — dataset generation & feature extraction.

Generates a synthetic ground-truth environmental log, simulates transmitter
coupling and channel effects on an RF capture, recovers the signal at the
receiver, windows it into feature vectors, and joins those features with
interpolated ground-truth labels to produce a labelled time-series dataset
ready for ML model training (Random Forest / LSTM).

The synthetic generator matches the expected statistical structure of a real
capture. The same feature-extraction pipeline applies directly to real
captured waveform data once available.

Author: Aryan — BITS Pilani, Pilani Campus
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


# ---------------------------------------------------------------------------
# 1. Experiment configuration
# ---------------------------------------------------------------------------
RF_FS = 200_000     # RF capture sample rate (Hz) -- e.g. SDR front end
AUDIO_FS = 8_000    # Audio-band capture sample rate (Hz)
GT_PERIOD_S = 5.0   # Ground-truth sensor logging period (s) -- DHT22-like
DURATION_S = 60.0   # Total capture duration (s)
CARRIER_HZ = 27_000  # Nominal RF carrier (e.g. 27 MHz scaled down for sim / or 27kHz ISM-adjacent)

rng = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 2. Ground-truth environmental profile (temperature & humidity)
# A slow drift + smooth diurnal-like wiggle + sensor read noise.
# ---------------------------------------------------------------------------
def make_ground_truth():
    gt_t = np.arange(0, DURATION_S + 1e-9, GT_PERIOD_S)

    base_temp = 24.5 + 0.06 * gt_t                     # slow warming trend (deg C)
    temp_wiggle = 0.8 * np.sin(2 * np.pi * gt_t / 30.0)  # slow oscillation
    temp_noise = rng.normal(0, 0.15, size=gt_t.shape)
    temperature_C = base_temp + temp_wiggle + temp_noise

    base_hum = 55.0 - 0.04 * gt_t
    hum_wiggle = -1.5 * np.sin(2 * np.pi * gt_t / 30.0 + 0.6)
    hum_noise = rng.normal(0, 0.4, size=gt_t.shape)
    humidity_RH = np.clip(base_hum + hum_wiggle + hum_noise, 0, 100)

    ground_truth = pd.DataFrame({
        "time_s": gt_t,
        "temperature_C": temperature_C,
        "humidity_RH": humidity_RH,
    })
    return ground_truth


# ---------------------------------------------------------------------------
# 3. High-rate RF capture
# Carrier amplitude/frequency subtly tracks temperature (oscillator thermal
# coefficient) -> this coupling is what makes the waveform a usable
# proxy/label source for environmental sensing.
# ---------------------------------------------------------------------------
def make_rf_capture(ground_truth):
    gt_t = ground_truth["time_s"].to_numpy()
    temperature_C = ground_truth["temperature_C"].to_numpy()
    humidity_RH = ground_truth["humidity_RH"].to_numpy()

    rf_t = np.arange(0, DURATION_S, 1.0 / RF_FS)

    temp_interp_rf = np.interp(rf_t, gt_t, temperature_C)
    hum_interp_rf = np.interp(rf_t, gt_t, humidity_RH)

    # Thermal drift coefficient (illustrative, ppm/deg C style effect scaled up
    # so it's visible in a short demo capture)
    freq_drift = CARRIER_HZ * (1 + 1.2e-4 * (temp_interp_rf - 24.5))
    amp_env = 1.0 + 0.004 * (temp_interp_rf - 24.5) - 0.002 * (hum_interp_rf - 55.0)

    phase = 2 * np.pi * np.cumsum(freq_drift) / RF_FS
    clean_carrier = amp_env * np.sin(phase)

    # Channel effects: AWGN + occasional burst interference (multipath-ish)
    awgn = rng.normal(0, 0.08, size=rf_t.shape)
    burst_mask = rng.random(rf_t.shape) < 0.00004
    burst = burst_mask * rng.normal(0, 1.2, size=rf_t.shape)
    rf_raw = clean_carrier + awgn + burst

    return rf_t, rf_raw


# ---------------------------------------------------------------------------
# 4. Receiver-side recovery filter
# Low-pass recovery to suppress out-of-band noise before feature extraction.
# NOTE: placeholder Butterworth low-pass so the pipeline runs end-to-end.
# Swap in the original receiver filter if it differs.
# ---------------------------------------------------------------------------
def recover(rf_raw, cutoff_hz=40_000):
    nyq = RF_FS / 2.0
    b, a = butter(4, cutoff_hz / nyq, btype="low")
    return filtfilt(b, a, rf_raw)


# ---------------------------------------------------------------------------
# 5. Feature extraction & labelling
# ---------------------------------------------------------------------------
WIN_S = 0.25  # feature window


def extract_features(rf_t, rf_raw, rf_filtered, ground_truth):
    gt_t = ground_truth["time_s"].to_numpy()
    temperature_C = ground_truth["temperature_C"].to_numpy()
    humidity_RH = ground_truth["humidity_RH"].to_numpy()

    n_win = int(DURATION_S / WIN_S)
    rows = []
    for i in range(n_win):
        t0, t1 = i * WIN_S, (i + 1) * WIN_S
        m = (rf_t >= t0) & (rf_t < t1)
        seg = rf_filtered[m]
        seg_raw = rf_raw[m]
        if seg.size == 0:
            continue
        t_center = (t0 + t1) / 2
        rows.append({
            "time_s": round(t_center, 3),
            "rf_rms": float(np.sqrt(np.mean(seg ** 2))),
            "rf_peak": float(np.max(np.abs(seg))),
            "rf_dominant_freq_hz": float(
                np.abs(np.fft.rfftfreq(seg.size, d=1 / RF_FS)[
                    np.argmax(np.abs(np.fft.rfft(seg - seg.mean())))
                ])
            ),
            "rf_snr_db": float(
                10 * np.log10(np.mean(seg_raw ** 2) / (np.mean((seg_raw - seg) ** 2) + 1e-12))
            ),
            "temperature_C": float(np.interp(t_center, gt_t, temperature_C)),
            "humidity_RH": float(np.interp(t_center, gt_t, humidity_RH)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ground_truth = make_ground_truth()
    rf_t, rf_raw = make_rf_capture(ground_truth)
    rf_filtered = recover(rf_raw)
    labelled = extract_features(rf_t, rf_raw, rf_filtered, ground_truth)

    ground_truth.to_csv("ground_truth.csv", index=False)
    labelled.to_csv("labelled_dataset.csv", index=False)

    print(f"Ground-truth rows : {len(ground_truth)}")
    print(f"Labelled rows     : {len(labelled)}")
    print(labelled.head())


if __name__ == "__main__":
    main()
