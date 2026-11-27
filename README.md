# FPGA Based Hardware Acceleration of a CNN Model for Heart Murmur Detection in PCG Signals

* **Group Members:**
  - Ronak Mahlawat ([@ronakmahlawat](https://github.com/ronakmahlawat))
  - Priyanshu Thakur
  - Aditya Dubey
  - Dipanshu Chahar
 
* **University Name:** GLA University
* **Project Description:** Hardware acceleration of a compact, quantized 1D depthwise-separable Convolutional Neural Network (`TinyMurmurNet`) on FPGA hardware for fast, portable, low-power heart murmur detection from phonocardiogram (PCG) signals to enable scalable cardiac screening.

## Overview

Phonocardiogram (PCG) recordings capture digital heart sounds using an electronic stethoscope. Heart murmurs are abnormal acoustic patterns caused by turbulent blood flow and are often indicative of valvular heart disease. Because manual auscultation is subjective and skill-dependent, automated machine learning and FPGA-accelerated inference enable low-latency, portable, and energy-efficient screening.

This project takes a trained, quantization-aware heart murmur detection model (`TinyMurmurNet`, 10,320 parameters) and implements it through a High-Level Synthesis (HLS) and RTL hardware flow targeting the **PYNQ-Z2 (Zynq Z-7020)** FPGA platform.

## System & Signal Processing Architecture

The end-to-end pipeline converts raw PCG audio recordings into a patient-level murmur classification decision:

1. **01 · PCG Audio:** Reads `.wav` heart sound recordings, selects a single channel, resamples to $F_s = 2000\text{ Hz}$, and standardizes amplitude.
2. **02 · Clean Signal:** Applies a 4th-order Butterworth band-pass filter ($20\text{–}500\text{ Hz}$) and a $50\text{ Hz}$ IIR notch filter ($Q = 30.0$) using zero-phase filtering (`sosfiltfilt`).
3. **03 · Mel Features:** Segments recordings into $3.0\text{ s}$ windows ($6000$ samples) and extracts $32$-band log-Mel spectrograms ($N_{\text{FFT}} = 256$, $\text{hop} = 64$, Hann window, $20\text{–}500\text{ Hz}$), producing $(32 \times 90)$ feature tensors normalized strictly using training-set statistics.
4. **04 · CNN Inference (`TinyMurmurNet`):** Processes $(32 \times 90)$ spectrograms through 7 quantized 1D convolution blocks (standard 1D conv followed by depthwise-separable $1\text{D}$ conv + $1\times 1$ pointwise conv blocks with BatchNorm, ReLU, and PACT activation clipping), global average + max pooling, and a linear classifier.
5. **05 · Decision:** Aggregates window logits per valve recording and takes the maximum patient score across valve locations against a validation-calibrated operating threshold ($\text{target sensitivity} \ge 0.90$) to output **Present** or **Absent**.

## Dataset & Patient Split

* **Dataset:** **364 patients** total — **169 Present**, **195 Absent** (with multi-valve recordings; `Present` training samples prioritize the most audible murmur location)
* **Stratified Patient Split (Leak-Free):**
  * **Train:** **254 patients** (118 Present)
  * **Validation:** **55 patients** (25 Present)
  * **Test:** **55 patients** (26 Present)

## ML Training, Quantization & Evaluation Results

The Python training pipeline trains a floating-point baseline before applying **Quantization-Aware Training (QAT)** with symmetric per-channel 4-bit conv weights (`W4`), 8-bit PACT activations (`A8`), 8-bit FC weights, and BatchNorm folding into per-channel integer scale/bias parameters $(A, B)$:

| Model Stage | Split | Patients ($n$) | ROC-AUC | Sensitivity | Specificity | Accuracy | Confusion Matrix (TP / FN / FP / TN) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FLOAT Baseline** ($\text{thr} = 0.2972$) | Validation | 55 | 0.983 | 0.920 | 0.933 | 0.927 | 23 / 2 / 2 / 28 |
| **FLOAT Baseline** ($\text{thr} = 0.2972$) | Test | 55 | 0.911 | 0.731 | 0.862 | 0.800 | 19 / 7 / 4 / 25 |
| **Quantized W4A8** ($\text{thr} = 0.3456$) | Validation | 55 | 0.987 | 0.920 | 0.967 | 0.945 | 23 / 2 / 1 / 29 |
| **Quantized W4A8** ($\text{thr} = 0.3456$) | Test | 55 | 0.914 | 0.731 | 0.897 | 0.818 | 19 / 7 / 3 / 26 |

* **95% Bootstrap CI (Test, W4A8):** AUC `[0.82, 0.98]` · Sensitivity `[0.55, 0.90]` · Specificity `[0.77, 1.00]`
* **Fixed-Point Hardware Export (`export_pynq`):** BatchNorm parameters are folded into fixed-point $(A, B)$ coefficients (`frac=16` yields $\max |\Delta \text{logit}| = 0.0605$ with $1.000$ decision agreement) and exported as `weights.h`, `weights.npz`, `meta.json`, `golden_input_int8.npy`, and `golden_logits.npy`.

## Hardware Acceleration & Implementation Status

The project flow moves from ML model training and quantization to a verified High-Level Synthesis (HLS) hardware description and FPGA deployment:

* **01 · Model Development (`DONE`):** Designed `TinyMurmurNet` (10,320 parameters) using compact 1D depthwise-separable convolutions with SpecAugment-style time/frequency masking and SoftMax LogSumExp valve pooling.
* **02 · Quantization + C++ (`DONE`):** Completed W4A8 QAT, folded BatchNorm layers, exported integer weights (`weights.h`) and golden test vectors, and prepared the C++ HLS top function.
* **03 · HLS Synthesis (`DONE`):** Generated FPGA resource utilization and latency estimates targeting the Zynq-7020 (`280 BRAM18`, `220 DSP48`, `53,200 LUT`).
* **04 · Python ↔ C++ Check (`PASS`):** Verified numerical equivalence across **16 test vectors** with a maximum error of $1.19 \times 10^{-6}$.
* **05 · C ↔ RTL Check (`LIMITED PASS`):** Verified initial RTL co-simulation transaction; expanding test vector coverage.
* **06 · Vivado Implementation (`NEXT`):** Place, route, and verify timing closure in Vivado.
* **07 · Bitstream + Board (`NEXT`):** Program the **PYNQ-Z2** board and validate on-board inference using golden vectors.

## Tech Stack & Tools

* **Machine Learning & Signal Processing:** Python, PyTorch, NumPy, SciPy (`butter`, `iirnotch`, `sosfiltfilt`, `resample_poly`), Pandas, scikit-learn
* **Quantization & Hardware Export:** Custom Straight-Through Estimator (STE) & PACT QAT (`W4A8`), BatchNorm folding, fixed-point C header & golden vector generation
* **Hardware Description & Verification:** C/C++ HLS top function, High-Level Synthesis (HLS), C/RTL co-simulation
* **FPGA Implementation & Target Hardware:** Xilinx/AMD Vivado, PYNQ-Z2 (Zynq Z-7020)

## Notes on the Python Murmur Detection ML Pipeline

* **Patient-Level Data Hygiene:** Splitting into train (`254`), validation (`55`), and test (`55`) sets is performed strictly at the **patient ID** level (`assert` verified for zero overlap), and log-Mel normalization statistics (`MEAN`, `STD`) are computed exclusively on training patients to prevent data leakage.
* **Valve-Aware Training & Multi-Instance Pooling:** For murmur-positive (`Present`) patients, training uses recordings from the clinician-annotated `Most audible location` (with fallback to `Murmur locations`), while evaluation aggregates predictions across all available valve recordings using smooth LogSumExp pooling (`POOL_R = 3.0`) during training and max-over-valves scoring at inference.
* **Hardware-Friendly Architecture Choices:** Uses $1\text{D}$ depthwise-separable convolutions with no conv bias (absorbed into BatchNorm), power-of-two/4-aligned channel widths (`24, 32, 48, 64`), and PACT activation quantization so every layer maps cleanly to integer multiply-accumulate operations and per-channel fixed-point scaling on FPGA.
* **Clinical Screening Threshold Selection:** Rather than defaulting to $0.50$, the classification threshold is selected on validation patients to maximize specificity subject to $\text{sensitivity} \ge 0.90$.
