# Nano-CIM: Physics-Informed Analog Crossbar Simulator for Edge Wafer Defect Inspection

**Nano-CIM** is a standalone, zero-dependency **C++17** physics-informed Compute-in-Memory (CIM) crossbar simulator and pre-ReLU calibration study for 9-class semiconductor wafer defect classification on a WM-811K $64\times 64$ benchmark subset. It extends the compact **Edge-WaferNet** architecture family into an analog resistive crossbar evaluation harness.

## Key Highlights

- **Zero-Dependency C++17 Engine (`nano_cim.cpp`):** Compiled with `g++ -O3 -std=c++17` with no external ML frameworks, directly reading `nano_cim_weights.bin` (**13,417 parameters** across 8 layers) and `nano_cim_wafers.bin` (**45 wafers**, 5 per class across 9 defect classes).
- **Device Non-Ideality Modeling:** Simulates differential conductance programming ($G^+, G^- \in [1\,\mu\text{S}, 100\,\mu\text{S}]$), power-law conductance drift ($G(t) = G_0 \max(1, t)^{-\nu}$, $\nu = 0.045$), temperature-scaled thermal noise ($\sigma_{\text{th}}(T) \propto \sqrt{T/300\,\text{K}}$ across $300\text{--}380\,\text{K}$), Stuck-At Faults ($\text{SA0}/\text{SA1}$), and symmetric $b$-bit ADC quantization ($2\text{--}8$ bits).
- **Closed-Form Pre-ReLU Per-Channel Calibration:** Computes least-squares affine parameters $(\alpha_c, \beta_c)$ on pre-ReLU activations over a calibration subset ($N_{\text{cal}} = 18$) and analyzes where calibration helps vs. overfits under drift, noise, and quantization.
- **Interactive Dashboard (`app.py`):** Streamlit app for exploring ADC precision vs. energy efficiency (`TOPS/W`), temperature/retention sweeps, and per-class stress accuracy.

## Summary of Benchmark Results

### 1. ADC Precision Sweep ($T = 350\,\text{K}$, $t = 3{,}600\,\text{s}$, $p_{\text{SAF}} = 0.01$)

| ADC Bits | Uncalibrated Acc. | Calibrated Acc. | Efficiency (TOPS/W) |
| :---: | :---: | :---: | :---: |
| 2-bit | 11.11% | 11.11% | 40.68 |
| 3-bit | 11.11% | 11.11% | 35.29 |
| 4-bit | 11.11% | 11.11% | 27.91 |
| 5-bit | 11.11% | 13.33% | 19.67 |
| 6-bit | 11.11% | 11.11% | 12.37 |
| 8-bit | 11.11% | 11.11% | 3.83 |

### 2. Per-Class Stress Vulnerability (4-bit ADC, $360\,\text{K}$, $86{,}400\,\text{s}$, $2\%$ SAF)

Across the 9 classes (5 wafers/class), mean accuracy is **75.56%** (Digital FP32), **15.56%** (Uncalibrated PIM), and **13.33%** (Calibrated PIM), with notable recovery on Class 3 (`0% -> 60%`) and Class 5 (`0% -> 20%`) alongside calibration sensitivity on Class 4 (`80% -> 20%`) and Class 7 (`40% -> 0%`).

## Repository Structure

```text
Nano-CIM/
├── nano_cim.cpp                      # Zero-dependency C++17 crossbar & calibration simulator
├── app.py                            # Interactive Streamlit dashboard
├── requirements.txt                  # Python dependencies for plotting and Streamlit UI
├── data/
│   ├── nano_cim_weights.bin          # 13,417-parameter binary checkpoint
│   └── nano_cim_wafers.bin           # 45 WM-811K 64x64 wafer maps (9 classes)
├── results/
│   ├── pim_sweep.csv                 # ADC and drift/temperature sweep results
│   └── class_vulnerability.csv       # Per-class stress evaluation results
└── figures/
    ├── fig1_pim_drift_adc.png        # Drift & ADC precision/efficiency figure
    └── fig2_class_vulnerability.png  # Per-class accuracy under stress figure
