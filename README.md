# SOMA-Brain v16 — Algonauts Project 2027 Challenge (<= 5M Params)

Standalone multimodal brain encoding framework built on the **SOMA-LMG v16 (*Equivariant Co-Evolving Living Graph*)** architecture for **The Algonauts Project 2027 Challenge** (*How the Human Brain Makes Sense of Video Games*).

## Architecture Highlights
- **Strict Parameter Cap (`<= 5,000,000` trainable params):** ~20x smaller than standard Transformer brain encoders while preserving full nonlinear multi-timescale brain dynamics.
- **Neural-Time vs. BOLD-Time Separation:**
  - Synchronizes multimodal gameplay streams (`Video`, `Audio`, `Physical Motor Kinematics`, `OOD-Safe Semantic Actions & Events`, `Low-Level Sensory Surprise`) at **`3 ticks / TR` (~2.01 Hz, `TR = 1.49 s`)**.
  - Runs SOMA-Brain's living cortex in **Neural Time** with an **Auxiliary Efference-Copy Head** (predicting next action & visual latent with zero external labels).
  - Projects neural dynamics to fMRI BOLD via a strictly causal **Biophysical Double-Gamma HRF Filter Bank (0–18 s)** + **Shared & Subject-Specific Low-Rank Anatomical Readout (`1,134` parcels: 996 Schaefer + 50 Tian Subcortical + 88 Nettekoven Cerebellar)**.
- **Core SOMA-LMG v16 Mechanisms:**
  - **Flat-Async Multi-Timescale Brain Cells (`K: 12 -> 32` via Theorem 1 Zero-Shock Pareto Mitosis):** Fast reflex cells (~75%) + Slow deep-think cells (~25%).
  - **3-WL Co-Evolving Living Synapse Field (`E_t`):** Rank-2 Hebbian plasticity + mass-conserving 3-WL triangular closure modeling dynamic functional connectivity (both excitatory `+` and anti-correlated inhibitory `-` Signed Synaptic Conductance).
  - **Excitatory-Inhibitory Differential Attention + FoX Multi-Halflife Forgetting Gate + Qwen G1 Gate.**
- **Strict OOD Discipline:**
  - Leave-One-Game-Out (LOGO) local OOD proxy (**Train `mario + mario3` -> Test OOD `shinobi`**) matching the June 2027 Generalization Phase.
  - Built-in matched-parameter **Plain Transformer (`<= 5M`)** and **Per-Parcel Banded Ridge** baselines on identical cached features.

## Quickstart

### 1. Download Official Dataset via DataLad (27.8 GB)
```bash
bash scripts/setup_data.sh /Users/tinvo0908/Desktop/algonauts_2027.competitors
```

### 2. Inspect Parameter Budget (`<= 5,000,000` Verified)
```bash
python main.py inspect --config configs/soma_brain_5m.yaml
python main.py inspect --config configs/baseline_transformer_5m.yaml
```

### 3. Extract Offline Frozen Feature Cache (1-time GPU pass)
```bash
python main.py extract \
  --data-dir /Users/tinvo0908/Desktop/algonauts_2027.competitors \
  --cache-dir cache/features_vjepa2 \
  --video-backbone vjepa2 \
  --audio-backbone wav2vec2_bert \
  --games mario mario3 shinobi mariostars
```

### 4. Head-to-Head LOGO-OOD Benchmark (Train Mario 1+3 -> Test OOD Shinobi III)
```bash
python main.py train --config configs/soma_brain_5m.yaml --cache-dir cache/features_vjepa2 --split logo_shinobi
python main.py train --config configs/baseline_transformer_5m.yaml --cache-dir cache/features_vjepa2 --split logo_shinobi
python main.py train-ridge --config configs/baseline_ridge.yaml --cache-dir cache/features_vjepa2 --split logo_shinobi
```

### 5. Run Synthetic End-to-End Benchmark & Tests (Zero Data Download Needed)
```bash
python main.py smoke-bench --device cpu
pytest -q
```
