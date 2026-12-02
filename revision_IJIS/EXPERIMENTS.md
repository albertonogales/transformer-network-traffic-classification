# Revision experiments — IJIS Round 2

Reproduction instructions for experiments R2.2, R2.3, and R2.4, all conducted using
the same protocol as the original study.

Run all scripts from the repository root (`Network-traffic-classification-CEIEC-master`).

---

## Execution order

| Step | Script | Purpose | Approx. time |
|---|---|---|---|
| 0 | `revision_IJIS/00_preprocesar_y_reproducir.py` | Regenerate semi-flows from PCAPs; verify counts; reproduce 93.11% with saved weights | Several hours (TShark over ~20 GB) |
| 1 | `revision_IJIS/01_exp_profundidad.py` | **R2.2** depth search: 1, 2, 4, 6 encoder layers × positional encoding yes/no | ~8 configs × 5 folds × 15 epochs |
| 2 | `revision_IJIS/02_exp_desbalance.py` | **R2.3** imbalance mitigation: focal loss, inverse class weights, oversampling | ~6 training runs |
| 3 | `revision_IJIS/03_exp_ml_clasico.py` | **R2.4** XGBoost and Random Forest on flow statistics | CPU, < 1 h |

---

## Step 0: regenerating the semi-flows

The semi-flow arrays are not stored in the repository (they occupy ~5.5 GB in
`uint16`). Step 0 regenerates them from the ISCXVPN2016 PCAPs and verifies that the
counts match the manuscript before any experiment is run.

**macOS / Linux:**
```bash
/opt/anaconda3/bin/python3 revision_IJIS/00_preprocesar_y_reproducir.py \
    --pcaps "/path/to/ISCXVPN2016_PCAPs" \
    --tshark /usr/local/bin/tshark
```

**Windows (Wireshark installed):**
```bat
python revision_IJIS\00_preprocesar_y_reproducir.py ^
    --pcaps "C:\path\to\ISCXVPN2016_PCAPs" ^
    --tshark "C:\Program Files\Wireshark\tshark.exe"
```

Expected semi-flow counts per class after preprocessing:

| Class | Semi-flows |
|---|---|
| Chat | 1,325 |
| Email | 168 |
| FileTransfer | 266,577 |
| Streaming | 207,405 |
| VoIP | 214,180 |

Expected test accuracy with the saved weights: **93.11%**

If counts differ, the most common cause is that video-call captures
(`*_video*`) are stored under VoIP in some copies of the dataset. Pass
`--videollamadas VoIP` if Streaming/VoIP counts are off.

---

## Original training configuration (for reference)

- Dataset: ISCXVPN2016 non-VPN subset, 5 classes
- Split: 90/10 stratified (`train_test_split`, `random_state=50`)
- Cross-validation: `StratifiedKFold(5, shuffle=True, random_state=50)`
- Model evaluated on test: the fold with highest validation accuracy (trained on 72% of data)
- Loss: categorical cross-entropy; optimiser: Adam (lr 3e-4); 15 epochs; batch 100
- Normalisation: each packet divided by 65,535 (token FFFF)
- Duplicate semi-flows removed per class before splitting
- Hardware: AMD Ryzen 7 5700X, 64 GB RAM, NVIDIA RTX 3090 — June 2023

---

## R2.2 — Depth search results

Best configuration: **2 encoder layers + sinusoidal positional encoding**

| Metric | Value |
|---|---|
| Test accuracy | 93.50% |
| Macro-F1 | 90.06% |
| Cohen's κ | 0.90 |
| MCC | 0.91 |
| Balanced accuracy | 88.4% |
| Parameters | 291,921 |
| Training time | ~311 min (Apple M4, 16 GB) |

Full results table: `revision_IJIS/resultados/exp_R2.2_profundidad/tabla_R2.2.csv`  
Best model JSON: `revision_IJIS/resultados/exp_R2.2_profundidad/capas2_PE-si_semilla0.json`

---

## R2.3 — Imbalance mitigation results (Email class)

| Loss function | Email recall | Email precision | Note |
|---|---|---|---|
| Cross-entropy (baseline) | 88.24% | 83.33% | Final model |
| Focal loss (γ = 2) | 76.47% | 92.86% | Worse recall |
| Inverse class weights | 94.12% | 4.28% | Not operationally viable |

Cross-entropy baseline retained as the final model.

---

## R2.4 — Classical ML baseline results

Trained on 23 per-flow statistics (packet length and inter-arrival time features),
same 90/10 stratified split as the Transformer.

| Model | Accuracy | Macro-F1 | κ | MCC |
|---|---|---|---|---|
| XGBoost | 99.39% | 97.34% | 0.991 | 0.991 |
| Random Forest | 99.36% | 97.40% | 0.990 | 0.990 |

Result files: `revision_IJIS/resultados/exp_R2.4_ml_clasico/xgboost.json`,
`random_forest.json`

---

## Notes on `src/modelos.py` corrections

Two bugs were corrected relative to the 2023 original code:

1. **Positional encoding:** the original `call` method returned the input unchanged
   and also copied column 0 into all dimensions. The corrected implementation applies
   standard sinusoidal positional encoding over packet positions (20 positions ×
   201 dimensions). With `positional_encoding=False` the model is identical to the
   2023 original.

2. **First LayerNormalization:** was computed but not connected into the graph (Keras
   removed it). Retained as default behaviour to allow loading the 2023 weights;
   set `norm_previa=True` to activate it.
