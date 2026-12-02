# From Packets to Tokens: A Transformer Framework for Real-Time Network Traffic Classification

**Journal:** International Journal of Intelligent Systems (IJIS)  
**Authors:** Alberto Nogales, Arancha Ciprián, Ana María Maitín López  
**Submission ID:** a7ad189f-64cf-4240-8b6a-00022ee3596b

---

## Overview

This repository contains the code, data scripts, and table-reproduction scripts for the manuscript *From Packets to Tokens: A Transformer Framework for Real-Time Network Traffic Classification*.

The work builds on a network traffic classification project originally developed as a degree thesis by Carlos Arranz Luque under the supervision of Ana María Maitín López at the Centro de Innovación en Educación y Cultura (CEIEC), Universidad Francisco de Vitoria, 2022–2023. The current manuscript extends that work with a full hyperparameter revision, classical ML baselines, and a live real-time and cross-application OOD evaluation.

---

## Repository structure

```
├── src/                            Model and preprocessing source code
│   ├── modelos.py                  Transformer and LSTM architectures
│   ├── procesamiento_pcap.py       PCAP → semi-flow extraction (nt2txt)
│   ├── procesamiento_flujos.py     Semi-flow filtering and batching
│   └── tiempo_real.py              Real-time inference loop
│
├── revision_IJIS/                  Revision experiments (IJIS Round 2)
│   ├── 00_preprocesar_y_reproducir.py   Regenerate semi-flows from PCAPs + verify
│   ├── 01_exp_profundidad.py            R2.2: depth search (1/2/4/6 layers × PE)
│   ├── 02_exp_desbalance.py             R2.3: focal loss and class-weight experiments
│   ├── 03_exp_ml_clasico.py             R2.4: XGBoost and Random Forest baselines
│   ├── resultados/                      JSON result files for all configurations
│   └── EXPERIMENTS.md                   Detailed reproduction instructions
│
├── Paper_Tables_and_Figures/       Scripts that reproduce every table and figure
│   ├── Table_1_Dataset_Stats/
│   ├── Table_2_Preprocessing_Search/
│   ├── Table_3_Hyperparameter_Tuning/
│   ├── Table_4_PerClass_Performance/
│   ├── Table_5_RealTime_InDistribution/
│   ├── Table_6_OOD_Generalization/
│   ├── Baseline_Comparison/
│   └── Figure_4_Confusion_Matrix/
│
├── config/                         Model configuration files
├── Resultados/                     Original 2023 model weights and confusion matrices
└── requirements.txt                Python dependencies
```

---

## Reproducing the paper tables

All table scripts read from pre-computed result files and require no GPU. Run from the
repository root with the Anaconda Python interpreter:

```bash
# Table 3 — Hyperparameter tuning (depth search)
/opt/anaconda3/bin/python3 Paper_Tables_and_Figures/Table_3_Hyperparameter_Tuning/table3_hyperparameter_tuning.py

# Table 4 — Per-class performance (best model)
/opt/anaconda3/bin/python3 Paper_Tables_and_Figures/Table_4_PerClass_Performance/table4_perclass_performance.py

# Table 5 — Real-time in-distribution results
/opt/anaconda3/bin/python3 Paper_Tables_and_Figures/Table_5_RealTime_InDistribution/table5_realtime_indistribution.py

# Table 6 — OOD cross-application results
/opt/anaconda3/bin/python3 Paper_Tables_and_Figures/Table_6_OOD_Generalization/table6_ood_generalization.py

# Table 7 — Baseline comparison (Transformer vs LSTM vs XGBoost vs RF)
/opt/anaconda3/bin/python3 Paper_Tables_and_Figures/Baseline_Comparison/baseline_comparison.py
```

---

## Reproducing the revision experiments from scratch

See [`revision_IJIS/EXPERIMENTS.md`](revision_IJIS/EXPERIMENTS.md) for step-by-step
instructions. The full pipeline requires the ISCXVPN2016 PCAPs (available at
[https://www.unb.ca/cic/datasets/vpn.html](https://www.unb.ca/cic/datasets/vpn.html)),
TShark, and a machine with at least 16 GB RAM.

---

## Model weights

The trained model weights (`pesos.pkl`) are deposited at:  
**[Zenodo DOI — to be added before final publication]**

Place the file at `Resultados/Resultados_TransformerSimple/` to run the verification
step in `revision_IJIS/00_preprocesar_y_reproducir.py`.

---

## Dependencies

```bash
pip install -r requirements.txt
```

Tested on Python 3.10, macOS 15.6.1 (Apple M4). Core dependencies:

| Package | Version |
|---|---|
| tensorflow | 2.15 |
| scikit-learn | 1.4 |
| xgboost | 2.0 |
| pandas | 2.1 |
| scipy | 1.11 |
| numpy | 1.26 |

---

## Data availability

- **ISCXVPN2016** (training dataset): publicly available at the Canadian Institute for
  Cybersecurity — [https://www.unb.ca/cic/datasets/vpn.html](https://www.unb.ca/cic/datasets/vpn.html).
  We used the non-VPN subset (109 PCAP files, 5 classes: Chat, Email, FileTransfer,
  Streaming, VoIP).
- **Real-time and OOD captures** (November 2026 campaign): available on request,
  subject to privacy constraints. Contact the corresponding author.

---

## License

MIT License — see [LICENSE](LICENSE).
