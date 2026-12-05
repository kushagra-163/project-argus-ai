# 🛡️ PROJECT ARGUS — Automated Industrial Defect Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CUDA GPU Accelerated](https://img.shields.io/badge/CUDA-RTX_GPU_Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)

> **Software-Only Prototype & Decision-Support System designed for high-speed cold-rolled steel surface defect inspection.**
> Real-time machine vision inference and executive dashboard analytics targeting Bosch Tier-1 manufacturing specification standards. Project Argus operates strictly as a software decision-support prototype and is **not connected to physical cameras, PLCs, line-halt relays, sorting arms, or factory equipment**.

---

## 📊 Model Specifications & Benchmark Metrics

Experiments were evaluated using the public Severstal Steel Defect Detection Dataset. E1–E3 are historical YOLOv8s experiments; E5 and E7 are later YOLOv8m experiments.

| Experiment | Model | Precision | Recall | mAP@50 | mAP@50–95 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| E1 | YOLOv8s | 61.49% | 55.70% | 58.15% | 27.79% |
| E2 | YOLOv8s | 63.18% | 53.02% | 48.81% | 22.88% |
| E3 | YOLOv8s | 56.05% | 56.88% | 47.57% | 23.13% |
| E5 | YOLOv8m | 61.10% | 55.60% | 58.96% | 28.20% |
| E7 | YOLOv8m | 64.93% | 56.01% | 59.52% | 28.71% |

E7 has the highest recorded mAP@50 among these experiments. It is not necessarily better at every confidence threshold or for every defect class.

**Evaluation note:** E1–E3 values come from their saved experiment results.csv files. E5/E7 values come from recorded revalidation results. Refer to the corresponding experiment artifacts for evaluation settings and provenance.

---
## ⚠️ Limitations & Demo Scope

1. **Software-Only Prototype**: Project Argus is a decision-support prototype. It does not control physical hardware, trigger PLC line-halt relays, or activate material sorting bins. All displayed actions and SOP protocols are advisory recommendations.
2. **Benchmark Evaluation Scope**: The latest recorded E7 revalidation achieved 59.52% mAP@50 on the open Severstal benchmark dataset; this is not validated Bosch plant production data.
3. **Simulated Analytics**: Metrics in the *Batch Analytics* tab and the *Simulated Defect Ratio* KPI reflect simulated demo feeds, not live factory line scrap measurements.
4. **Static Sample Audit Trail**: Shift audit log entries in the UI and PDF export are static sample records provided for demonstration.

---

## 🚀 Quick Start & Execution

### Option 1: One-Click Execution (Windows)
Double-click `run_app.bat` in the project root directory:
```cmd
run_app.bat
```

### Option 2: Manual Terminal Execution
```bash
# 1. Navigate to project directory
cd D:\project_argus

# 2. Activate Python Virtual Environment
call venv\Scripts\activate

# 3. Launch Streamlit Terminal
streamlit run src/evaluation/dashboard_app.py
```

Access the live dashboard at **`http://localhost:8501`**.

---

## 🛠️ Key Dashboard Features

1. **Top KPI Metrics Bar**: High-density executive cards displaying *Total Inspected*, *Simulated Defect Ratio %*, *YOLO Latency*, and *System Status*.
2. **Hero Inspection Stream**: Full-width high-contrast rendering of $1600 \times 256$ steel frames with real-time OpenCV bounding box overlays.
3. **Live Conveyor Simulation Mode**: Automated conveyor belt cycle simulation updating metrics, overlays, and charts dynamically every 2.5 seconds.
4. **Real High-Quality PDF Auditing**: One-click generation of ReportLab PDF audit reports containing embedded YOLO annotated frame images, severity badges, and recent audit logs.
5. **Plotly Executive Visual Analytics**: Interactive donut charts, hourly defect frequency bar graphs, and model confidence stability line charts.




