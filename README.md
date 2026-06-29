# Smart Truck Yard Management System

An integrated software engineering project for **warehouse truck yard operations** — combining a simulation-backed operations platform, staging-area occupancy computer vision, and gate license plate capture. The system is designed as a modular monorepo where each component can be developed, tested, and demonstrated independently.

## Project Overview

Truck yards at distribution centers must coordinate gate arrivals, dock assignments, staging capacity, and labor/equipment allocation under time pressure. This project addresses that problem with three cooperating components:

1. **Backend simulation & dashboard** — Minute-by-minute yard physics, trigger-driven recommendations, and a supervisor web UI.
2. **CV occupancy tracking** — Grid-based staging-area occupancy from a fixed camera feed.
3. **Gate plate capture** — KSA license plate detection and OCR at the gate.

The software platform intentionally uses **simulated occupancy and throughput data** in place of live sensor feeds. Physical cameras and sensors are a separate deployment layer; the repository demonstrates the software architecture without requiring yard hardware.

## Motivation

Modern yard management benefits from:

- **Visibility** — Supervisors need a live picture of docks, staging pressure, queues, and resource utilization.
- **Decision support** — Resource moves should be recommended with clear rationale, not left to ad-hoc judgment alone.
- **Sensor integration readiness** — Computer vision can supply occupancy and identity data that software platforms consume.

This project implements each layer as a focused, testable module with documented outputs, evaluation evidence, and a path toward production wiring.

## Key Capabilities

| Area | What the system does |
|------|----------------------|
| Yard simulation | Discrete-time physics for unloading, staging, clearing, and dock release with explicit business rules |
| Recommendations | Trigger-driven re-evaluation with lookahead scoring and supervisor accept/reject workflow |
| Operations dashboard | Local web UI with live state, analytics charts, queue history, and theme support |
| Staging occupancy CV | ROI grid classifier with temporal smoothing and JSON status output |
| Gate plate CV | YOLOv8 detection + EasyOCR with KSA format validation and spatial voting |

## High-Level System Architecture

```mermaid
flowchart TB
    subgraph sensors["Physical Layer (out of repo scope)"]
        CAM_STAGING["Staging camera"]
        CAM_GATE["Gate camera"]
    end

    subgraph cv["Computer Vision Components"]
        OCC["cv-occupancy-tracking<br/>Grid occupancy → JSON"]
        GATE["gate-plate-capture<br/>Plate detect + OCR"]
    end

    subgraph software["Software Platform"]
        SIM["Simulation engine<br/>Poisson arrivals + yard physics"]
        REC["Recommendation engine<br/>Trigger-driven scoring"]
        DASH["Supervisor dashboard<br/>HTTP API + SPA"]
    end

    CAM_STAGING -.-> OCC
    CAM_GATE -.-> GATE

    OCC -.->|"staging_occupancy.json"| SIM
    GATE -.->|"plate events"| SIM

    SIM --> REC --> DASH

    SIMULATOR["Built-in arrival simulator<br/>(v1 default input)"] --> SIM
```

In the current v1 implementation, the backend runs on the **built-in simulator**. CV outputs are produced and evaluated independently; integration wiring is a future step documented in each component README.

## Repository Structure

```
Smart Truck Yard Management System/
├── backend-simulation/       # Yard backend, simulation, and supervisor dashboard
├── cv-occupancy-tracking/    # Staging-area occupancy CV pipeline
├── gate-plate-capture/       # Gate plate detection and OCR
└── README.md                 # This file
```

## Components

### [`backend-simulation/`](backend-simulation/)

The software dashboard and backend. Runs a 1-minute discrete simulation of truck yard operations, detects operational triggers, generates resource-allocation recommendations, and serves a local supervisor dashboard at port **8787**.

- Simulated gate arrivals (Poisson) stand in for plate-camera events.
- Simulated per-dock staging occupancy stands in for camera-based occupancy reads.
- Includes pytest coverage for simulation, triggers, recommendations, and dashboard API contracts.

**→ Full documentation:** [`backend-simulation/README.md`](backend-simulation/README.md)

### [`cv-occupancy-tracking/`](cv-occupancy-tracking/)

Real-time warehouse staging-area occupancy from a fixed camera. Divides a region of interest into a configurable grid, classifies cells with a hybrid v4.1 detector, and writes periodic JSON status (e.g. `outputs/staging_occupancy.json`).

Includes ground-truth labeling tools, accuracy proof video generation, and evaluation evidence on bundled video.

**→ Full documentation:** [`cv-occupancy-tracking/README.md`](cv-occupancy-tracking/README.md)

### [`gate-plate-capture/`](gate-plate-capture/)

Saudi (KSA) license plate detection and English-character OCR for gate entry. Uses a custom YOLOv8 model (`models/best.pt`) and EasyOCR with KSA layout splitting, format validation, and spatial voting across frames.

Includes image-level evaluation against an 86-image labeled test set.

**→ Full documentation:** [`gate-plate-capture/README.md`](gate-plate-capture/README.md)

## Technologies Used

| Component | Primary stack |
|-----------|---------------|
| `backend-simulation` | Python 3 (stdlib), vanilla HTML/CSS/JS, pytest |
| `cv-occupancy-tracking` | Python 3.10–3.12, OpenCV Contrib, NumPy |
| `gate-plate-capture` | Python 3.10–3.12, Ultralytics YOLOv8, EasyOCR, PyTorch, OpenCV |

## System Workflow

1. **Gate arrival** — In production, a plate camera identifies incoming trucks. In v1, the backend's Poisson arrival simulator generates trucks with configurable type mix.
2. **Queue & dispatch** — Trucks wait in a gate queue and are assigned to fully available docks (zero remaining load and zero staging occupancy).
3. **Unload & clear** — Each dock unloads truck load into a staging area and clears staging into outbound flow. Floor loads use workers; palletized loads use forklifts.
4. **Trigger & recommend** — When a dock frees, staging crosses a threshold, or a review timer fires, the engine evaluates candidate resource moves and presents a recommendation.
5. **Supervisor decision** — The dashboard supervisor accepts or rejects the recommendation; accepted moves update live state immediately.
6. **Occupancy sensing (CV)** — The occupancy pipeline independently monitors staging grid cells and publishes JSON occupancy metrics suitable for feeding the simulation layer.
7. **Plate capture (CV)** — The gate pipeline independently detects and reads plates for access logging, suitable for feeding arrival events.

Steps 6–7 run as standalone pipelines today. See component READMEs for installation and evaluation.

## Screenshots

### Supervisor dashboard (simulated data)

The backend dashboard visualizes operational state from the built-in simulator — docks, staging, resources, recommendations, and analytics.

| Dock & staging | Recommendation panel | Analytics |
|:---:|:---:|:---:|
| ![Dock and staging](backend-simulation/assets/staging-and-resources.png) | ![Recommendation panel](backend-simulation/assets/recommendation-panel.png) | ![Analytics](backend-simulation/assets/analytics.png) |

More detail: [`backend-simulation/README.md#screenshots`](backend-simulation/README.md#screenshots)

## Demo Images

### Staging occupancy computer vision

Evidence from the occupancy tracking evaluation pipeline (bundled video and ground truth):

| Ground-truth labeling | Frame-by-frame comparison | Accuracy summary |
|:---:|:---:|:---:|
| ![Ground-truth labeling](cv-occupancy-tracking/assets/ground_truth_labeling.png) | ![Frame comparison](cv-occupancy-tracking/assets/frame_by_frame_comparison.png) | ![Accuracy output](cv-occupancy-tracking/assets/accuracy_console_output.png) |

Metrics and run instructions: [`cv-occupancy-tracking/README.md#results`](cv-occupancy-tracking/README.md#results)

### Gate plate capture

The gate component includes a labeled test set and evaluation script. Run live capture with `--show` to generate annotated previews, or see [`gate-plate-capture/README.md#results`](gate-plate-capture/README.md#results) for detection accuracy on the bundled 86-image test set.

## Getting Started

Each component is self-contained. Clone the repository and follow the README in the component you want to run.

### Backend dashboard

```bash
cd backend-simulation
python -m yard.dashboard_server
# Open http://127.0.0.1:8787
```

### Occupancy tracking

```bash
cd cv-occupancy-tracking
python -m venv venv && venv\Scripts\activate    # Windows
pip install -r requirements.txt
python src/pipeline.py
```

### Gate plate capture

```bash
cd gate-plate-capture
python -m venv venv && venv\Scripts\activate    # Windows
pip install -r requirements.txt
python src/plate_capture.py --show
```

### Run backend tests

```bash
cd backend-simulation
pip install pytest
pytest -q
```

---

For architecture deep-dives, evaluation evidence, and configuration options, see each component's README.
