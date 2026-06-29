# Backend Simulation — Smart Yard Software Platform

Software dashboard and backend for the **Smart Truck Yard Management System**. This component provides a discrete-time yard simulation, trigger-driven resource recommendations, and a local supervisor dashboard for operational visibility and decision support.

Occupancy readings and gate plate events in a production deployment would come from physical sensors and cameras. In this repository, those inputs are **intentionally simulated** so the software platform can be developed, tested, and demonstrated independently of deployed hardware.

## Overview

The backend advances yard state in one-minute steps: trucks arrive at the gate, queue for docks, unload into per-dock staging areas, and clear into outbound zones. A recommendation engine re-evaluates resource assignments when operational triggers fire, and the dashboard exposes live state, supervisor controls, and analytics to a dock supervisor.

The system is **decision support**, not autopilot — supervisors review recommendations and explicitly accept or reject them.

## Purpose

- Model truck yard physics (unloading, staging, clearing, dock release) with explicit business rules.
- Generate plain-language resource-allocation recommendations when triggers occur.
- Provide a local web dashboard for live operations, queue history, and validation analytics.
- Run end-to-end without physical sensors by using a built-in stochastic arrival simulator.

This separation between the **software platform** and the **physical sensor layer** is an architectural choice. Computer vision modules in the parent repository produce real sensor-style outputs; this component consumes equivalent data through simulation until those modules are wired in.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Supervisor Dashboard                        │
│          (Vanilla HTML/CSS/JS — port 8787)                      │
└────────────────────────────┬────────────────────────────────────┘
                             │ REST JSON API
┌────────────────────────────▼────────────────────────────────────┐
│                   dashboard_runtime.py                          │
│         API payloads, supervisor inputs, apply/reject flow      │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                        engine.py                                │
│     Minute cycle orchestration, triggers, KPI snapshots         │
└───────┬────────────────────────────────────────────┬────────────┘
        │                                            │
┌───────▼──────────┐                    ┌────────────▼────────────┐
│  simulation.py   │                    │  recommendation.py    │
│  1-min physics,  │                    │  Candidate actions,     │
│  Poisson arrivals│                    │  lookahead scoring      │
└──────────────────┘                    └────────────┬────────────┘
                                                   │
                              ┌────────────────────▼────────────────────┐
                              │ forecasting / evaluation / verification│
                              │ ISE-style scenarios & validation cards  │
                              └─────────────────────────────────────────┘
```

**Single source of truth:** all live behavior is driven by `YardState` in `yard/models.py`.

| Module | Responsibility |
|--------|----------------|
| `yard/config.py` | Tunable parameters (rates, thresholds, truck mix) |
| `yard/models.py` | State, actions, triggers, KPI snapshots |
| `yard/simulation.py` | Minute-step physics and Poisson gate arrivals |
| `yard/recommendation.py` | Candidate generation and best-action selection |
| `yard/forecasting.py` | Low / baseline / high arrival scenarios |
| `yard/evaluation.py` | Replication-based action evaluation |
| `yard/verification.py` | Little's Law and CI half-width checks |
| `yard/engine.py` | Cycle orchestration and ISE output bundles |
| `yard/dashboard_runtime.py` | Dashboard-specific state and API shaping |
| `yard/dashboard_server.py` | HTTP server and static asset delivery |
| `yard/demo_runner.py` | CLI demonstration of simulation cycles |

Design details: [`docs/v1_system_design.md`](docs/v1_system_design.md)

## Dashboard Features

The dashboard is a single-page application served locally at `http://127.0.0.1:8787`.

### Operations page (5 sections)

1. **Live Operations** — KPI snapshot, supervisor input form (workers, forklifts, active docks), and simulation stepping controls (+1 min, +15 min).
2. **Dock & Staging** — Per-dock status table: phase, truck context, remaining load, staging occupancy, and resource assignments.
3. **Resource Panel** — Total, assigned, and idle workers and forklifts across the yard.
4. **Recommendation Panel** — Trigger-driven recommendation with rationale, KPI deltas, candidate scores, and accept/reject actions.
5. **Analytics** — Predicted KPIs, queue/staging/utilization trend charts, and ISE validation cards.

### Queue & Gate History page

- Current waiting queue (truck ID, type, load, gate arrival time).
- Completed gate history with arrival, departure, and total time in system.

### UI behavior

- 2-second auto-refresh polling of live state.
- Dark/light theme toggle (dark default, preference persisted in browser).
- Custom inline SVG charts (no external charting libraries).

## Backend Responsibilities

- **Simulation physics** — Unload from truck into staging, clear from staging, enforce staging capacity (100 units per dock), and release docks only when truck load and staging occupancy are both zero.
- **Resource logic** — Floor-loaded trucks use workers only; palletized trucks use forklifts only. Global assignment limits are enforced.
- **Trigger policy** — Re-evaluation fires on dock freed, staging threshold crossed (with hysteresis), or review timer reached — not on continuous polling.
- **Recommendation workflow** — Generate candidate actions, score via short lookahead simulation across forecast scenarios, present best action; supervisor apply updates live state immediately.
- **KPI snapshots** — Predicted wait, time in system, utilization, staging overflow risk, throughput, and forecast accuracy for dashboard consumption.

## Simulated Data Flow

In production, two sensor streams would feed the platform:

| Production input | Simulated equivalent in v1 |
|------------------|--------------------------|
| Staging occupancy from fixed camera | Per-dock `staging.occupancy_units` updated by simulation physics |
| Gate plate reads identifying arrivals | Poisson arrival generator with configurable rate and truck-type mix |

```
Built-in arrival simulator (Poisson)
        │
        ▼
  Gate queue ──► Dock assignment ──► Unload / clear physics
        │                                      │
        │                                      ▼
        │                              Staging occupancy
        │                                      │
        └──────────────► Trigger detection ◄───┘
                                │
                                ▼
                     Recommendation engine
                                │
                                ▼
                     Dashboard API (/api/state)
```

The computer vision components (`cv-occupancy-tracking`, `gate-plate-capture`) at the repository root produce JSON and plate text suitable for future integration. The v1 backend is self-contained and does not yet read those outputs.

## Folder Structure

```
backend-simulation/
├── README.md
├── pytest.ini
├── assets/                          # Dashboard screenshots for documentation
│   ├── analytics.png
│   ├── recommendation-panel.png
│   └── staging-and-resources.png
├── docs/
│   ├── v1_system_design.md          # Version-1 design specification
│   ├── phase2_implementation_plan.md
│   └── project_reference.md         # Detailed module reference
├── legacy/                          # Historical reference (not used at runtime)
│   ├── ise_engine.py
│   └── sample_output.json
├── tests/                           # pytest suite
└── yard/
    ├── config.py, models.py, simulation.py, engine.py
    ├── recommendation.py, forecasting.py, evaluation.py, verification.py
    ├── dashboard_runtime.py, dashboard_server.py, demo_runner.py
    └── static/dashboard/            # Dashboard SPA (HTML, CSS, JS)
```

## Installation

**Requirements:** Python 3.10+ (stdlib-only runtime; no `requirements.txt` needed for the active backend).

```bash
cd backend-simulation
pip install pytest    # only needed to run the test suite
```

## Running the Project

### Web dashboard (recommended)

```bash
python -m yard.dashboard_server
```

Open **http://127.0.0.1:8787**. Keep the terminal running while using the dashboard; stop with `Ctrl+C`.

Optional flags: `--host`, `--port`.

### CLI demo

```bash
python -m yard.demo_runner
```

Runs simulation cycles in the terminal without the web UI.

### Tests

```bash
pytest -q
```

## Technologies Used

| Layer | Stack |
|-------|-------|
| Backend | Python 3 — dataclasses, `http.server` (ThreadingHTTPServer), threading, statistics |
| Dashboard | Vanilla HTML5, CSS, ES modules — custom SVG line charts |
| Testing | pytest |
| Legacy reference | NumPy, Pandas, SciPy (`legacy/ise_engine.py` only) |

## Screenshots

The dashboard visualizes **simulated operational data**. The views below were captured during a local simulation run.

### Dock & staging with resource summary

Per-dock operational status, truck context, staging occupancy progression, and yard-wide resource availability.

![Dock and staging status with resource panel](assets/staging-and-resources.png)

### Recommendation panel

Trigger-driven recommendation with KPI deltas, resource rationale, candidate scores, and supervisor accept/reject workflow.

![Recommendation panel](assets/recommendation-panel.png)

### Analytics

Predicted KPIs, queue/staging/utilization trend charts, and forecast scenario cards.

![Analytics section](assets/analytics.png)
