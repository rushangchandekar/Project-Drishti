# Implementation Plan: Project Drishti 👁️
**End-to-End Execution Plan for Building & Scaling Drishti Command Center**

* **Document Status**: Ready for Execution
* **Author**: Senior Full-Stack Engineer & Technical Project Manager
* **Target Architecture**: FastAPI (Python 3.10+) / Next.js 15 / PostgreSQL / Redis / YOLOv11 / Gemini 2.5 Flash / Twilio / n8n
* **Date**: August 2026

---

## 1. Executive Summary & Timeline Overview

This document outlines the step-by-step engineering roadmap for building, refining, and deploying **Project Drishti**. The implementation plan is structured into 8 sequential phases to ensure solid foundational architecture, robust security, and seamless multi-agent AI execution.

```mermaid
graph TD
    subgraph CoreInfra["Phase 1 & 2: Core Infrastructure"]
        P1["Phase 1: Environment & Project Setup"] --> P2["Phase 2: Database & Authentication Layer"]
    end

    subgraph CoreFrontend["Phase 3 & 4: Frontend & AI Engine"]
        P2 --> P3["Phase 3: Core UI Framework & Command Center"]
        P3 --> P4["Phase 4: Main Features & 9-Agent Engine"]
    end

    subgraph AutomationsOps["Phase 5 to 8: Automations & Production"]
        P4 --> P5["Phase 5: Integrations (Twilio & n8n)"]
        P5 --> P6["Phase 6: Testing & Benchmarking"]
        P6 --> P7["Phase 7: Containerization & Deployment"]
        P7 --> P8["Phase 8: Final Polish & Security Audit"]
    end
```

---

## 2. Phase-by-Phase Technical Implementation Plan

---

### Phase 1: Environment & Project Setup

#### Objective:
Establish the unified monorepo development environment, configure Python dependencies, setup Node.js Next.js workspace, and enforce code linting/formatting rules.

#### Step-by-Step Tasks:
1. **Repository Structure Initialization**:
   - Verify monorepo directory layout: `backend/`, `frontend/`, `data/`.
   - Setup `.gitignore` excluding `venv/`, `node_modules/`, `.env`, `.next/`, and `.pt` model weights.
2. **Backend Setup**:
   - Initialize Python 3.10+ virtual environment (`python -m venv venv`).
   - Install core requirements: `fastapi`, `uvicorn`, `opencv-python-headless`, `ultralytics`, `google-generativeai`, `pydantic`, `httpx`, `sqlalchemy`, `asyncpg`, `redis`.
   - Validate `.env` configuration for `GEMINI_API_KEY`, `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `N8N_WEBHOOK_URL`.
3. **Frontend Setup**:
   - Initialize Next.js 15 App Router workspace with Tailwind CSS, Lucide Icons, and Framer Motion (`npm install`).

#### Phase 1 Deliverables:
* [x] Fully configured monorepo environment running FastAPI (`http://localhost:8000`) and Next.js (`http://localhost:3000`).
* [x] Standardized `.env.example` template file.
* [x] CI linting configuration (`ESLint`, `Flake8`).

---

### Phase 2: Database Schema & Authentication Layer

#### Objective:
Provision PostgreSQL and Redis instances, execute SQL DDL migration scripts, implement JWT authentication, and set up Role-Based Access Control (RBAC).

#### Step-by-Step Tasks:
1. **Database Provisioning**:
   - Spin up PostgreSQL 16 and Redis 7 containers locally via Docker Compose.
2. **Relational Schema Migration (SQLAlchemy / Alembic)**:
   - Create tables for `organizations`, `users`, `venues`, `camera_streams`, `agent_actuators`, `anomalies_incidents`, `autonomous_actions`, and `audit_logs`.
   - Seed `agent_actuators` table with the 9 core actuators (`FireAgent`, `CrowdAgent`, `EvacAgent`, `AnomalyAgent`, `ForecastAgent`, `MedicAgent`, `DispatchAgent`, `LLMAgent`, `SecurityAgent`).
3. **Authentication Implementation**:
   - Build `/api/v1/auth/login` and `/api/v1/auth/refresh` FastAPI endpoints.
   - Implement bcrypt password hashing and OAuth2 Password Bearer flow.
   - Attach JWT validation middleware for protected API endpoints.

#### Phase 2 Deliverables:
* [ ] Applied database migrations with seed data for 9 agents.
* [ ] Secure Auth system supporting JWT login and role verification (`SUPER_ADMIN`, `COMMAND_OPERATOR`).
* [ ] Redis Pub/Sub channels initialized for telemetry streaming.

---

### Phase 3: Core UI Framework & Command Center Dashboard

#### Objective:
Construct the Next.js dark glassmorphism dashboard UI matching the live design brief (Top Bar, Vertical 4-Tab Sidebar, Active Feeds Selector, 3x3 Spatial Grid, and Gemini Chat Widget).

#### Step-by-Step Tasks:
1. **Layout Shell (`Dashboard.jsx`, `TopBar.jsx`, `Sidebar.jsx`)**:
   - Build top bar with venue selector dropdown, live streaming counter, system status pill, and red `🚨 Manual Override` button.
   - Implement vertical 4-tab sidebar navigation.
2. **Main Feed View (`SpatialMap.jsx` + `LiveFeedOverlay.jsx`)**:
   - Render 3x3 spatial grid overlay (`Top Left` to `Bottom Right`).
   - Implement picture-in-picture (PIP) canvas layer for live stream rendering with bounding box support.
3. **Active Feeds Switcher (`CameraSelector.jsx`)**:
   - Create horizontal thumbnail tray displaying 6 camera feeds.
   - Wire feed click events to trigger `POST /switch-source` backend source switching.
4. **Floating AI Assistant Widget (`GeminiChat.jsx`)**:
   - Build floating bottom-right chat window supporting minimize (`-`), expand (`↗`), and close (`✕`).

#### Phase 3 Deliverables:
* [ ] Complete desktop and responsive UI shell.
* [ ] Interactive camera feed switching and tab navigation.
* [ ] Functioning Gemini chat UI component.

---

### Phase 4: Main Features & Multi-Agent Intelligence Engine

#### Objective:
Integrate YOLOv11 computer vision detection models, build real-time spatial density and fire detection algorithms, and establish the 9-agent orchestrator panel and Gemini prompt reasoning pipeline.

#### Step-by-Step Tasks:
1. **Computer Vision Inference Pipeline (`video_processing.py`, `detection/`)**:
   - Load `yolo11n.pt` weights for real-time person, bag, and equipment detection.
   - Implement hybrid color-space HSV fire and smoke detection heuristics.
   - Calculate m² crowd density and dynamic risk scores (0–100%).
2. **Agent Orchestrator Dashboard (`AgentExecutionPanel.jsx`)**:
   - Render 3-column tactical agent grid (Emergency & Safety, Cognitive Intelligence, Tactical Operations).
   - Wire live WebSocket latency data (`ms`) and invocation counters into agent cards.
3. **Gemini 2.5 Flash Decision Engine (`decision_engine.py`)**:
   - Build system prompt template injecting current frame telemetry context.
   - Implement `/api/v1/intelligence/query` endpoint with streaming text support.

#### Phase 4 Deliverables:
* [ ] Real-time video frame inference yielding bounding box overlays at $\ge 30\text{ FPS}$.
* [ ] Functional 9-agent orchestrator dashboard displaying live agent latency and task prompts.
* [ ] Sub-2-second natural language query processing via Google Gemini 2.5 Flash.

---

### Phase 5: External Integrations & Webhook Automations

#### Objective:
Connect Twilio WhatsApp API for automated emergency alerts and wire n8n webhook triggers for external physical/network actuation.

#### Step-by-Step Tasks:
1. **Twilio Mobile Dispatch (`twilio_service.py`)**:
   - Build automated WhatsApp message payload generator containing hazard snapshot URL, threat score, and camera location details.
   - Trigger dispatch when threat level reaches `CRITICAL` or manual override is clicked.
2. **n8n Webhook Engine (`webhooks.py`)**:
   - Implement async webhook dispatcher for n8n workflow execution (e.g. siren activation, door lock trigger).
3. **Notifications Log Screen (`NotificationScreen.jsx`)**:
   - Build chronological event log displaying anomaly alerts and autonomous action statuses (`🟢 Executed`).

#### Phase 5 Deliverables:
* [ ] End-to-end automated WhatsApp emergency alert dispatch.
* [ ] Functioning n8n webhook payload integration.
* [ ] Verified notifications event log tab in UI.

---

### Phase 6: Comprehensive Testing, Quality Assurance & Benchmarking

#### Objective:
Execute unit testing, latency benchmarking, load testing, and edge-case validation.

#### Step-by-Step Tasks:
1. **Backend Testing (`pytest`)**:
   - Write unit tests for detection calculators, state manager, and API endpoints.
2. **Performance Benchmarking**:
   - Verify frame processing latency $\le 100\text{ ms}$ per worker node.
   - Confirm Gemini NL query response time $\le 2.0\text{ s}$.
3. **Frontend E2E Testing (Cypress / Playwright)**:
   - Test tab navigation, camera switching, alert stack filtering, and chat widget interactions.

#### Phase 6 Deliverables:
* [ ] Test suite passing with $\ge 85\%$ code coverage.
* [ ] Latency benchmarking report proving sub-3s end-to-end alerting.

---

### Phase 7: Production Containerization & Deployment

#### Objective:
Package backend and frontend into production Docker images, configure GPU acceleration, and deploy via Docker Compose.

#### Step-by-Step Tasks:
1. **Container Optimization**:
   - Create multi-stage `Dockerfile` for FastAPI backend and Next.js frontend.
2. **Orchestration Configuration (`docker-compose.yml`)**:
   - Configure container networking, persistent volume mounts, and NVIDIA GPU runtime pass-through (`nvidia-container-toolkit`).

#### Phase 7 Deliverables:
* [ ] Production-ready `Dockerfile` and `docker-compose.yml` configurations.
* [ ] Successfully deployed single-command stack (`docker compose up --build`).

---

### Phase 8: Final Polish, Security Audit & User Acceptance Testing (UAT)

#### Objective:
Conduct security audit, enforce PII privacy controls, polish animations, and perform UAT sign-off.

#### Step-by-Step Tasks:
1. **Security Audit**:
   - Verify zero hardcoded secrets in codebase.
   - Confirm PII redaction (no facial feature indexing).
2. **UI Micro-Interactions**:
   - Refine Framer Motion card animations, hover states, and smooth metric counters.
3. **Final Walkthrough & Sign-off**:
   - Conduct full end-to-end scenario test (Fire detection ➔ Alert broadcast ➔ WhatsApp dispatch ➔ Gemini query response).

#### Phase 8 Deliverables:
* [ ] Completed security audit sign-off.
* [ ] Production-ready v1.0 release of Project Drishti.

---

## 3. Summary of Deliverables Checklist

| Phase | Phase Name | Primary Deliverables | Status |
| :--- | :--- | :--- | :---: |
| **Phase 1** | Environment & Setup | Monorepo structure, `.env` config, core dependencies | ✅ Completed |
| **Phase 2** | DB & Auth Layer | PostgreSQL schema, Redis setup, JWT Auth, 9-Agent seed data | ⏳ Pending |
| **Phase 3** | Core UI Framework | Dark glassmorphism dashboard shell, 3x3 Spatial map, Gemini Chat UI | ✅ Completed |
| **Phase 4** | Main AI Engine | YOLOv11 detection, Gemini 2.5 Flash engine, 9-Agent dashboard | ✅ Completed |
| **Phase 5** | Integrations | Twilio WhatsApp alerts, n8n webhooks, Notifications screen | ✅ Completed |
| **Phase 6** | Testing & Benchmarking | `pytest` suite, E2E tests, sub-3s latency verification | ⏳ Pending |
| **Phase 7** | Deployment | Docker Compose with GPU runtime support | ⏳ Pending |
| **Phase 8** | Final Polish | PII audit, UI animation polish, final UAT walkthrough | ⏳ Pending |

---
*End of Implementation Plan.*
