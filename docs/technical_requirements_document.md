# Technical Requirements Document (TRD): Project Drishti 👁️
**Real-Time AI Surveillance & Crowd Safety System Architecture**

* **Document Status**: Approved for Architecture Baseline
* **Author**: Senior Software Architect
* **Target Release**: Version 1.0 (MVP)
* **Date**: August 2026

---

## 1. Executive Summary & System Goals

**Project Drishti** is designed as a hybrid edge-cloud real-time computer vision and generative AI platform. The system ingests high-framerate RTSP/video feeds, performs localized object, fire, smoke, and crowd density detection via YOLOv11, aggregates spatial state telemetry, and leverages Google Gemini 2.5 Flash for high-level strategic reasoning and natural language querying.

### Key Architectural Constraints & Requirements:
* **Frame Ingestion Latency**: $\le 100\text{ ms}$ processing time per frame.
* **Alerting Latency**: $\le 3.0\text{ s}$ end-to-end (from frame anomaly to Twilio WhatsApp / n8n trigger).
* **AI Query Latency**: $\le 2.0\text{ s}$ for Gemini natural language responses.
* **Concurrency**: Support 4 parallel video streams per FastAPI worker node without GPU OOM (Out of Memory).

---

## 2. System Architecture & Data Flow

### 2.1 High-Level Architecture Diagram

```mermaid
graph TD
    subgraph EdgeIngestion["Edge & Ingestion Layer"]
        C1["CCTV Camera / RTSP Feed"]
        V1["Local Video Test Source"]
    end

    subgraph BackendCore["FastAPI Backend Processing Core"]
        IN["OpenCV Video Stream Reader"]
        DE["YOLOv11 Detection Engine (Objects/Fire)"]
        CE["Crowd Density & Anomaly Calculator"]
        SM["InMemory / Redis State Manager"]
        GE["Gemini 2.5 Strategic Intelligence Adapter"]
        AP["FastAPI REST & WebSocket Controllers"]
    end

    subgraph ExternalIntegrations["Notification & Automation Layer"]
        TW["Twilio WhatsApp API"]
        N8["n8n Webhook Engine"]
    end

    subgraph FrontendApp["Command Center Client"]
        UI["Next.js 15 Dashboard (React / Tailwind)"]
        WS["WebSocket Client / HLS Video Stream"]
    end

    C1 & V1 --> IN
    IN --> DE
    DE --> CE
    CE --> SM
    SM --> AP
    SM --> GE
    AP --> TW & N8
    AP <-->|WebSockets & REST| WS
    WS --> UI
    UI -->|NL Prompt Query| AP
```

### 2.2 End-to-End Data Pipeline Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Camera as RTSP/Video Stream
    participant Backend as FastAPI Server
    participant YOLO as YOLOv11 Engine
    participant State as State Manager
    participant Gemini as Gemini AI API
    participant UI as Next.js Dashboard
    participant Alert as Twilio / n8n

    Camera->>Backend: Push Frame Buffer
    Backend->>YOLO: Infer Frame (Fire, Smoke, Objects)
    YOLO-->>Backend: Bounding Boxes + Confidence Scores
    Backend->>State: Calculate Crowd Density ($m^2$) & Risk Score
    
    alt Risk Score > Threshold (Critical)
        Backend->>Alert: Trigger Twilio WhatsApp & n8n Webhook
        Backend->>Gemini: Request Situation Assessment Brief
        Gemini-->>Backend: Return Strategic Recommendations
    end

    State-->>UI: Broadcast Telemetry via WebSocket (30 fps metadata)
    UI->>Backend: User submits query ("What is current status?")
    Backend->>Gemini: Prompt + Current State Context
    Gemini-->>Backend: Answer text
    Backend-->>UI: Render LLM response
```

---

## 3. Technology Stack Specifications

### 3.1 Frontend Stack

| Layer / Library | Technology | Version | Rationale |
| :--- | :--- | :--- | :--- |
| **Framework** | Next.js (App Router) | 15.3+ | Server-side rendering (SSR) for low initial load, built-in API routes, fast client transitions. |
| **Language** | TypeScript | 5.x | Strict type safety for complex telemetry data schemas and real-time state. |
| **Styling** | Vanilla CSS + Tailwind CSS | 3.4+ | Modern, sleek dark mode aesthetics with responsive utility classes. |
| **Animations** | Framer Motion | 11.x | Smooth micro-animations for risk metric counters and alert cards. |
| **Icons** | Lucide React | Latest | Clean visual language for security command centers. |
| **Real-Time Data** | Native WebSockets API / Socket.io-client | Standard | Low-overhead bidirectional data streaming for bounding box overlays. |

### 3.2 Backend Stack

| Layer / Library | Technology | Version | Rationale |
| :--- | :--- | :--- | :--- |
| **Runtime & Core** | Python / FastAPI | 3.10+ / 0.111.0 | Asynchronous non-blocking I/O (`asyncio`), native OpenAPI generation, high throughput. |
| **Computer Vision** | OpenCV (`opencv-python-headless`) | 4.10+ | Frame decoding, resizing, matrix manipulation, and color-space conversions. |
| **Object Detection** | Ultralytics YOLOv11 (`ultralytics`) | 11.0+ | State-of-the-art inference speed and accuracy for person, object, fire, and smoke detection. |
| **LLM SDK** | Google Generative AI (`google-generativeai`) | 0.8+ | Native SDK for low-latency streaming calls to Gemini 2.5 Flash. |
| **HTTP / Webhooks** | `httpx` / `aiohttp` | Latest | Asynchronous outbound HTTP calls to n8n and Twilio without blocking main loop. |

---

## 4. Database, State Management & Persistence Layer

### 4.1 Hybrid Storage Strategy
1. **Transient State Engine (In-Memory / Redis)**:
   * Stores sliding 60-second window of frame detection summaries, current risk scores, active crowd density metrics, and camera health metadata.
   * Enables zero-disk-latency lookups when constructing prompt context for Gemini.
2. **Persistent Incident DB (SQLite / PostgreSQL)**:
   * **Schema: `incidents`**: `id`, `timestamp`, `camera_id`, `threat_level`, `hazard_type`, `density_score`, `gemini_summary`, `snapshot_url`.
   * **Schema: `audit_logs`**: `id`, `timestamp`, `user_id`, `action`, `query_text`, `system_response`.

```sql
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    camera_id TEXT NOT NULL,
    threat_level VARCHAR(20) CHECK (threat_level IN ('INFO', 'WARNING', 'CRITICAL')),
    hazard_type VARCHAR(50) NOT NULL,
    density_per_m2 FLOAT NOT NULL,
    risk_score INT NOT NULL,
    snapshot_path TEXT,
    gemini_assessment TEXT
);
```

---

## 5. Intelligence Layer & Gemini Integration Design

### 5.1 Gemini Prompt Engineering Strategy
The Strategic Intelligence Layer converts raw telemetry into a structured JSON payload passed to **Gemini 2.5 Flash**.

#### System Prompt Template:
```text
You are Drishti AI, an expert security command advisor for real-time video surveillance.
Analyze the provided detection telemetry and optical context.
Provide:
1. Threat Assessment (Single sentence)
2. Immediate Action Recommendations (Bullet points)
3. Operational Severity Level (INFO, WARNING, CRITICAL)
Keep response under 100 words. Be precise and authoritative.
```

#### Context Injection Payload:
```json
{
  "timestamp": "2026-08-08T19:31:00Z",
  "camera_zone": "Main Entrance Gate A",
  "crowd_density_per_m2": 4.2,
  "detected_objects": {"person": 42, "backpack": 3, "fire": 0, "smoke": 1},
  "trend": "Rapidly Increasing Density",
  "current_risk_score": 85
}
```

---

## 6. Authentication & API Specifications

### 6.1 Authentication Strategy (MVP & V2 Roadmap)
* **MVP Scope**: API Key Header verification (`X-Drishti-API-Key`) for internal REST endpoints and token-based query strings for WebSocket connections.
* **Production Scope**: JWT (JSON Web Tokens) with short-lived expiration (15 mins) and refresh tokens.

### 6.2 Key API Endpoints

#### 1. Real-Time Telemetry Stream (WebSocket)
`WS /ws/telemetry/{camera_id}`
* **Description**: Pushes real-time detection coordinates, frame metrics, and crowd density every $100\text{ ms}$.
* **Response Payload**:
```json
{
  "camera_id": "cam_01",
  "timestamp": 1786198260,
  "metrics": {
    "count_person": 18,
    "fire_detected": false,
    "density_m2": 2.1,
    "risk_score": 35
  },
  "boxes": [
    {"class": "person", "confidence": 0.91, "bbox": [120, 80, 200, 350]}
  ]
}
```

#### 2. Natural Language Query Endpoint (REST)
`POST /api/v1/intelligence/query`
* **Request Body**:
```json
{
  "query": "Is there any hazard detected near Sector 2?",
  "camera_id": "cam_02"
}
```
* **Response Body**:
```json
{
  "query": "Is there any hazard detected near Sector 2?",
  "answer": "No fire or smoke hazards detected. However, crowd density in Sector 2 is elevated at 3.8 persons/m².",
  "risk_score": 65,
  "timestamp": "2026-08-08T19:31:05Z"
}
```

#### 3. Trigger Emergency Webhook (REST - Internal)
`POST /api/v1/alerts/trigger`
* **Request Body**:
```json
{
  "camera_id": "cam_01",
  "hazard_type": "Fire Outbreak",
  "severity": "CRITICAL",
  "snapshot_base64": "...data..."
}
```

---

## 7. Infrastructure & Deployment Plan

### 7.1 Containerization with Docker Compose
The complete application stack is orchestrated via Docker Compose for uniform execution across dev, staging, and production environments.

```yaml
version: '3.8'

services:
  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - GEMINI_API_KEY=${GEMINI_API_KEY}
      - TWILIO_ACCOUNT_SID=${TWILIO_ACCOUNT_SID}
      - TWILIO_AUTH_TOKEN=${TWILIO_AUTH_TOKEN}
      - N8N_WEBHOOK_URL=${N8N_WEBHOOK_URL}
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    ports:
      - "3000:3000"
    depends_on:
      - backend
```

---

## 8. Security, Privacy & Compliance Controls

1. **Zero Biometric Indexing**: YOLOv11 detection pipeline strips facial features before telemetry processing. No face embeddings or identity matching are computed.
2. **Secrets Management**: API Keys (`GEMINI_API_KEY`, `TWILIO_AUTH_TOKEN`) stored exclusively in environment variables loaded via `.env` / HashiCorp Vault. Zero hardcoded credentials.
3. **Network Transport Security**: All external API traffic forced over HTTPS / WSS (TLS 1.3 encryption).
4. **Data Minimization**: Video frames are processed in-memory buffers; raw video clips are discarded after frame analysis unless flagged as a critical hazard audit snapshot.

---

## 9. Architecture Decision Records (ADRs)

### ADR-001: Selection of YOLOv11 over Legacy YOLOv8 / RT-DETR
* **Decision**: Adopt Ultralytics YOLOv11 for detection tasks.
* **Rationale**: YOLOv11 provides a $22\%$ reduction in parameter count with improved Mean Average Precision (mAP) and optimized TensorRT export capabilities, achieving sub-15ms inference latency per frame on standard GPU instances.

### ADR-002: Google Gemini 2.5 Flash over Gemini Pro / GPT-4o for Intelligence Layer
* **Decision**: Use Gemini 2.5 Flash via `google-generativeai`.
* **Rationale**: Sub-second response latency ($< 1.5\text{ s}$) is vital for emergency operations. Flash offers the optimal balance of multimodal capability, fast token generation speed, and low API cost.

### ADR-003: FastAPI Asynchronous Server Architecture
* **Decision**: Implement FastAPI over Django/Flask.
* **Rationale**: Native `async`/`await` support in FastAPI permits non-blocking video frame streaming alongside long-polling/WebSocket client connections and outbound HTTP webhook dispatches.

---
*End of Technical Requirements Document.*
