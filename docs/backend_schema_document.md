# Backend Schema & Database Architecture Document: Project Drishti 👁️
**Real-Time AI Surveillance & Multi-Agent Backend Data Architecture**

* **Document Status**: Production Baseline
* **Author**: Senior Backend Engineer
* **Target Stack**: PostgreSQL 16+ / Redis 7+ / FastAPI / SQLAlchemy 2.0 / Pydantic v2
* **Date**: August 2026

---

## 1. Executive Summary & Storage Tier Architecture

Project Drishti employs a **hybrid multi-tier storage architecture** optimized for high-throughput frame telemetry, low-latency in-memory state distribution, and audit-compliant historical incident records.

```mermaid
graph TD
    subgraph StreamLayer["Tier 1: High-Speed In-Memory (Redis 7)"]
        R1["Sliding 60s Frame Telemetry Buffers"]
        R2["Live Agent Execution Locks & Latency Counters"]
        R3["WebSocket Pub/Sub Telemetry Channels"]
    end

    subgraph RelationalLayer["Tier 2: Relational Persistence (PostgreSQL 16)"]
        DB1["venues & camera_streams"]
        DB2["anomalies_incidents & autonomous_actions"]
        DB3["agent_actuators & audit_logs"]
        DB4["users & user_sessions"]
    end

    subgraph TimeSeriesLayer["Tier 3: Analytics & Density Trends (TimescaleDB / Hypertable)"]
        TS1["telemetry_density_series (1-second aggregation)"]
    end
```

---

## 2. Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    organizations ||--o{ users : "employs"
    organizations ||--o{ venues : "owns"
    venues ||--o{ camera_streams : "contains"
    venues ||--o{ anomalies_incidents : "occurs_at"
    camera_streams ||--o{ anomalies_incidents : "captures"
    agent_actuators ||--o{ anomalies_incidents : "detects"
    anomalies_incidents ||--o{ autonomous_actions : "triggers"
    users ||--o{ audit_logs : "performs"

    users {
        uuid id PK
        uuid organization_id FK
        string email UK
        string password_hash
        string role
        boolean is_active
    }

    venues {
        uuid id PK
        uuid organization_id FK
        string name
        float square_feet
        jsonb spatial_sectors_3x3
    }

    camera_streams {
        uuid id PK
        uuid venue_id FK
        string name
        string source_type
        string source_path
        string assigned_agent_type
        boolean is_active
    }

    agent_actuators {
        uuid id PK
        string agent_code UK
        string agent_name
        string category
        float last_latency_ms
        bigint invocation_count
    }

    anomalies_incidents {
        uuid id PK
        uuid venue_id FK
        uuid camera_id FK
        uuid detected_by_agent_id FK
        string threat_level
        string anomaly_code
        float crowd_density_per_m2
        int risk_score
        boolean fire_detected
        jsonb bounding_boxes_json
        text gemini_assessment
        timestamp created_at
    }

    autonomous_actions {
        uuid id PK
        uuid incident_id FK
        string action_name
        string execution_status
        string target_channel
        jsonb payload_data
        timestamp executed_at
    }
```

---

## 3. Relational Database Schema (SQL DDL Specifications)

### 3.1 Organizations & User Management Tables

```sql
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Organizations (Multi-Tenant Isolation)
CREATE TABLE organizations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255) NOT NULL,
    slug VARCHAR(100) UNIQUE NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Users Table
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(150) NOT NULL,
    role VARCHAR(50) NOT NULL CHECK (role IN ('SUPER_ADMIN', 'COMMAND_OPERATOR', 'SAFETY_DIRECTOR', 'FIELD_OFFICER')),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_users_org ON users(organization_id);
```

### 3.2 Venues & Camera Streams Tables

```sql
-- Venues Configuration
CREATE TABLE venues (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    square_feet NUMERIC(10, 2) NOT NULL DEFAULT 5000.00,
    spatial_sectors_3x3 JSONB NOT NULL DEFAULT '{
        "top_left": {"count": 0}, "top_center": {"count": 0}, "top_right": {"count": 0},
        "mid_left": {"count": 0}, "mid_center": {"count": 0}, "mid_right": {"count": 0},
        "bottom_left": {"count": 0}, "bottom_center": {"count": 0}, "bottom_right": {"count": 0}
    }'::jsonb,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Camera Streams
CREATE TABLE camera_streams (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    venue_id UUID NOT NULL REFERENCES venues(id) ON DELETE CASCADE,
    name VARCHAR(150) NOT NULL,
    source_type VARCHAR(50) NOT NULL CHECK (source_type IN ('webcam', 'file', 'rtsp')),
    source_path VARCHAR(500) NOT NULL,
    assigned_agent_type VARCHAR(50) NOT NULL DEFAULT 'VisionAgent',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_cameras_venue ON camera_streams(venue_id);
```

### 3.3 Multi-Agent Actuators Registry

```sql
CREATE TABLE agent_actuators (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    agent_code VARCHAR(50) UNIQUE NOT NULL, -- e.g., 'FireAgent', 'CrowdAgent', 'AnomalyAgent'
    agent_name VARCHAR(100) NOT NULL,
    category VARCHAR(50) NOT NULL CHECK (category IN ('EMERGENCY_SAFETY', 'COGNITIVE_INTELLIGENCE', 'TACTICAL_OPERATIONS')),
    description TEXT,
    last_latency_ms NUMERIC(8, 2) DEFAULT 0.0,
    invocation_count BIGINT DEFAULT 0,
    last_active_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Initial seed data for the 9 multi-agent actuators
INSERT INTO agent_actuators (agent_code, agent_name, category, description) VALUES
('FireAgent', 'Fire Agent', 'EMERGENCY_SAFETY', 'Handles fire detection, sprinkler activation, fire station contact'),
('CrowdAgent', 'Crowd Agent', 'EMERGENCY_SAFETY', 'Manages crowd density, gate control, crowd dispersal'),
('EvacAgent', 'Evac Agent', 'EMERGENCY_SAFETY', 'Coordinates evacuation routes, emergency exits, PA announcements'),
('AnomalyAgent', 'Anomaly Agent', 'COGNITIVE_INTELLIGENCE', 'Investigates unusual crowd behavior, suspicious activity'),
('ForecastAgent', 'Forecast Agent', 'COGNITIVE_INTELLIGENCE', 'Predicts crowd trends, escalation risk, resource needs'),
('MedicAgent', 'Medic Agent', 'COGNITIVE_INTELLIGENCE', 'Deploys medical teams for stampede, crush, or health emergencies'),
('DispatchAgent', 'Dispatch Agent', 'TACTICAL_OPERATIONS', 'Dispatches security personnel, law enforcement escalation'),
('LLMAgent', 'LLM Agent', 'TACTICAL_OPERATIONS', 'Generates natural language situation reports, executive summaries'),
('SecurityAgent', 'Security Agent', 'TACTICAL_OPERATIONS', 'Monitors access points, perimeter breaches, physical security');
```

### 3.4 Anomalies & Incidents Log Table

```sql
CREATE TABLE anomalies_incidents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    venue_id UUID NOT NULL REFERENCES venues(id) ON DELETE CASCADE,
    camera_id UUID REFERENCES camera_streams(id) ON DELETE SET NULL,
    detected_by_agent_id UUID REFERENCES agent_actuators(id) ON DELETE SET NULL,
    threat_level VARCHAR(20) NOT NULL CHECK (threat_level IN ('INFO', 'WARNING', 'CRITICAL')),
    anomaly_code VARCHAR(100) NOT NULL, -- e.g., 'SUDDEN_INFLUX', 'SUDDEN_DISPERSAL', 'FIRE_DETECTED'
    crowd_count INT NOT NULL DEFAULT 0,
    crowd_density_per_m2 NUMERIC(5, 2) NOT NULL DEFAULT 0.0,
    risk_score INT NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
    fire_detected BOOLEAN DEFAULT FALSE,
    bounding_boxes_json JSONB DEFAULT '[]'::jsonb,
    gemini_assessment TEXT,
    snapshot_url VARCHAR(500),
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_incidents_venue_time ON anomalies_incidents(venue_id, created_at DESC);
CREATE INDEX idx_incidents_threat ON anomalies_incidents(threat_level);
```

### 3.5 Autonomous Actions Execution Log Table

```sql
CREATE TABLE autonomous_actions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    incident_id UUID REFERENCES anomalies_incidents(id) ON DELETE CASCADE,
    action_name VARCHAR(150) NOT NULL, -- e.g., 'Dispatching Security Personnel', 'Twilio WhatsApp Alert'
    execution_status VARCHAR(50) NOT NULL CHECK (execution_status IN ('EXECUTED', 'PENDING', 'FAILED')),
    target_channel VARCHAR(50) NOT NULL, -- 'WHATSAPP', 'WEBHOOK_N8N', 'PA_SYSTEM'
    payload_data JSONB,
    executed_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_actions_incident ON autonomous_actions(incident_id);
```

---

## 4. In-Memory (Redis 7) Telemetry & Pub/Sub Schema

Redis is utilized for zero-latency frame processing and real-time state distribution.

### 4.1 Key-Value Data Structure

| Key Pattern | Type | Expiry | Purpose |
| :--- | :--- | :--- | :--- |
| `drishti:state:live` | `HASH` | No Expiry | Stores live telemetry state (`active_camera_id`, `crowd_count`, `density_level`, `risk_score`, `fire_status`). |
| `drishti:camera:{cam_id}:boxes` | `STRING (JSON)` | `5s` | Latest frame bounding box JSON array for canvas rendering. |
| `drishti:agent:{agent_code}:stats` | `HASH` | No Expiry | Stores `last_latency_ms`, `invocation_count`, `last_active_at`. |
| `drishti:lock:manual_override` | `STRING` | `300s` | Distributed execution lock during manual emergency override override. |

### 4.2 Pub/Sub Event Channels
1. **`drishti:channel:telemetry`**: Broadcasts 30 FPS bounding box and sector metrics to Next.js WebSockets.
2. **`drishti:channel:alerts`**: Broadcasts newly detected critical anomaly events instantly to all active frontend sessions.

---

## 5. Authentication, Permissions & Role-Based Access Control (RBAC)

### 5.1 Authentication Flow (JWT Strategy)
* **Access Tokens**: Short-lived JWTs (15 min validity) signed with `HS256` or `RS256`. Payload contains `sub` (User UUID), `org_id`, `role`, and `exp`.
* **Refresh Tokens**: Stored in HTTP-only `Secure` cookies with 7-day expiration, backed by database session validation in `user_sessions`.

### 5.2 RBAC Permission Matrix

| Role | Access Live Stream | Execute Manual Override | View Analytics | Configure Webhooks & Cameras | User Management |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SUPER_ADMIN`** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`SAFETY_DIRECTOR`** | ✅ | ✅ | ✅ | ✅ | ❌ |
| **`COMMAND_OPERATOR`**| ✅ | ✅ | ✅ | ❌ | ❌ |
| **`FIELD_OFFICER`** | ✅ | ❌ | ❌ | ❌ | ❌ |

---

## 6. Optimization, Indexing & Partitioning Strategy

1. **Table Partitioning on `anomalies_incidents`**: Partitioned by range on column `created_at` (Monthly partitions) to maintain low B-Tree index depth as incident count grows into millions.
2. **JSONB Indexing**: GIN Index created on `anomalies_incidents.bounding_boxes_json` for spatial query filtering.
3. **Connection Pooling**: PgBouncer / SQLAlchemy AsyncEngine connection pool tuned for 20 max connections per worker node.

---
*End of Backend Schema & Database Architecture Document.*
