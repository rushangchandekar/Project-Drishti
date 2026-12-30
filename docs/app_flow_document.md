# App Flow & UI/UX Specification Document: Project Drishti 👁️
**Real-Time AI Surveillance & Multi-Agent Command Center Interface Specification**

* **Document Status**: Verified Against Live System (`http://192.168.1.8:3000/dashboard`)
* **Author**: UX Strategist & Lead Product Designer
* **Target Interface**: Project Drishti Command Center (`frontend/components/Dashboard.jsx`)
* **Date**: August 2026

---

## 1. Design System Tokens & Visual Guidelines

### 1.1 Color Palette & Theme Tokens
* **Background Primaries**: Deep Midnight Slate (`#0B0F17`), Panel Surface (`#111827`), Card Border (`#1F2937`).
* **Accent & Telemetry Colors**:
  * **Brand Primary**: Electric Cyan (`#06B6D4`) — Logo, active sidebar indicators, highlight borders.
  * **Critical / Emergency**: Flame Red (`#EF4444`, Button: `#DC2626`).
  * **Warning / Anomaly**: Amber Gold (`#F59E0B`).
  * **Safe / Operational**: Emerald Green (`#10B981`).
* **Typography**: Primary Sans: `Inter, sans-serif`; Telemetry Counters: `JetBrains Mono, monospace`.

---

## 2. Navigation Architecture & Global Site Map

```mermaid
graph TD
    App["Root Dashboard Shell (Dashboard.jsx)"] --> TopBar["Top Bar (Header Control)"]
    App --> Sidebar["Left Vertical Navigation Bar (4 Tab Icons)"]
    App --> Chat["Floating Gemini AI Assistant (Bottom Right)"]

    Sidebar --> Tab1["Tab 1: Live Command Center (Home)"]
    Sidebar --> Tab2["Tab 2: Spatial Map & Telemetry"]
    Sidebar --> Tab3["Tab 3: Agent Orchestrator Dashboard"]
    Sidebar --> Tab4["Tab 4: System Notifications & Autonomous Actions"]

    Tab1 --> ActiveFeeds["Bottom Feed Switcher Tray (6 Cameras)"]
    Tab1 --> AlertPanel["Right Sidebar: Real-Time Alerts Stack"]
```

---

## 3. Top Header Bar (`TopBar.jsx`) Specification

### 3.1 Visual Components & Layout
* **Left**: Brand Title `DRISHTI` (Cyan text) + Subtitle `Crowd Intelligence System`.
* **Center**: Venue Selector Pill (`📍 Loading Venue... ✏️`).
* **Right Control Cluster**:
  * **Live Stream Status Badge**: `🟢 LIVE` + Running Counter (`00:01:48`).
  * **System Health Indicator**: `((o)) System Online` (Green badge).
  * **Refresh Button**: `🔄` (Re-syncs telemetry state).
  * **Manual Override Button**: Red Pill `🚨 Manual Override` (Triggers manual emergency response protocol).

---

## 4. Screen-by-Screen UI Specifications

---

### Screen 1: Live Command Center (Sidebar Tab 1 — `Home`)

#### 1. Screen Layout & Component Tree
* **Left-Center Area: Spatial Map & Live Feed PIP (`SpatialMap.jsx` + `LiveFeedOverlay.jsx`)**:
  * **3x3 Grid Overlay**: Divided into 9 spatial sectors (`Top Left`, `Top Center`, `Top Right`, `Mid Left`, `Mid Center`, `Mid Right`, `Bottom Left`, `Bottom Center`, `Bottom Right`).
  * **Dynamic Sector Badges**: Sector overlay boxes highlight in amber/cyan when people are detected (e.g. `Mid Center: 4`, `Mid Right: 5`).
  * **Picture-in-Picture (PIP) Live Feed**: Dragged/positioned overlay showing active video stream with YOLOv11 bounding boxes.
  * **Stream Tag Overlay**: `🔴 LIVE: [Camera Name] ([Agent Type]) : Observing Area` (e.g. `VisionAgent: Observing Area`).
* **Right Panel: Real-Time Alerts (`AlertPanel.jsx`)**:
  * **Header**: `Real-Time Alerts` title + `❓ Help` button.
  * **Severity Filter Pills**: `All`, `Critical`, `Warning`.
  * **Scrollable Alert Cards**: Chronological alert cards displaying:
    * Alert Title (e.g., `Anomaly Detected`).
    * Timestamp (e.g., `08:26:18 PM`).
    * Anomaly Code (e.g., `SUDDEN_DISPERSAL`, `SUDDEN_INFLUX`).
    * Severity Badge (`Warning`, `Critical`).
* **Bottom Panel: Active Feeds Selector (`CameraSelector.jsx`)**:
  * **Title**: `((o)) Active Feeds (6)`.
  * **Feed Card Items**: `Main Gate (Webcam)`, `Crowd`, `Crowd2`, `Fire2`, `Medical`.
  * **Card Details**: Thumbnail preview, camera name, assigned handler agent badge (e.g., `VisionAgent`, `CrowdAgent`).

#### 2. Interactive Behaviors & API Actions
| Trigger Component | User Action | Executed Behavior | Backend API |
| :--- | :--- | :--- | :--- |
| `CameraCard` | Click Feed Thumbnail | Highlights card with glowing cyan ring; switches central live video feed. | `POST /switch-source` |
| `FilterPill` | Click `Critical` | Filters alert stack strictly to critical severity events. | Client State |
| `ManualOverrideBtn` | Click `Manual Override` | Opens confirmation modal for emergency dispatch. | `POST /manual-override` |

---

### Screen 2: Spatial Map & Telemetry Dashboard (Sidebar Tab 2)

#### 1. Screen Layout & Component Tree
* **Left Column (Enlarged Spatial Grid Map)**:
  * Full-size 3x3 venue sector map showing sector-by-sector live crowd count badges and heatmaps.
* **Right Column (Live Telemetry Cards Grid)**:
  * **Card 1: Crowd Count**: Total detected individuals (`11 People detected`).
  * **Card 2: Density Level**: Real-time status indicator (`LOW` in emerald green, `MEDIUM` in amber, `HIGH` in flame red).
  * **Card 3: Risk Score**: Numerical threat gauge score (`30.7 / 100`).
  * **Card 4: Fire Status**: Environmental sensor status (`CLEAR` / `FIRE DETECTED`).

#### 2. State Matrix
* **Loading State**: Telemetry cards show pulsing grey value blocks.
* **Active State**: Live metrics update every 1 second based on computer vision frame counts.

---

### Screen 3: Agent Orchestrator Dashboard (Sidebar Tab 3 — `AI Agents`)

#### 1. Screen Layout & Component Tree
* **Header**: `🧠 Agent Orchestrator Dashboard - Autonomous n8n Multi-Agent System Control Panel` + `⚡ 9 Actuators Loaded` badge.
* **3-Column Agent Grid**:
  * **Column 1: EMERGENCY & SAFETY**:
    * `Fire Agent` (`FireAgent`): Handles fire detection, sprinkler activation, fire station contact.
    * `Crowd Agent` (`CrowdAgent`): Manages crowd density, gate control, crowd dispersal.
    * `Evac Agent` (`EvacAgent`): Coordinates evacuation routes, emergency exits, PA announcements.
  * **Column 2: COGNITIVE INTELLIGENCE**:
    * `Anomaly Agent` (`AnomalyAgent`): Investigates unusual crowd behavior, suspicious activity.
    * `Forecast Agent` (`ForecastAgent`): Predicts crowd trends, escalation risk, resource needs.
    * `Medic Agent` (`MedicAgent`): Deploys medical teams for stampede, crush, or health emergencies.
  * **Column 3: TACTICAL OPERATIONS**:
    * `Dispatch Agent` (`DispatchAgent`): Dispatches security personnel, law enforcement escalation.
    * `LLM Agent` (`LLMAgent`): Generates natural language situation reports, executive summaries.
    * `Security Agent` (`SecurityAgent`): Monitors access points, perimeter breaches, physical security.
* **Agent Card Structure**:
  * **Header**: Agent Icon, Name, Class ID, Inference Latency pill (e.g., `1419.5ms`).
  * **Description**: Functional role summary.
  * **Active Task Box**: `🕒 Active: [AI Command Issued...]` (Latest prompt command executed by agent).
  * **Footer Telemetry**: `Invoked: X times` | `Last: HH:MM:SS`.

---

### Screen 4: System Notifications & Autonomous Actions (Sidebar Tab 4 — `Alerts`)

#### 1. Screen Layout & Component Tree
* **Left Column: System Notifications (`NotificationScreen.jsx`)**:
  * **Header**: `🔔 System Notifications - Chronological Event Log`.
  * **Event Cards**: `Anomaly Detected` (Title), Anomaly Type (`SUDDEN_INFLUX`, `SUDDEN_DISPERSAL`), Timestamp, Attributed Agent Pill (`Detected by: AnomalyAgent`).
* **Right Column: Autonomous Actions Log**:
  * **Header**: `⚡ Autonomous Actions - Physical & Network Responses`.
  * **Action Cards**: Action Name (e.g., `Dispatching Security Personnel`), Execution Status Badge (`🟢 Executed`).

---

## 5. Global AI Assistant Chat Widget (`GeminiChat.jsx`)

#### 1. Floating Component Architecture
* **Position**: Fixed floating window in bottom-right corner across all screens.
* **Controls Header**: `✨ AI Assistant` title + `Minimize (-)`, `Expand (↗)`, `Close (✕)`.
* **Chat Thread Container**:
  * User Prompts: Marked with `U` avatar pill.
  * Gemini Responses: Marked with `Gemini LLM Agent:` header and formatted markdown response.
* **Input Bar**: Text box placeholder `Ask a question...` + Send Icon button (`➔`).
* **Error Fallback**: If LLM endpoint encounters an issue, displays exact error trace in red box (e.g. `Query processing failed: 404 Not Found`).

---

## 6. Complete User Action & State Flow Matrix

```mermaid
stateDiagram-v2
    [*] --> Tab1_LiveCommand
    
    state Tab1_LiveCommand {
        [*] --> FeedWebcam
        FeedWebcam --> SwitchFeed: User clicks Crowd feed card
        SwitchFeed --> FeedCrowd: POST /switch-source
    }
    
    state Tab2_Telemetry {
        [*] --> LiveMetrics
    }
    
    state Tab3_Orchestrator {
        [*] --> View9Agents
    }
    
    state Tab4_Notifications {
        [*] --> ViewEventLog
    }

    Tab1_LiveCommand --> Tab2_Telemetry: Click Tab 2 Icon
    Tab1_LiveCommand --> Tab3_Orchestrator: Click Tab 3 Icon
    Tab1_LiveCommand --> Tab4_Notifications: Click Tab 4 Icon
```

---
*End of App Flow & UI/UX Specification Document.*
