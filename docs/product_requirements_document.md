# Product Requirements Document (PRD): Project Drishti 👁️
**Real-Time Intelligent Surveillance & Crowd Safety System**

* **Document Status**: Draft / Ready for Engineering Review
* **Author**: Senior Product Manager
* **Target Release**: Version 1.0 (MVP)
* **Date**: August 2026

---

## 1. App Overview & Product Vision

### 1.1 Overview
**Project Drishti** (*Sanskrit for "Vision"*) is an enterprise-grade, real-time AI-powered video surveillance and crowd safety monitoring platform. By combining computer vision (YOLOv11 object/fire detection) with multimodal Large Language Models (Google Gemini), Drishti transforms passive CCTV camera feeds into an automated, proactive security intelligence hub.

### 1.2 Product Vision
To redefine public and commercial space safety by converting raw video feeds into actionable, automated security responses—detecting hazards before escalation and reducing incident response times from minutes to seconds.

---

## 2. Problem Statement & Market Context

### 2.1 The Problem
1. **Human Operator Fatigue**: Traditional CCTV command centers rely on human operators watching dozens of screens simultaneously. Research indicates operator attention drops by over 90% after 20 minutes of continuous monitoring.
2. **Reactive Security**: Conventional systems only serve as passive recording tools for post-incident investigation rather than real-time prevention.
3. **High Latency in Emergency Response**: Delay in recognizing fire outbreaks, crowd stampede conditions, or suspicious abandoned items leads to severe casualties and property loss.
4. **Context-Blind Motion Detection**: Legacy video analytics trigger frequent false alarms due to simple motion (e.g., shadows, moving trees), eroding operator trust.

### 2.2 The Drishti Solution
Drishti introduces multi-layered intelligence:
* **Edge/Computer Vision Layer (YOLOv11)**: Detects objects, people, density, fire, and smoke with high frame rates.
* **GenAI Strategic Reasoning (Google Gemini)**: Evaluates complex scenes, understands spatial context, assesses risk levels, and provides operational recommendations.
* **Automated Dispatch & Alerts**: Instant cross-platform notifications via Twilio (WhatsApp/SMS) and workflow automations (n8n).

---

## 3. Target User Personas

| Persona | Role | Key Motivations | Main Pain Points |
| :--- | :--- | :--- | :--- |
| **Command Center Operator (P1)** | Frontline Monitoring | Quick hazard detection, zero false alarm fatigue, simple dashboard UI. | Overwhelmed by multi-screen feeds; missed critical events. |
| **Event Safety Lead / Director (P2)** | Operations & Strategy | Crowd density management, audit trails, instant crisis escalation. | Lack of real-time situational awareness during large events. |
| **First Responder / Guard (P3)** | On-ground Field Ops | Actionable, precise mobile notifications with direct spatial context. | Vague radio calls; delayed alerts on critical threats like fire/stampedes. |

---

## 4. Core Features & System Capabilities

### Feature 1: Multi-Layer Computer Vision Engine
* **Real-time Object Detection**: Classify and track humans, bags, equipment, and vehicles.
* **Fire & Smoke Hazard Detection**: Specialized hybrid vision models capable of detecting flame signatures and smoke plumes in diverse lighting.
* **Crowd Density Estimation**: Calculate dynamic crowd concentration ($m^2$ metric) and identify overcrowding hotspots.

### Feature 2: Gemini-Powered Decision Engine & Natural Language Query
* **Contextual Risk Scoring**: Multi-factor risk engine generating composite threat scores (0–100%).
* **Generative Situation Briefs**: Synthesize multi-stream telemetry into plain-English emergency assessments.
* **Interactive Command Query**: Natural language interface allowing operators to ask: *"What is the current risk level at Sector 4?"* or *"Where is the crowd density highest?"*

### Feature 3: Autonomous Incident Response & Escalation
* **Instant Mobile Alerts**: Automated WhatsApp/SMS alerts via Twilio containing location details, threat classification, and snapshot thumbnails.
* **n8n Webhook Integration**: Trigger third-party external workflows (e.g., siren activation, access control lockdown, dispatch ticket creation).

### Feature 4: Command Center Dashboard
* **Ultra-Low Latency Video Player**: Live video feed streaming with overlay bounding boxes, heatmaps, and density metrics.
* **Live Incident Feed & Timeline**: Real-time event log with filtering by severity level (Info, Warning, Critical).

---

## 5. Detailed User Stories & Acceptance Criteria

### User Story 1: Real-Time Hazard Alerting
> **As a** Command Center Operator  
> **I want** the system to automatically highlight fire or smoke hazards on live video feeds  
> **So that** I can dispatch emergency services before a fire spreads.

* **Acceptance Criteria**:
  * [ ] Detection latency $\le 500\text{ ms}$ from video frame ingest to visual alert on UI.
  * [ ] High-priority bounding boxes (red glow) drawn around detected flame/smoke.
  * [ ] Auditory chime plays for critical events.
  * [ ] Incident recorded in timeline with exact timestamp and camera ID.

### User Story 2: Stampede & Density Risk Prevention
> **As an** Event Safety Director  
> **I want** to receive an urgent notification when crowd density exceeds 4 persons/$m^2$  
> **So that** security teams can redirect foot traffic before a stampede occurs.

* **Acceptance Criteria**:
  * [ ] Continuous density calculation per camera zone.
  * [ ] Trigger warning status at 3 persons/$m^2$ and critical status at $\ge 4\text{ persons}/m^2$.
  * [ ] Automated Twilio WhatsApp alert sent to registered safety leads within 3 seconds of threshold breach.

### User Story 3: Strategic Generative AI Assessment
> **As a** Command Center Operator  
> **I want** to ask Gemini plain-text questions about current site security status  
> **So that** I get an executive summary without reading raw log data.

* **Acceptance Criteria**:
  * [ ] Prompt input box available on dashboard UI.
  * [ ] System passes recent detection telemetry + latest frame context to Gemini 2.5 Flash API.
  * [ ] Answer generated in under 2 seconds with actionable advice.

---

## 6. MVP Scope vs. Non-MVP Scope

```mermaid
graph TD
    subgraph MVP["MVP Scope (Version 1.0)"]
        A["Single & Multi-Stream Video Ingestion"]
        B["YOLOv11 Object & Density Detection"]
        C["Rule-based Fire & Smoke Alarm"]
        D["Gemini Strategic Assessment Engine"]
        E["Twilio WhatsApp Alerts & n8n Integration"]
        F["Next.js Command Center UI"]
    end

    subgraph OOS["Out of Scope (Version 1.0)"]
        G["Facial Recognition / PII Tracking"]
        H["Multi-Tenant Role-Based Access Control"]
        I["Edge Hardware Appliance Native Firmware"]
        J["Pan-Tilt-Zoom CCTV PTZ Motor Control"]
        K["3D Spatial Digital Twin Integration"]
    end
```

---

## 7. Features to Avoid in Version 1.0 (Strict Out-of-Scope)

To ensure rapid execution, zero legal friction, and high reliability, the following features are **explicitly excluded** from V1:

1. **Facial Recognition & Biometric Identification**: Excluded due to heavy privacy regulatory requirements (GDPR, CCPA), legal liabilities, and computational overhead. Drishti focuses strictly on crowd behavior, hazard detection, and non-biometric tracking.
2. **Pan-Tilt-Zoom (PTZ) Camera Motor Control**: Hardware-level camera control introduces proprietary protocol complexities (ONVIF PTZ extensions) and latency friction.
3. **Full Enterprise RBAC & Single Sign-On (SSO)**: Complex identity provider integrations (Okta, SAML) add friction to early deployment and proof-of-concept testing.
4. **Historical Video Archival Analytics (Years of Storage)**: Cloud storage costs for raw 4K footage over multi-month retention will bloat infrastructure spend during MVP testing.

---

## 8. Success Metrics & Key Performance Indicators (KPIs)

| Metric Category | KPI Target | Measurement Method |
| :--- | :--- | :--- |
| **Detection Performance** | Precision $\ge 92\%$, Recall $\ge 88\%$ for fire/density | Benchmarked against annotated test dataset. |
| **Latency** | End-to-End Alerting Latency $< 3\text{ seconds}$ | Time from frame capture to WhatsApp dispatch. |
| **System Reliability** | $99.5\%$ Uptime for core API services | System monitoring logs. |
| **User Efficiency** | $75\%$ reduction in Mean Time to Detect (MTTD) | Time taken by operator to acknowledge hazard vs manual monitoring. |
| **False Alarm Rate** | $< 5\%$ false positive rate on automated alerts | Operator feedback audit log. |

---

## 9. Technical Architecture Overview

```mermaid
graph TD
    V["Video Feed / Camera"] --> D["Detection Layer: YOLOv11 / Fire"]
    D --> A["Analysis Layer: Density / Anomaly"]
    A --> S["State Manager"]
    S --> G["Intelligence Layer: Gemini AI"]
    S --> F["FastAPI Backend"]
    F --> W["n8n / Twilio Webhooks"]
    F --> UI["Next.js Dashboard"]
    UI --> Q["User Query"]
    Q --> G
```

### Stack Components:
* **Backend**: FastAPI (Python 3.10+), OpenCV, Ultralytics YOLOv11.
* **Frontend**: Next.js 15, Framer Motion, Tailwind CSS, Lucide Icons.
* **Generative Intelligence**: Google Gemini 2.5 Flash API.
* **Automation**: n8n Webhook integration, Twilio API for WhatsApp / SMS.

---

## 10. Risk Management & Compliance Guidelines

1. **Privacy by Design**: All telemetry data should process bounding boxes and spatial vectors. No biometric PII (Personally Identifiable Information) is stored or indexed.
2. **AI Hallucination Safeguards**: Gemini outputs are restricted to strategic analysis; hard safety alerts (fire/density breaches) rely on deterministic computer vision thresholds.
3. **Fail-Safe Alerting**: If cloud LLM connection experiences latency or outage, core computer vision alerts (YOLOv11 + Twilio) execute independently without blocking.

---
*End of Product Requirements Document.*
