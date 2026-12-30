# UI/UX Design Brief: Project Drishti 👁️
**Real-Time AI Surveillance & Multi-Agent Command Center Design Specification**

* **Document Status**: Complete UI/UX Specification
* **Author**: Senior UI/UX Designer
* **Target Application**: Project Drishti (`frontend/`)
* **Date**: August 2026

---

## 1. Executive Summary & Design Vision

**Project Drishti** is an enterprise surveillance and crowd safety command center. The visual interface is engineered to evoke a state-of-the-art, high-tech tactical operations dashboard—combining dark glassmorphism, crisp data typography, real-time spatial overlays, and dynamic glow indicators. 

### Key Visual Goals:
* **Instant Situational Awareness**: Enable operators to assess crowd risk, density levels, and fire hazards within $\le 2\text{ seconds}$ of looking at the screen.
* **Low Cognitive Strain**: Dark mode palette optimized for multi-monitor command center environments with minimal eye fatigue.
* **High Contrast Hazard Alerting**: Immediate visual distinction between safe operational states (Emerald), warning anomalies (Amber), and critical hazards (Flame Red).

---

## 2. Design Style & Aesthetic Principles

### 2.1 Aesthetic Theme: Tactical Dark Glassmorphism
* **Backdrops**: Deep Midnight Blue/Black background (`#0B0F17`) with subtle radial ambient glow effects.
* **Surface Containers**: Dark translucent glass panels (`rgba(17, 24, 39, 0.7)`) with soft `1px` borders (`rgba(255, 255, 255, 0.08)`) and `12px` backdrop blur (`backdrop-filter: blur(12px)`).
* **Corner Radius**: Standardized `12px` (`rounded-xl`) for cards and containers; `8px` (`rounded-lg`) for buttons; `9999px` (`rounded-full`) for status pills.
* **Shadows & Glows**: Ambient colored drop-shadows on active states (`box-shadow: 0 0 20px rgba(6, 182, 212, 0.25)`).

---

## 3. Curated Color Palette & Tokens

| Token Name | HEX Code | HSL Value | Application / Usage |
| :--- | :--- | :--- | :--- |
| **`bg-canvas`** | `#0B0F17` | `hsl(220, 35%, 7%)` | App global background |
| **`bg-surface`** | `#111827` | `hsl(220, 39%, 11%)` | Panel, card, and sidebar background |
| **`border-subtle`** | `#1F2937` | `hsl(215, 28%, 17%)` | Card borders and grid line dividers |
| **`brand-cyan`** | `#06B6D4` | `hsl(189, 94%, 43%)` | Primary brand accent, active tabs, AI chat header |
| **`brand-violet`** | `#8B5CF6` | `hsl(258, 90%, 66%)` | Generative AI highlights and agent badges |
| **`status-critical`** | `#EF4444` | `hsl(0, 84%, 60%)` | Fire/smoke alert, manual override button, critical badges |
| **`status-warning`** | `#F59E0B` | `hsl(38, 92%, 50%)` | Sudden crowd influx/dispersal, medium density |
| **`status-safe`** | `#10B981` | `hsl(160, 84%, 39%)` | System online badge, low density level |

---

## 4. Typography & Font System

### 4.1 Font Families
* **Interface Text (Sans-Serif)**: `Inter`, system-ui, `-apple-system`, `BlinkMacSystemFont`.
* **Telemetry Data & Counters (Monospace)**: `JetBrains Mono`, `Fira Code`, `Courier New`.

### 4.2 Type Scale

| Element Role | Font Size | Weight | Line Height | Tracking | Font Family |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Display Header (Logo)** | `24px` (`1.5rem`) | Bold (`700`) | `1.2` | `+0.05em` | `Inter` |
| **Section Title (H1)** | `20px` (`1.25rem`) | SemiBold (`600`) | `1.3` | Normal | `Inter` |
| **Card Header (H2)** | `16px` (`1.0rem`) | Medium (`500`) | `1.4` | Normal | `Inter` |
| **Body Text** | `14px` (`0.875rem`) | Regular (`400`) | `1.5` | Normal | `Inter` |
| **Caption / Badge** | `12px` (`0.75rem`) | Medium (`500`) | `1.4` | `+0.02em` | `Inter` |
| **Telemetry Numbers** | `28px` (`1.75rem`) | Bold (`700`) | `1.1` | `-0.02em` | `JetBrains Mono` |

---

## 5. Layout Architecture & Spatial Direction

```mermaid
graph TD
    subgraph DesktopLayout["Desktop Viewport (1536px x 730px)"]
        direction TB
        TopBar["Top Header Bar (Height: 64px, Fixed Top)"]
        subgraph MiddleArea["Main Workspace (Flex: 1, Overflow: Hidden)"]
            Sidebar["Left Navigation Bar (Width: 64px, Vertical Icons)"]
            ViewportArea["Dynamic Route Viewport (Flex: 1)"]
        end
        ChatWidget["Floating Gemini Chat Widget (Width: 380px, Bottom-Right)"]
    end
```

### 5.1 Spatial Rules & Grid
* **Header Height**: Fixed `64px` (`h-16`).
* **Sidebar Width**: Collapsed vertical icons fixed `64px` (`w-16`).
* **Content Padding**: Uniform `20px` (`p-5`) spacing between panel cards.
* **Gap Spacing**: `20px` (`gap-5`) for grid and flex layouts.

---

## 6. Component Style Guide & Micro-Interactions

### 6.1 Buttons & Controls
* **Primary Brand Button (`Cyan`)**:
  * Style: `bg-cyan-600 hover:bg-cyan-500 text-white font-medium px-4 py-2 rounded-lg transition-all duration-200 shadow-lg shadow-cyan-950/50`.
* **Emergency Action Button (`Red Pill`)**:
  * Style: `bg-red-600 hover:bg-red-500 text-white font-semibold px-4 py-2 rounded-full flex items-center gap-2 animate-pulse`.
* **Sidebar Navigation Icons**:
  * Inactive State: `text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 p-3 rounded-xl`.
  * Active State: `bg-cyan-500/10 text-cyan-400 border-l-2 border-cyan-400 p-3 rounded-xl shadow-md shadow-cyan-950/30`.

### 6.2 Status Badges & Pills
* **Live Stream Pill**: Dark pill container (`bg-slate-900/90 border border-slate-800 px-3 py-1 rounded-full text-xs font-mono text-emerald-400 flex items-center gap-2`). Includes a pulsing green dot (`span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping"`).

### 6.3 3x3 Spatial Grid Overlay Component
* **Layout**: 3 columns $\times$ 3 rows grid overlaid directly on the video canvas.
* **Sector Labels**: Small translucent pill at top-center of each sector (`Top Left`, `Top Center`, `Top Right`, `Mid Left`, `Mid Center`, `Mid Right`, `Bottom Left`, `Bottom Center`, `Bottom Right`).
* **Detection Highlight**: When crowd individuals are present in a sector, the sector border lights up in cyan or amber with an inline count badge (`👥 4`).

---

## 7. Dashboard Layout Structure

The application features 4 core views managed via the Left Sidebar:

### View 1: Live Command Center (`Home Tab`)
* **3x3 Venue Spatial Map** with dynamic zone detection overlay.
* **Picture-in-Picture (PIP) Video Feed Overlay** displaying live YOLOv11 bounding boxes.
* **Real-Time Alerts Panel** on the right with severity tabs (`All`, `Critical`, `Warning`).
* **Active Feeds Switcher** at the bottom with 6 interactive video cards (`Main Gate`, `Crowd`, `Crowd2`, `Fire2`, `Medical`).

### View 2: Spatial Telemetry & Metrics (`Analytics Tab`)
* **Large Spatial Heatmap Grid**.
* **4 Metric Telemetry Cards**: Total Crowd Count, Density Level (`LOW`/`MEDIUM`/`HIGH`), Composite Risk Score (`/100`), and Fire Sensor Status (`CLEAR`/`FIRE DETECTED`).

### View 3: Agent Orchestrator Dashboard (`AI Agents Tab`)
* **9 Autonomous Agent Cards** categorized into 3 tactical columns:
  1. *Emergency & Safety*: Fire Agent, Crowd Agent, Evac Agent.
  2. *Cognitive Intelligence*: Anomaly Agent, Forecast Agent, Medic Agent.
  3. *Tactical Operations*: Dispatch Agent, LLM Agent, Security Agent.
* Each card shows inference latency in ms (e.g. `1419.5ms`), execution status, invocation counter, and last active timestamp.

### View 4: System Notifications & Autonomous Actions (`Alerts Tab`)
* **Chronological Event Log** detailing detected anomalies and attributed AI agents.
* **Autonomous Actions Log** tracking physical and network responses (e.g., security personnel dispatch).

---

## 8. Mobile & Tablet Responsiveness Strategy

```mermaid
graph TD
    ScreenSize{"Viewport Width?"}
    ScreenSize -->|">= 1280px (Desktop)"| LayoutDesktop["Full 3-Column Layout + Persistent Chat Widget"]
    ScreenSize -->|"768px - 1279px (Tablet)"| LayoutTablet["2-Column Layout + Collapsible Alert Panel"]
    ScreenSize -->|"< 768px (Mobile)"| LayoutMobile["1-Column Stacked Layout + Bottom Drawer Chat"]
```

### 8.1 Breakpoint Rules
* **Desktop ($\ge 1280\text{px}$)**: Full multi-column view with active feeds tray and floating bottom-right chat widget (`380px`).
* **Tablet ($768\text{px} - 1279\text{px}$)**: 2-column view. Alerts sidebar collapsible via sliding drawer.
* **Mobile ($< 768\text{px}$)**:
  * Top bar condenses into brand icon + hamburger menu.
  * Sidebar transitions to bottom fixed bottom navigation bar.
  * Spatial map and PIP video stack vertically.
  * Gemini AI Chat transforms into a full-screen triggerable modal drawer.

---

## 9. UX Principles & Ergonomic Guidelines

1. **Sub-Second Visual Feedback**: Every interactive button (feed switcher, severity tabs, manual override) responds in $< 100\text{ ms}$ with active state highlighting.
2. **Zero Alarm Swallowing**: Critical alerts remain pinned at the top of the alert stack until explicitly acknowledged by the command operator.
3. **Contextual AI Assistance**: The Gemini chat widget preserves current spatial context (active camera ID, current density score, active anomalies) so users can ask natural questions without typing context.
4. **Dark Mode Priority**: Zero pure white backgrounds (`#FFFFFF`). All light text uses off-white (`#F3F4F6` or `#E5E7EB`) to prevent eye glare in low-light command centers.

---

## 10. Visual Reference Screenshots

Below are screenshots captured directly from the live application for implementation guidance:

### Reference 1: Main Command Center Dashboard (Home View)
![Drishti Dashboard Home](file:///C:/Users/Rushang/.gemini/antigravity-ide/brain/7b649557-d2a0-4587-a2e8-654982d90951/drishti_dashboard_home_1786200983894.png)

### Reference 2: Spatial Telemetry & Metrics Dashboard
![Drishti Spatial Telemetry](file:///C:/Users/Rushang/.gemini/antigravity-ide/brain/7b649557-d2a0-4587-a2e8-654982d90951/drishti_dashboard_tab2_1786201010777.png)

### Reference 3: Agent Orchestrator Control Panel (9-Agent Grid)
![Drishti Agent Orchestrator](file:///C:/Users/Rushang/.gemini/antigravity-ide/brain/7b649557-d2a0-4587-a2e8-654982d90951/drishti_agents_dashboard_1786201024692.png)

### Reference 4: System Notifications & Autonomous Actions View
![Drishti System Notifications](file:///C:/Users/Rushang/.gemini/antigravity-ide/brain/7b649557-d2a0-4587-a2e8-654982d90951/drishti_notifications_tab_1786201035505.png)

---
*End of UI/UX Design Brief.*
