# Chaos Kitchen — Architecture & Frontend Swap Plan

## 1. High-Level Data Flow

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ 1. Offline Training (Python)                                              │
│    backend/training/train.py -> ChaosKitchenEnv + Agents                  │
│    Saves Q-tables & evaluation curves -> backend/artifacts/               │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 2. Inference & Simulation API (FastAPI)                                   │
│    backend/server/main.py loads trained Q-tables from backend/artifacts/  │
│    Exposes REST endpoints mirroring MockEngine (/api/reset, /api/step, …) │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │ HTTP + JSON (CORS enabled)
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 3. Frontend Adapter (TypeScript)                                          │
│    interface/src/engine/apiEngine.ts implements the same interface as     │
│    mockEngine.ts                                                          │
│    interface/src/engine/index.ts selects mockEngine or apiEngine via      │
│    VITE_USE_MOCK                                                          │
│    UI components (TopHud, KitchenCanvas, BrainDrawer, ResultsSheet, …)    │
│    remain visually and structurally untouched.                            │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. API Contract (Derived from `interface/src/mock/mockEngine.ts`)

All schemas are defined in [`backend/server/schemas.py`](../backend/server/schemas.py) and match the TypeScript types in [`interface/src/mock/mockEngine.ts`](../interface/src/mock/mockEngine.ts).

| Mock Engine Method | HTTP Endpoint | Request Body / Query | Response Body |
| --- | --- | --- | --- |
| `health` | `GET /health` | — | `{"status": "ok"}` |
| `reset(nextEpisode?)` | `POST /api/reset` | `{ "nextEpisode": boolean }` | `KitchenState` |
| `step(agent)` | `POST /api/step` | `{ "agent": AgentId }` | `KitchenState` |
| `getState()` | `GET /api/state` | — | `KitchenState` |
| `getQValues(agent)` | `GET /api/q-values?agent=...` | Query `agent: AgentId` | `QValueEntry[]` |
| `getVotes()` | `GET /api/votes` | — | `VotesResponse` |
| `configure(patch)` | `POST /api/configure` | `Settings` (or partial) | `{"status": "ok"}` |
| `setVoteMode(mode)` | `POST /api/vote-mode` | `{ "mode": VoteMode }` | `{"status": "ok"}` |
| `runBatch(n, condition)` | `POST /api/run-batch` | `{ "n": number, "condition": Condition }` | `Result[]` |

### Key JSON Shapes

- **`AgentId`**: `"Q-Learning" | "SARSA" | "Monte Carlo" | "Ensemble"`
- **`Action`**: `"up" | "down" | "left" | "right" | "pick up" | "chop" | "cook" | "plate" | "serve" | "wait"`
- **`Condition`**: `"Normal" | "Rush Hour" | "Low Patience"`
- **`VoteMode`**: `"Majority Voting" | "Q-Value Averaging"`
- **`KitchenState`**:
  ```json
  {
    "chef": { "x": 3, "y": 2, "held": null },
    "steps": 0,
    "reward": 0,
    "served": 0,
    "failed": 0,
    "orders": [
      { "id": 1, "name": "Garden burger", "icon": "🍔", "patience": 140, "maxPatience": 140 }
    ],
    "logs": [
      { "id": 1, "text": "Kitchen ready. A fresh shift begins.", "kind": "info" }
    ],
    "progress": 0,
    "phase": 0,
    "action": "wait",
    "rush": false,
    "burnt": false,
    "complete": false,
    "episode": 1,
    "rewardPulse": 0,
    "cookAge": 0
  }
  ```
- **`QValueEntry[]`** (one entry per action in `ACTIONS`):
  ```json
  [
    { "action": "up", "value": 1.25, "chosen": false },
    { "action": "right", "value": 8.6, "chosen": true }
  ]
  ```
- **`VotesResponse`**:
  ```json
  {
    "votes": [
      { "agent": "Q-Learning", "action": "right" },
      { "agent": "SARSA", "action": "right" },
      { "agent": "Monte Carlo", "action": "wait" }
    ],
    "counts": [
      { "action": "right", "count": 2 },
      { "action": "wait", "count": 1 }
    ],
    "final": "right",
    "tied": false,
    "mode": "Majority Voting"
  }
  ```
- **`Result[]`** (one entry per agent in `AGENTS`):
  ```json
  [
    {
      "agent": "Ensemble",
      "reward": 78,
      "success": 93,
      "steps": 184,
      "satisfaction": 4.6,
      "convergence": 52,
      "curve": [{ "episode": 1, "reward": 12 }, { "episode": 2, "reward": 24 }]
    }
  ]
  ```

---

## 3. Frontend Swap Checklist (When Ready to Connect)

The goal is to keep every visual component in `interface/src/components/kitchen/` untouched.

1. **Create `interface/src/engine/apiEngine.ts`**
   - Implement `createApiEngine(baseUrl = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000")` exposing the same method names as `MockEngine` (`reset`, `step`, `getState`, `getQValues`, `getVotes`, `configure`, `runBatch`, `setVoteMode`).
   - Note on sync vs. async: `mockEngine.ts` methods are synchronous, whereas `fetch()` is asynchronous. Either:
     - Maintain a synchronized client-side cache inside `apiEngine.ts` updated by background/awaited requests, or
     - Update `interface/src/routes/index.tsx` and `interface/src/components/kitchen/BrainDrawer.tsx` to `await` engine calls (while keeping all JSX, styles, and layout identical).
2. **Create `interface/src/engine/index.ts`**
   - Re-export all shared types (`AGENTS`, `ACTIONS`, `DEFAULT_SETTINGS`, `AgentId`, `Action`, `Condition`, `VoteMode`, `Settings`, `Order`, `KitchenState`, `Result`, `MockEngine`) from `@/mock/mockEngine`.
   - Export `createEngine()` which returns `createMockEngine(...)` when `import.meta.env.VITE_USE_MOCK !== "false"`, and `createApiEngine(...)` when `VITE_USE_MOCK === "false"`.
3. **Update `interface/src/routes/index.tsx`**
   - Replace `createMockEngine(...)` instantiation with `createEngine(...)` from `@/engine`.
   - No changes to JSX, CSS classes, or component props.
4. **Leave UI components untouched**
   - `interface/src/components/kitchen/BrainDrawer.tsx`
   - `interface/src/components/kitchen/ControlDock.tsx`
   - `interface/src/components/kitchen/IntroOverlay.tsx`
   - `interface/src/components/kitchen/KitchenCanvas.tsx`
   - `interface/src/components/kitchen/ResultsSheet.tsx`
   - `interface/src/components/kitchen/SettingsDrawer.tsx`
   - `interface/src/components/kitchen/TopHud.tsx`

---

## 4. Running Both Processes Locally

Open two terminals from the repository root:

**Terminal 1 — FastAPI Backend:**
```powershell
.\backend\.venv\Scripts\uvicorn.exe backend.server.main:app --reload --port 8000
```

**Terminal 2 — Frontend Dev Server:**
```powershell
cd interface
npm run dev
```
