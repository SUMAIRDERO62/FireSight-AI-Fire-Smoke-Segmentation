# FireSight AI frontend

The frontend is a React, TypeScript, and Vite application. Its development
server proxies `/api` requests to the local FastAPI backend at
`http://127.0.0.1:8000`; see [`vite.config.ts`](./vite.config.ts).

## Prerequisites

- Node.js compatible with the versions in `package-lock.json`.
- The FireSight AI backend running locally on `127.0.0.1:8000`.
- Both configured model checkpoints available to the backend for inference.

## Install and run

From this directory, install the locked dependencies and start Vite:

```powershell
npm ci
npm run dev -- --host 127.0.0.1
```

Open the URL printed by Vite (normally `http://127.0.0.1:5173/`). Start the
backend separately from the repository root:

```powershell
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

The frontend reports API availability using `GET /api/v1/health`. A healthy
API does not mean model weights have already been loaded; the health response
also reports checkpoint availability and loaded state.

## Quality checks

```powershell
npm run lint
npm run build
```

`npm run build` runs the TypeScript project build before Vite generates
`dist/`. The build output is ignored by Git.

## API configuration

The development proxy target is currently fixed in `vite.config.ts`. For local
development, keep the backend on port 8000. A separate production reverse
proxy or same-origin API host is required for deployed builds; production
deployment is not configured by this repository.

## Troubleshooting

- **API disconnected:** confirm the backend is listening on port 8000 and
  request `http://127.0.0.1:8000/api/v1/health`.
- **Model unavailable:** check the checkpoint paths in the backend
  configuration. Model weights are local ignored artifacts and are not
  included in a fresh clone.
- **Port already in use:** inspect the existing listener before starting
  another development server; do not launch duplicate services.
