# AI Fashion Stylist — Frontend (`frontend-v2`)

Primary web client for **AI Fashion Stylist**, built with React 19, TypeScript, Vite 8, Tailwind CSS v4, React Router v7, and Supabase Auth/PostgreSQL.

## Setup & Commands

```powershell
Copy-Item .env.example .env
npm install

npm run dev      # Start Vite dev server on http://localhost:5173 (proxies /api -> http://127.0.0.1:5000)
npm run build    # Type-check with TypeScript and build production bundle to dist/
npm run lint     # Run Oxlint static checks
npm run preview  # Preview the production bundle locally
```

## Environment Variables (`frontend-v2/.env`)

- `VITE_SUPABASE_URL` — Supabase project URL
- `VITE_SUPABASE_PUBLISHABLE_KEY` — Supabase publishable/anon key
- `VITE_API_URL` — Backend API base path (default `/api` via Vite proxy)
