# 1 · System diagram: Sketcheat (Team 4)

Every box and arrow below exists in our code (`03_app/` and the Render server `02_server/`).

```mermaid
flowchart LR
  subgraph FE["Frontend · in the browser"]
    U["User<br/>browser · phone"]
    P["Page<br/>Cloudflare Pages<br/>public/index.html · login.html"]
    U -->|"HTTPS"| P
  end
  subgraph BE["Backend · on servers: Cloudflare, Supabase, Render"]
    W["Worker<br/>Pages Functions<br/>functions/_middleware.js + api/*"]
    S["Supabase Auth<br/>accounts (email + password hash)"]
    R["AI model<br/>Render · team4-layout-server<br/>LayoutCVAE v2 (ONNX)"]
    D[("D1 · Cloudflare<br/>hackathon-example-db<br/>designs · saved_layouts")]
    H["Hugging Face<br/>iaac-maai/hackathon-team4-layout-cvae<br/>layout_decoder.onnx"]
  end
  P -->|"login cookie<br/>/api/*"| W
  W -->|"who is this?"| S
  W -->|"/health · /api/design"| R
  W -->|"SQL · WHERE user_id = ?"| D
  R -->|"downloads the model<br/>when it starts"| H
```

| Arrow | Code |
|---|---|
| User → Page | `https://sketcheat-team4.pages.dev`, static files in `03_app/public/` |
| Page → Worker | `fetch("/api/wake")`, `/api/me`, `/api/design`, `/api/save`, `/api/saved` (GET and DELETE) in `public/index.html`; the form `POST /api/login` in `public/login.html`; links `/api/dxf/<id>` and `/api/logout` |
| Worker → Supabase: who is this? | `functions/_middleware.js` → `GET /auth/v1/user` on every request (refresh with `/auth/v1/token?grant_type=refresh_token`), puts the user id in `data.user`. Login: `functions/api/login.js` → `/auth/v1/signup` or `/auth/v1/token?grant_type=password`, sets the HttpOnly cookies `sb_access` + `sb_refresh`. Logout: `functions/api/logout.js` → `/auth/v1/logout` |
| Worker → AI model | `fetch(env.MODEL_URL + "/api/design")` in `functions/api/design.js` (timeout 180 s; no answer → `503 {waking: true}`), `GET /health` in `functions/api/wake.js`. `MODEL_URL` is set in `wrangler.toml` |
| AI model → Hugging Face | `hf_hub_download("iaac-maai/hackathon-team4-layout-cvae", "layout_decoder.onnx")` in `02_server/service.py` (class `Designer`), once when the server starts. The ONNX file is not in git |
| Worker → D1 | `env.DB.prepare(...)`: `design.js` (INSERT INTO `designs`), `save.js` (INSERT INTO `saved_layouts`), `saved.js` (SELECT / DELETE), `dxf/[id].js` (SELECT `dxf_base64`). Every query has `WHERE user_id = ?` (or writes `user_id`) with the id from the session, never one from the browser |

No R2: the sketch thumbnail (200 px JPEG) and the DXF file are stored as text in D1. The model server keeps nothing: it only downloads the model file from Hugging Face when it starts.
