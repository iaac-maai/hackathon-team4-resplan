# 03 · Sketcheat, the app

**Open the app:** https://sketcheat-team4.pages.dev

![Sketcheat: a photographed outline becomes five generated layouts](../01_autoencoder/figures/62_app_end_to_end.png)

## How you get in

Open the link and create an account with your email and a password of at least 8 characters, or log in. Supabase Auth keeps the accounts and the password hashes. Our code never stores a password. A test account for the course is in the hand-in, never in this repository. The [privacy page](https://sketcheat-team4.pages.dev/privacy) is open to everyone.

## What it does

1. **Outline:** take a photo of a flat's outline drawn on paper (or upload one). If no closed shape is found, you tap the corners.
2. **Request:** the area in m², the number of bedrooms (1–5) and balcony yes or no.
3. **Five options:** the layout server draws 30 room maps with our model, cleans them into vector plans, drops the ones that break the rules and sends back the 5 best that differ from each other. You swipe through them: right saves, left skips.
4. **Gallery:** your saved layouts, with their score and room diagram. In edit mode you can stretch a room or swap the uses of two rooms, and you can download each layout as a DXF for CAD.

If the free model server is asleep, the page says so and tries again by itself (about a minute). If many people ask at once, the server answers "busy" and the page waits and tries again.

## Cloudflare and the other services

| Service | What it does for us | Why |
|---|---|---|
| Cloudflare Pages | serves the page (`public/`) | free, fast, deploys from this folder with `wrangler` |
| Pages Functions | the API (`functions/api/*`) and the login check on every request (`functions/_middleware.js`) | the page never talks to the model or the database itself; the user id always comes from the session, never from the browser |
| Cloudflare D1 | two tables: `designs` (every request, with a 200 px thumbnail of the sketch) and `saved_layouts` (the plans you saved, with their DXF) | SQL with `WHERE user_id = ?` on every query, so each user only sees their own designs ([`schema.sql`](schema.sql)) |
| Supabase Auth (outside Cloudflare) | accounts: sign up, log in, refresh, log out | password hashing is too heavy for the free Functions plan (Error 1102); Supabase does it on its own servers |
| Render (outside Cloudflare) | the layout server with our model, [`../02_server/`](../02_server/) | the model and the geometry need Python, NumPy and ONNX Runtime |
| Hugging Face (outside Cloudflare) | the layout model file, [`iaac-maai/hackathon-team4-layout-cvae`](https://huggingface.co/iaac-maai/hackathon-team4-layout-cvae) | models belong on Hugging Face, not in git; the layout server downloads it when it starts |

No R2: the thumbnail and the DXF are small enough to be stored as text in D1.

## Wednesday diagrams against the app we built

Our Wednesday diagrams ([`diagrams/`](diagrams/)) planned a React page, a shared team password, a D1 table `options` and R2 for the photos, PNGs and DXFs. We built a plain HTML page, and individual accounts with Supabase Auth replaced the team password, because each user should only see their own designs. R2 was dropped: the thumbnail and the DXF fit in D1, which has two tables, `designs` and `saved_layouts`. Story 2 ("compare later") became the gallery of saved layouts, which works while the model sleeps, as planned. The wake-up step (`/health`, then a calm message and another try) is built as drawn, and a "busy" answer was added for many users at once.

## Run it on your laptop

```bash
cd 03_app
npm install
npm run db:local                        # makes the two tables in a local D1
echo "SUPABASE_KEY=..." > .dev.vars     # the Supabase anon key (never commit .dev.vars)
npx wrangler pages dev public           # http://localhost:8788
```

Deploy: `npx wrangler pages deploy public`. The first time online: `npm run db:remote` and `npx wrangler pages secret put SUPABASE_KEY`.

## Diagrams

- Wednesday, before building: [`diagrams/`](diagrams/)
- The final app: [system](../04_final/diagrams/1_system.md) · [user flow](../04_final/diagrams/2_user_flow.md) · [sequences](../04_final/diagrams/3_sequence.md) · [proofs](../04_final/PROOFS.md)
