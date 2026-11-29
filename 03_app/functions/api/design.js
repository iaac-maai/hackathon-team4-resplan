// POST /api/design with form fields: photo (file), area_m2, bedrooms, balcony, seed
// 1. ask the layout server for 5 options, 2. store one row in D1 (a small thumbnail of the sketch +
// option 1's drawing as JSON), 3. send the options back to the page. No R2 needed.
const WANT_DXF = 1; // 0 = no DXF files (smaller, faster answer)

export async function onRequestPost({ request, env, data }) {
  const form = await request.formData();
  const photo = form.get("photo");
  const area = Number(form.get("area_m2"));
  const bedrooms = parseInt(form.get("bedrooms"), 10);
  const balcony = form.get("balcony") === "1" ? 1 : 0;
  const seed = parseInt(form.get("seed") || "0", 10) || 0;
  const thumb = String(form.get("thumb") || "");           // small JPEG made by the page (data URL)

  if (!photo || typeof photo === "string") return bad("Choose a photo of the outline.");
  if (photo.size > 8 * 1024 * 1024) return bad("Photo too large (max 8 MB).", 413);
  if (!(area >= 25 && area <= 400)) return bad("The area must be between 25 and 400 m².");
  if (!(bedrooms >= 1 && bedrooms <= 5)) return bad("Bedrooms must be between 1 and 5.");

  const bytes = new Uint8Array(await photo.arrayBuffer());

  // 1. Ask the layout server (Render). If it is asleep, it can take about a minute to answer.
  //    preview: 0 -> the page draws the plans itself from the vectors (sharper, and a smaller answer)
  let answer;
  try {
    const res = await fetchWithTimeout(`${env.MODEL_URL}/api/design`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ photo_base64: toBase64(bytes), area_m2: area, bedrooms, balcony, seed,
                             dxf: WANT_DXF, preview: 0 }),
    }, 180000);
    answer = await res.json();
  } catch (err) {
    return Response.json({ ok: false, waking: true,
      error: "The layout model is waking up (the free server sleeps after 15 minutes). Please try again in about a minute.",
      detail: String(err) }, { status: 503 });
  }
  if (answer.busy) return Response.json(answer, { status: 503 }); // many users at once: the page waits and tries again
  if (!answer.ok) return Response.json(answer); // e.g. no closed shape in the photo: nothing to save

  // 2. One row in D1, owned by the logged-in user (id from the session, never from the browser). The "?" placeholders keep user input out of the SQL text
  const id = crypto.randomUUID();
  const best = answer.options[0];
  const bestPlan = { rooms: best.rooms, walls: best.walls, doors: best.doors, windows: best.windows,
                     rails: best.rails, entrance: best.entrance, outline: best.outline };
  const createdAt = new Date().toISOString();
  await env.DB.prepare(
    "INSERT INTO designs (id, created_at, photo_thumb, area_m2, bedrooms, balcony, n_options, best_score, summary, best_plan, user_id) " +
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
  )
    .bind(id, createdAt, thumb.startsWith("data:image/") && thumb.length < 60000 ? thumb : null, area, bedrooms, balcony, answer.options.length,
          best.score ?? null, JSON.stringify(best.summary ?? {}), JSON.stringify(bestPlan), data.user.id)
    .run();

  // 3. Answer the page
  return Response.json({ id, created_at: createdAt, ...answer });
}

function bad(message, status = 400) {
  return Response.json({ ok: false, error: message }, { status });
}

async function fetchWithTimeout(url, options = {}, ms = 60000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function toBase64(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}
