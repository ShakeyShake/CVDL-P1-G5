// Client for the ScalpCheck inference API. The base URL is set at build time via
// NEXT_PUBLIC_API_URL (the Cloud Run or local address); it defaults to localhost for dev.
export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8080";

// photos: [{ blob, view, rotation }]. Returns the API's result JSON.
export async function predict(photos, target = "80%", { timeoutMs = 30000 } = {}) {
  const form = new FormData();
  for (const p of photos) {
    form.append("images", p.blob, `${p.view.toLowerCase()}.jpg`);
    form.append("views", p.view);
    form.append("rotations", String(p.rotation || 0));
  }
  form.append("target", target);

  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}/predict`, { method: "POST", body: form, signal: ctrl.signal });
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try { detail = (await res.json()).detail || detail; } catch {}
      throw new Error(detail);
    }
    return await res.json();
  } finally {
    clearTimeout(t);
  }
}
