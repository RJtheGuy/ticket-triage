// Every call to the FastAPI backend lives here (Vite or nginx forward /api to the backend).

async function request(path, options) {
  const res = await fetch(`/api${path}`, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ? String(body.detail) : `Errore ${res.status} da ${path}`);
  }
  return res.json();
}

export const getHealth = () => request("/health");
export const getSamples = () => request("/samples");

export const triage = (text, { withReply, threshold, source }) =>
  request("/triage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, with_reply: withReply, threshold, source }),
  });
