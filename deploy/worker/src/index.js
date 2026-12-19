// Cloudflare Worker reverse proxy for the SP-ABSA Streamlit dashboard.
// Public hostname: https://tabriz-nlp-absa.parsa-karamali1400.workers.dev
// Upstream: Serveo HTTPS tunnel (https://tabriz-nlp-absa.serveousercontent.com,
// reserved subdomain of the user's Serveo account) serving the local Streamlit
// app on port 8501 while the project machine is online.
//
// The Worker:
//   * forwards HTTP requests and WebSocket upgrades (/_stcore/stream) upstream,
//   * presents a non-browser User-Agent upstream so Serveo's free-tier visitor
//     warning interstitial is skipped for visitors (the browser still talks to
//     Cloudflare normally),
//   * rewrites Origin to the upstream origin so Serveo accepts WebSocket
//     upgrades and Streamlit serves the session, and
//   * retries transient upstream failures so the free tunnel is more reliable.

const RETRYABLE = new Set([502, 503, 504]);

async function sleep(ms) {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

export default {
  async fetch(request, env) {
    const incoming = new URL(request.url);
    const upstream = new URL(env.UPSTREAM_URL);

    const target = new URL(request.url);
    target.protocol = upstream.protocol;
    target.hostname = upstream.hostname;
    target.port = upstream.port;

    const headers = new Headers(request.headers);
    headers.set("User-Agent", "SP-ABSA-Cloudflare-Worker/1.0");
    headers.set("Accept", "*/*");
    headers.delete("sec-fetch-mode");
    headers.delete("sec-fetch-dest");
    headers.delete("sec-fetch-site");
    headers.delete("sec-fetch-user");
    headers.delete("sec-fetch-storage-access");
    headers.delete("referer");
    headers.set("X-Forwarded-Host", incoming.host);
    headers.set("X-Forwarded-Proto", "https");
    if (headers.has("origin")) {
      headers.set("Origin", upstream.origin);
    }

    const hasBody = request.method !== "GET" && request.method !== "HEAD";
    const maxAttempts = hasBody ? 1 : 3;

    let lastError = null;
    let lastResponse = null;
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        const proxied = new Request(target.toString(), {
          method: request.method,
          headers,
          body: hasBody ? request.body : undefined,
          redirect: "manual",
        });
        const response = await fetch(proxied);
        // WebSocket upgrades (101) and normal responses are returned as-is unless
        // the tunnel returned a transient gateway error.
        if (!RETRYABLE.has(response.status) || attempt === maxAttempts) {
          return response;
        }
        lastResponse = response;
      } catch (err) {
        lastError = err;
        if (attempt === maxAttempts) break;
      }
      await sleep(400 * attempt);
    }
    if (lastResponse) return lastResponse;
    return new Response(`Upstream tunnel unavailable: ${lastError ? lastError.message : "unknown error"}`, {
      status: 502,
      headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store" },
    });
  },
};
