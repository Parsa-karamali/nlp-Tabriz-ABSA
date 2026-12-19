# SP-ABSA public deployment

> **Legacy setup — not the primary public URL anymore.** The primary deployment is the always-on, free **Streamlit Community Cloud** app at <https://nlp-tabriz-absa.streamlit.app> (GitHub repo `Parsa-karamali/nlp-Tabriz-ABSA`, see the main `README.md` §7). Everything below describes the earlier Cloudflare Worker + Serveo tunnel on this laptop, which only stays online while the laptop, Streamlit process and tunnel keep running.

## Legacy Cloudflare Worker + Serveo SSH tunnel

**Legacy URL:** <https://tabriz-nlp-absa.parsa-karamali1400.workers.dev>

The URL is a free Cloudflare Workers subdomain containing the requested tokens **Tabriz**, **NLP** and **ABSA**. The Cloudflare account has no registered zone/domain, so no custom apex or `.com` hostname exists; adding one would require owning a domain (purchase/billing/account action).

## Topology

```
browser ── HTTPS/WSS ──▶ Cloudflare Worker (tabriz-nlp-absa)
                              │  reverse proxy + Origin/header rewriting + retries
                              ▼
                    Serveo reserved hostname
                 tabriz-nlp-absa.serveousercontent.com
                              │  SSH reverse forward (ssh.exe)
                              ▼
                    http://localhost:8501  (Streamlit: streamlit run app/app.py)
```

- `worker/src/index.js` — Worker fetch handler. Rewrites `User-Agent` to `SP-ABSA-Cloudflare-Worker/1.0` so Serveo's free-tier browser interstitial is skipped, rewrites `Origin` to the upstream origin so the Streamlit WebSocket upgrade (`/_stcore/stream`) is accepted, strips fetch metadata/referer, forwards body/method, and retries GET/HEAD requests on 502/503/504.
- `worker/wrangler.jsonc` — Worker name `tabriz-nlp-absa` and `UPSTREAM_URL=https://tabriz-nlp-absa.serveousercontent.com`.
- `worker/node_modules/` — local Wrangler CLI installation (not required at runtime on this laptop; Cloudflare hosts the Worker).

## Why not Cloudflare Tunnel / custom domain?

- `cloudflared` (quick and named tunnels) failed on this network: preflight checks could not reach `region*.v2.argotunnel.com:7844` (QUIC and TCP blocked). The binary and stale logs were removed.
- The Cloudflare account has no zones, and no domain was purchased. The Worker hostname is the free Cloudflare-hosted solution.

## Current local processes and files

| Item | Location / command |
|---|---|
| Streamlit server | `streamlit run app/app.py` on port 8501; local health `http://localhost:8501/_stcore/health` |
| Streamlit PID file | `%TEMP%\spabsa_streamlit.pid` (script-managed; not in repo) |
| Streamlit logs | `%TEMP%\spabsa_streamlit.out`, `%TEMP%\spabsa_streamlit.err` |
| Serveo tunnel PID | `deploy/serveo.pid` |
| Serveo logs | `deploy/serveo.out.log` (contains “Forwarding HTTP traffic from …”), `deploy/serveo.err.log` |
| Serveo SSH key | `deploy/serveo_key` (private, local credential — never publish) and `deploy/serveo_key.pub` (`ssh-ed25519 … sp-absa-tabriz`) |
| SSH known hosts | `deploy/known_hosts` |
| Worker deployment log | `deploy/wrangler_deploy.log` |

`deploy/serveo_key` is registered with the Serveo account for the reserved subdomain `tabriz-nlp-absa.serveousercontent.com` (the free Serveo tier has session/time limits; the key was advertised to extend a trial from 10 to 30 minutes). Do not commit or share `serveo_key`; rotate it in the Serveo console if it is ever exposed.

## Restart the public URL

Run from the project root in PowerShell. The URL works only while **this laptop is on and connected**, Streamlit is serving port 8501, and the SSH tunnel process is running (Cloudflare continues serving the Worker regardless, returning 502 if the tunnel is down).

```powershell
# Stop stale local processes if needed
if (Test-Path "$env:TEMP\spabsa_streamlit.pid") {
  Stop-Process -Id (Get-Content "$env:TEMP\spabsa_streamlit.pid") -Force -ErrorAction SilentlyContinue
}
if (Test-Path "deploy\serveo.pid") {
  Stop-Process -Id (Get-Content "deploy\serveo.pid") -Force -ErrorAction SilentlyContinue
}
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'streamlit' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

# 1) Streamlit on :8501
$st = Start-Process ".\.venv\Scripts\python.exe" `
  -ArgumentList '-X','utf8','-m','streamlit','run','app\app.py','--server.port','8501','--server.headless','true' `
  -WorkingDirectory (Get-Location) `
  -RedirectStandardOutput "$env:TEMP\spabsa_streamlit.out" `
  -RedirectStandardError "$env:TEMP\spabsa_streamlit.err" `
  -PassThru -WindowStyle Hidden
$st.Id | Set-Content "$env:TEMP\spabsa_streamlit.pid"
Start-Sleep -Seconds 7
(Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health -TimeoutSec 10).Content   # ok

# 2) Serveo tunnel for the reserved subdomain -> localhost:8501
$ssh = Start-Process "ssh.exe" `
  -ArgumentList '-i deploy/serveo_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=deploy/known_hosts -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -R tabriz-nlp-absa.serveousercontent.com:80:localhost:8501 serveo.net' `
  -WorkingDirectory (Get-Location) `
  -RedirectStandardOutput "deploy\serveo.out.log" `
  -RedirectStandardError "deploy\serveo.err.log" `
  -PassThru -WindowStyle Hidden
$ssh.Id | Set-Content "deploy\serveo.pid"
Start-Sleep -Seconds 8
Get-Content deploy\serveo.out.log -Tail 3
(Invoke-WebRequest -UseBasicParsing https://tabriz-nlp-absa.parsa-karamali1400.workers.dev/_stcore/health -TimeoutSec 25).Content   # ok
```

If SSH reports the host key as unknown, delete `deploy/known_hosts` and retry (the strict-hosting flag in this local command accepts the Serveo host key automatically). If the Serveo process exits, inspect `deploy/serveo.err.log`; the reserved subdomain still resolves to whatever tunnel is currently connected.

## Redeploy the Worker (only if Worker code or upstream changes)

Wrangler 4.176.0 is installed in `deploy/worker/node_modules`. Login uses OAuth and persisted locally; in a fresh environment run Wrangler login first.

```powershell
$env:WRANGLER_HIDE_BANNER = 'true'
$env:WRANGLER_SEND_METRICS = 'false'
Push-Location deploy\worker
.\node_modules\.bin\wrangler.cmd deploy 2>&1 | Tee-Object -FilePath ..\wrangler_deploy.log | Select-Object -Last 8
Pop-Location
```

If Serveo gives a new reserved hostname, update `UPSTREAM_URL` in `deploy/worker/wrangler.jsonc` before redeploying.

## Verification

```powershell
# HTTP and WebSocket smoke from the public hostname
curl.exe -s https://tabriz-nlp-absa.parsa-karamali1400.workers.dev/_stcore/health
# -> ok

# Full browser E2E (43 checks) against the public URL
.\.venv\Scripts\python.exe -X utf8 scripts\ui_smoke_test.py `
  --url https://tabriz-nlp-absa.parsa-karamali1400.workers.dev `
  --report outputs\ui_smoke_report_public.json
```

Last verified public run: **43/43 checks passed, 0 console errors** (`outputs/ui_smoke_report_public.json`). The smoke test launches Chrome with `--disable-quic` because this network sometimes reset HTTP/3/HTTP2 asset downloads; a normal browser may occasionally need a refresh if the free tunnel drops an asset request.

## Operational caveats

- The public site is **not** a permanent managed deployment: it is tethered to this laptop, the local Streamlit process and the free Serveo tunnel. Do not shut down/close the laptop or kill `ssh.exe` while the link must stay live.
- Serveo free-tier tunnels have time/session limits and may print promotional tips; if they expire, rerun the restart commands. The Worker still owns the stable public hostname, so the URL does not change when the tunnel reconnects.
- A permanent production-grade address on Cloudflare requires owning a custom domain/zone (and using a supported origin such as a paid tunnel or hosted server); that needs the account owner's payment/purchase approval.
- Public credentials (`serveo_key`, Wrangler OAuth state) are local to this machine and excluded from documentation by value.
