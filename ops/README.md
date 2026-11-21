# Monitoring

Start: `make ops-up` (Prometheus + Grafana). `make full-up` also starts the app container
(needs `RAG_API_KEY` and `ANTHROPIC_API_KEY` in your shell). Ports are bound to 127.0.0.1.

- Prometheus: http://127.0.0.1:9090   Grafana: http://127.0.0.1:3000 (login `admin` / `$GRAFANA_ADMIN_PASSWORD`, default `admin`; dashboard "docs-rag-assistant")

Prometheus scrapes two targets every 15 s: `app:8080` (the container) and
`host.docker.internal:8080` (a service started directly on the laptop).

- Local service: `make api-ops` starts it on the Docker bridge address (the gateway of the default
  bridge network, 172.17.0.1 here) with `RAG_METRICS_PUBLIC=1`. Prometheus reaches it at
  `host.docker.internal:8080`; the LAN cannot, because that address is not on the LAN. (`make api`
  binds 127.0.0.1 only, which Docker cannot reach.)
- Hosting: leave `RAG_METRICS_PUBLIC` off. The Prometheus entrypoint writes `$RAG_API_KEY` to a file
  and sends it as `Authorization: Bearer <key>`.

Alerts are in `ops/alerts.yml` (error rate over 5% for 5 min, p95 over 30 s, daily spend over 80%
of `rag_daily_cap_usd`). Prometheus loads them at start; check at http://127.0.0.1:9090/alerts.
Backend errors exclude caller mistakes (too long, rate limited, budget reached).

Grafana allows anonymous Viewer access (no login) so the dashboard opens at once. This is for the
laptop only: ports are bound to 127.0.0.1, and `GF_AUTH_ANONYMOUS_ENABLED` must be off when hosted.
