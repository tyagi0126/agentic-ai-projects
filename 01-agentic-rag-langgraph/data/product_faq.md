# Nimbus Insight — Product FAQ

*Fictional sample document for the RAG demo.*

## What is Nimbus Insight?
Nimbus Insight is an analytics platform that lets business users ask questions about their data in
plain English. It connects to PostgreSQL, Snowflake, BigQuery and MySQL.

## Pricing tiers
- **Starter** — $49 per user/month, up to 5 users, 2 data sources, community support.
- **Growth** — $99 per user/month, unlimited users, 10 data sources, 99.5% uptime SLA, email support.
- **Enterprise** — custom pricing, SSO/SAML, audit logs, on-premise deployment, 99.9% uptime SLA
  and a dedicated customer success manager.

## Error codes
- **NI-401** — the data source credentials expired; reconnect the source in Settings → Connections.
- **NI-429** — the query rate limit was hit (60 queries/min on Growth); retry after one minute.
- **NI-503** — the semantic layer is rebuilding after a schema change; usually resolves within 10 minutes.

## Data retention
Query history is retained for 90 days on Starter and Growth, and is configurable up to 7 years on
Enterprise. Customer data is encrypted at rest with AES-256 and in transit with TLS 1.3.

## Release cadence
Minor releases ship every two weeks on Tuesdays. Major releases ship quarterly with a 30-day
deprecation notice for breaking API changes.
