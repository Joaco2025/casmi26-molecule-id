---
name: feedback-kaggle-official-api
description: "Scrape Kaggle only via the official kaggle CLI/API, not internal web endpoints"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 1baf9039-858c-4015-993f-efa61ef98bfe
  modified: 2026-11-19T20:59:25.508Z
---

Use the official Kaggle CLI/API (`kaggle kernels list/pull`, `competitions topics list`, `competitions topic-messages`, `competitions leaderboard`) to gather notebooks and forum data.

**Why:** User explicitly asked for official APIs; calling Kaggle's internal `/api/i/...` endpoints from the browser was blocked as unauthorized.
**How to apply:** For kernel scores not exposed by the API, rely on titles/notebook text rather than internal endpoints. topics list needs `--page-token` paging; topic-messages output must be parsed with json raw_decode (trailing text).
