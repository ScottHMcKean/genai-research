# Serverless + AI spend dashboard

> Writing standard: ASD-STE100 Simplified Technical English.

This AI/BI dashboard shows serverless and AI spend, tokens, and users. It reads only system tables.

| File | Purpose |
|---|---|
| `serverless_ai_spend.lvdash.json` | The dashboard. Import this file. |
| `spend.sql` | Dataset 1: spend for each day, category, usage policy, identity, tag, and resource. |
| `requests.sql` | Dataset 2: requests and tokens for each requester and application. |
| `unit_cost.sql` | Dataset 3: cost and tracked tokens for each dedicated endpoint. |
| `build_dashboard.py` | Generates the JSON file from the SQL files. |

## Procedure: import the dashboard

1. In the workspace, go to **Dashboards**.
2. Click **Create dashboard > Import dashboard from file**.
3. Select `serverless_ai_spend.lvdash.json`.
4. Select a SQL warehouse.
5. Click **Publish**.

## Procedure: change the dashboard

1. Edit the SQL files.
2. In this folder, run `python3 build_dashboard.py`.
3. Import the new JSON file.

## Requirements

- `SELECT` on `system.billing`. For token data, also `SELECT` on `system.serving` and `system.ai_gateway`.
- For tokens from custom model endpoints, turn on usage tracking on each endpoint.

NOTE: `system.billing.usage` contains all workspaces in the account. Use the **Workspace** filter.
