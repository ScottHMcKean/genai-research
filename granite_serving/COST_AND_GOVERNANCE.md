# Cost governance for self-hosted SLM endpoints

A custom LLM endpoint bills per **GPU-hour** while it has a replica up, whatever its traffic. Three controls
keep that spend visible and bounded: **scale-to-zero**, **tags**, and **serverless usage policies**. The
notebook [`03_cost_and_usage.py`](03_cost_and_usage.py) reports the result from the system tables.

## 1. Scale-to-zero

| Environment | Setting | Why |
|---|---|---|
| dev / demo / batch | `scale_to_zero_enabled=True` (this repo's default) | An idle endpoint releases its GPU. |
| production, latency-sensitive | `False`, with `workload_size` sized for peak | A cold start reloads the weights: one to several minutes, longest for the 30B. |

Cold-start DBUs are billed under `..._SERVERLESS_REAL_TIME_INFERENCE_LAUNCH_...` SKUs, which section 3 of the cost
notebook reports. A high cold-start share means the endpoint keeps bouncing to zero. Either keep it warm or batch the
traffic. Custom LLM endpoints don't autoscale. `GPU_XLARGE` (H100) doesn't support scale-to-zero.

To switch it on for an existing endpoint, resend its served entity with the flag set:

```bash
databricks serving-endpoints update-config <endpoint> --json '{
  "served_entities": [{"name": "<served-entity-name>", "entity_name": "<catalog.schema.model>",
    "entity_version": "<v>", "workload_type": "GPU_LARGE", "workload_size": "Small",
    "scale_to_zero_enabled": true}]}'
```

## 2. Tagging standard

Endpoint tags and usage-policy tags both land in `system.billing.usage.custom_tags`. `granite_express_serving.py`
sets these on create and refreshes them on every update:

| Key | Example | Purpose |
|---|---|---|
| `project` | `granite-express-serving` | Top-level attribution and dashboard filter |
| `model_family` / `model_size` / `precision` | `granite-4.2` / `30b` / `fp8` | Compare cost across model choices |
| `uc_model` / `uc_model_version` | `main.granite.granite_4_2_30b_fp8` / `1` | Join spend back to the model card in UC |
| `gpu` / `workload_type` | `1x-a100-80gb` / `GPU_LARGE` | Hardware cost lines |
| `serving_stack` | `vllm-custom-llm` | Separate self-hosted from pay-per-token |
| `env` | `dev` | Exclude non-production spend |
| `owner` | user e-mail | Who to ask before deleting |
| `cost_center` | optional widget | Chargeback |

Rules learned while testing:
- Keep values low-cardinality: no request IDs, timestamps, or free text. Every distinct value is a dashboard group.
- Endpoint tag values must be 1–1,000 characters, so leave a tag off rather than send an empty string.
- Unity Catalog **model** tag keys can't contain `.`, `=`, `>`, `<`, `%`, `&`, `?`, or `\`. Use `_` (this repo uses
  `loadtest_*`, `openai_compat_*`).
- Tags aren't retroactive. Spend before a tag was added stays untagged, and the cost notebook lists untagged
  serving spend so you can close the gap.

Add tags to an existing endpoint:

```bash
databricks serving-endpoints patch <endpoint> --json '{"add_tags": [{"key": "cost_center", "value": "cc-1234"}]}'
```

## 3. Serverless usage policies

A usage policy (the API and Terraform still call it a *budget policy*) attaches account-defined tags to all of a
user's or group's serverless usage, Model Serving included. It answers **who pays**, while endpoint tags
answer **what ran**. An account admin creates it. Users need the policy's **User** permission to select it.

**Terraform** (account-level provider):

```hcl
resource "databricks_budget_policy" "slm_serving" {
  policy_name = "slm-serving-applied-ai"
  custom_tags = [
    { key = "cost_center", value = "cc-1234" },
    { key = "business_unit", value = "applied-ai" },
  ]
  binding_workspace_ids = [1234567890123456] # omit for all workspaces
}
```

**Python SDK** (account admin):

```python
from databricks.sdk import AccountClient
from databricks.sdk.service.billing import BudgetPolicy
from databricks.sdk.service.compute import CustomPolicyTag

a = AccountClient()
policy = a.budget_policy.create(policy=BudgetPolicy(
    policy_name="slm-serving-applied-ai",
    custom_tags=[CustomPolicyTag(key="cost_center", value="cc-1234"),
                 CustomPolicyTag(key="business_unit", value="applied-ai")],
))
print(policy.policy_id)
```

**Attach it to an endpoint:** pass the ID as the deploy notebook's `usage_policy_id` widget. The SDK sends it as
`budget_policy_id` on `serving_endpoints.create`. For an existing endpoint, set it on the endpoint's **Endpoint
details** page, which needs `CAN MANAGE`. Users with an assigned policy get it on new endpoints automatically. Policy
changes apply only to usage after the change. Usage policies are in Public Preview for Model Serving.

## 4. Dashboard

**This repo's dashboard:** [`dashboards/serverless_ai_spend.lvdash.json`](dashboards/serverless_ai_spend.lvdash.json)
covers all serverless and AI spend. It has global filters for date, workspace, domain, category, usage policy,
billed identity, `project` / `env` / `cost_center` tags, endpoint, and requester, and three pages:
- **Spend:** policy, identity, and resource breakdowns.
- **Tokens & users:** from `system.serving.endpoint_usage` plus `system.ai_gateway.usage`.
- **Dedicated endpoints:** $ against tracked tokens.

Model Serving bills the endpoint creator, not the caller. For per-caller spend on custom endpoints, turn on
**usage tracking** in the endpoint's AI Gateway settings. Callers can attribute traffic to an app with
`usage_context`, e.g. `{"usage_context": {"application": "support-bot"}}`.

Tested on the custom LLM endpoints in this repo:
- **`endpoint_usage`** records requester, `usage_context`, tokens (streamed included), and status within ~10 minutes.
- **Inference tables** keep full payloads but drop `usage_context`.
- **`system.serving.served_entities`** can lag new endpoints by hours, so `LEFT JOIN` to it.
- **Per-caller dollars** on a dedicated endpoint are an allocation: endpoint $/hour split by each caller's share of
  tokens.


Start with Databricks' **Model Serving cost dashboard**
([docs](https://docs.databricks.com/aws/en/admin/system-tables/model-serving-cost),
[`.lvdash.json`](https://github.com/databricks-demos/dbdemos-notebooks/blob/141d6f9addeae3a39898b0f810d50b7370d5090c/product_demos/Unity-Catalog/uc-04-system-tables/_resources/dashboards/model-serving-cost.lvdash.json)).
It filters by workspace, date, endpoint, and tag key, so the tags above work there directly. For SLM decisions,
add the views from `03_cost_and_usage.py`:

| Tile | Query (section) | Decision it supports |
|---|---|---|
| Daily list $ by endpoint | 1 | Which endpoints to keep, shrink, or delete |
| $ by `model_size` × `precision` | 2 | Is the larger model worth it, and does FP8 pay off? |
| Untagged serving spend | 2 | Tagging gaps to close |
| Cold-start share | 3 | Keep warm vs scale to zero |
| Requests, tokens, error % | 4 | Real utilization (needs usage tracking on the endpoint) |
| $/endpoint-hour and $/1M output tokens (1 user vs peak) | 5 | Self-host vs pay-per-token |

Two notes on reading the numbers:
- `system.billing.usage` is **account-wide** and rows arrive a few hours late. Filter on `workspace_id`, which the
  notebook does by default.
- `list_prices` gives **list** prices. Apply your discount separately.

### Unit economics

A dedicated endpoint's cost per token falls as utilization rises:

```
$ per 1M output tokens = ($ per endpoint-hour) / (output tokens/s × 3600) × 1,000,000
```

Price each endpoint at its measured single-user and peak throughput, which `loadtest.py` records. Real traffic
lands in between. If it stays near the single-user figure, a pay-per-token model of similar quality usually costs
less. Self-hosting pays off with sustained, batched traffic, or when you need a model that pay-per-token doesn't
offer, such as a fine-tune or a specific open-weights release.
