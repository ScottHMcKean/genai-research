# Cost and governance for self-hosted SLM endpoints

> Writing standard: this document follows ASD-STE100 Simplified Technical English.

A custom LLM endpoint bills for each GPU-hour while a replica runs.
The cost does not change with the quantity of traffic.
Use these four controls to see and control the cost:

1. Scale-to-zero (section 1).
2. Endpoint tags (section 2).
3. Serverless usage policies (section 3).
4. Usage tracking and the dashboard (section 4).

## 1. Scale-to-zero

| Environment | Setting | Reason |
|---|---|---|
| Development, demonstration, batch | `scale_to_zero_enabled=True` (default in this folder) | An idle endpoint releases its GPU. |
| Production with latency targets | `scale_to_zero_enabled=False`. Set `workload_size` for the peak load. | A cold start loads the weights again. This takes one or more minutes. The 30B takes the longest time. |

Cold-start DBUs use the `..._SERVERLESS_REAL_TIME_INFERENCE_LAUNCH_...` SKUs.
Section 3 of `03_cost_and_usage.py` shows the cold-start cost.
If the cold-start cost is high, the endpoint stops and starts too frequently.
Then keep one replica on, or send the traffic in batches.

NOTE: Custom LLM endpoints do not autoscale.

NOTE: `GPU_XLARGE` (H100) endpoints do not support scale-to-zero.

### Procedure: turn on scale-to-zero for an existing endpoint

1. Get the served entity name, model name, and model version from the endpoint.
2. Run this command with your values:

   ```bash
   databricks serving-endpoints update-config <endpoint> --json '{
     "served_entities": [{"name": "<served-entity-name>", "entity_name": "<catalog.schema.model>",
       "entity_version": "<version>", "workload_type": "GPU_LARGE", "workload_size": "Small",
       "scale_to_zero_enabled": true}]}'
   ```

3. Make sure that `config_update` shows `NOT_UPDATING` before you send traffic.

## 2. Tag standard

Endpoint tags go into `system.billing.usage.custom_tags`.
`granite_express_serving.py` adds these tags when it creates an endpoint. It updates them when it updates the endpoint.

| Key | Example | Purpose |
|---|---|---|
| `project` | `granite-express-serving` | Main cost group and dashboard filter. |
| `model_family`, `model_size`, `precision` | `granite-4.2`, `30b`, `fp8` | Compare the cost of model options. |
| `uc_model`, `uc_model_version` | `main.granite.granite_4_2_30b_fp8`, `1` | Connect the cost to the model card in UC. |
| `gpu`, `workload_type` | `1x-a100-80gb`, `GPU_LARGE` | Hardware cost. |
| `serving_stack` | `vllm-custom-llm` | Separate self-hosted cost from pay-per-token cost. |
| `env` | `dev` | Remove non-production cost from reports. |
| `owner` | user e-mail address | The person to speak to before you delete the endpoint. |
| `cost_center` | optional widget | Chargeback. |

Obey these rules:

- Use a small set of values for each key. Do not use request IDs, timestamps, or free text.
- Do not send an empty tag value. An endpoint tag value must have 1 to 1,000 characters.
- Do not use `.`, `=`, `>`, `<`, `%`, `&`, `?`, or `\` in a UC model tag key. Use `_`.
- Add tags before the endpoint gets traffic. Tags do not apply to cost from before you added them.

### Procedure: add a tag to an existing endpoint

1. Run this command:

   ```bash
   databricks serving-endpoints patch <endpoint> --json '{"add_tags": [{"key": "cost_center", "value": "cc-1234"}]}'
   ```

2. Wait a few hours. Then make sure that the tag shows in `system.billing.usage.custom_tags`.

## 3. Serverless usage policies

A serverless usage policy adds tags to all serverless use by a user or a group.
This includes Model Serving.
The API and Terraform use the old name, "budget policy".
A usage policy shows who pays. Endpoint tags show what ran.

An account admin creates the policy.
A user must have the **User** permission on the policy to select it.

### Example: Terraform (account-level provider)

```hcl
resource "databricks_budget_policy" "slm_serving" {
  policy_name = "slm-serving-applied-ai"
  custom_tags = [
    { key = "cost_center", value = "cc-1234" },
    { key = "business_unit", value = "applied-ai" },
  ]
  binding_workspace_ids = [1234567890123456] # remove this line to bind all workspaces
}
```

### Example: Python SDK (account admin)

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

### Procedure: attach a usage policy to an endpoint

1. For a new endpoint, set the `usage_policy_id` widget in `granite_express_serving.py`.
   The notebook sends the ID as `budget_policy_id` when it creates the endpoint.
2. For an existing endpoint, open the endpoint **Endpoint details** page. You must have `CAN MANAGE`.
3. Select the policy.

NOTE: A policy change applies only to use after the change.

NOTE: Usage policies for Model Serving are in Public Preview.

## 4. Usage tracking and the dashboard

### 4.1 Who pays and who calls

Model Serving billing shows the endpoint creator (`identity_metadata.created_by`). It does not show the caller.
Unity Gateway does not support custom model endpoints as destinations.
For custom endpoints, turn on the AI Gateway settings on the endpoint:

1. Run this command:

   ```bash
   databricks serving-endpoints put-ai-gateway <endpoint> --json '{
     "usage_tracking_config": {"enabled": true},
     "inference_table_config": {"enabled": true, "catalog_name": "<catalog>",
       "schema_name": "<schema>", "table_name_prefix": "<prefix>"}}'
   ```

2. Tell each caller to add `usage_context` to the request body:

   ```json
   {"messages": [...], "usage_context": {"application": "support-bot"}}
   ```

3. Wait 10 minutes. Then query `system.serving.endpoint_usage`.

The test on the custom LLM endpoints in this folder gave these results:

| Table | Requester | `usage_context` | Tokens | Full payload |
|---|---|---|---|---|
| `system.serving.endpoint_usage` | Yes | Yes | Yes, also for streamed requests | No |
| Inference table (`<prefix>_payload`) | Yes | No. The table removes it. | Streamed responses are stored as chunks. | Yes |

CAUTION: `system.serving.served_entities` can show a new endpoint hours late.
Use a `LEFT JOIN` from `endpoint_usage` to `served_entities`. An inner join removes the traffic of new endpoints.

NOTE: Billing gives the cost for each endpoint. Usage tracking gives the tokens for each request.
To get the cost for each caller, divide the endpoint cost by the token share of each caller.

### 4.2 Dashboard

Import [`dashboards/serverless_ai_spend.lvdash.json`](dashboards/serverless_ai_spend.lvdash.json):

1. In the workspace, go to **Dashboards**.
2. Click **Create dashboard > Import dashboard from file**.
3. Select `serverless_ai_spend.lvdash.json`.
4. Select a SQL warehouse.
5. Click **Publish**.

The dashboard reads only system tables. It has these global filters:
date, workspace, domain, category, usage policy, billed identity, `project`, `env`, `cost_center`, endpoint, and requester.

| Page | Contents |
|---|---|
| Serverless + AI spend | Total, AI, untagged, and no-policy spend. Daily spend by domain. Spend by category, usage policy, billed identity, and resource. |
| Tokens & users | Requests, input tokens, output tokens, and requesters from `system.serving.endpoint_usage` and `system.ai_gateway.usage`. |
| Dedicated endpoints | Spend, billed hours, cold-start spend, and tracked tokens for each GPU or CPU endpoint. |

To change the dashboard, edit the SQL files in `dashboards/`. Then run `python3 build_dashboard.py` in that folder.

NOTE: `system.billing.usage` contains the data of all workspaces in the account.
Use the **Workspace** filter.

NOTE: Billing rows arrive some hours late.

NOTE: `system.billing.list_prices` gives list prices. Your contract discount is not included.

Databricks also supplies a [Model Serving cost dashboard](https://docs.databricks.com/aws/en/admin/system-tables/model-serving-cost).
It filters by endpoint and tag key. The tags in section 2 also work in that dashboard.

## 5. Unit cost

The cost per token of a dedicated endpoint decreases when its use increases:

```
$ per 1M output tokens = ($ per endpoint-hour) / (output tokens per second × 3600) × 1,000,000
```

Calculate this value at the single-user throughput and at the peak throughput. `loadtest.py` measures both.
Real traffic is between these two values.
If the traffic stays near the single-user value, a pay-per-token model can cost less.
A dedicated endpoint costs less when it has continuous batched traffic.
Also use a dedicated endpoint when you need a model that pay-per-token does not supply.
Examples are a fine-tuned model or a specific open-weights release.
