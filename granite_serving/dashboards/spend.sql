SELECT
  u.usage_date,
  u.workspace_id,
  u.billing_origin_product AS product,
  CASE
    WHEN u.billing_origin_product = 'MODEL_SERVING' AND u.product_features.serving_type = 'GPU_MODEL' THEN 'Serving: custom GPU'
    WHEN u.billing_origin_product = 'MODEL_SERVING' AND u.product_features.model_serving.offering_type = 'BATCH_INFERENCE' THEN 'Serving: batch inference'
    WHEN u.billing_origin_product = 'MODEL_SERVING' AND u.product_features.model_serving.offering_type = 'PROVISIONED_THROUGHPUT' THEN 'Serving: provisioned throughput'
    WHEN u.billing_origin_product = 'MODEL_SERVING' AND u.usage_type = 'TOKEN' THEN 'Serving: pay-per-token'
    WHEN u.billing_origin_product = 'MODEL_SERVING' AND u.product_features.serving_type = 'FEATURE' THEN 'Serving: feature serving'
    WHEN u.billing_origin_product = 'MODEL_SERVING' THEN 'Serving: custom CPU / other'
    WHEN u.billing_origin_product IN ('AI_RUNTIME') OR u.usage_type = 'GPU_TIME' THEN 'AI Runtime (serverless GPU)'
    WHEN u.billing_origin_product IN ('AGENT_BRICKS', 'SUPERVISOR_AGENT', 'AGENT_EVALUATION') THEN 'Agents'
    WHEN u.billing_origin_product IN ('AI_FUNCTIONS', 'GENIE', 'VECTOR_SEARCH', 'AI_GATEWAY') THEN CASE u.billing_origin_product WHEN 'AI_FUNCTIONS' THEN 'AI Functions' WHEN 'GENIE' THEN 'Genie' WHEN 'VECTOR_SEARCH' THEN 'Vector Search' ELSE 'AI Gateway' END
    WHEN u.billing_origin_product = 'SQL' THEN 'Serverless SQL'
    WHEN u.billing_origin_product IN ('JOBS', 'DLT', 'LAKEFLOW_CONNECT') THEN 'Serverless jobs & pipelines'
    WHEN u.billing_origin_product = 'INTERACTIVE' THEN 'Serverless notebooks'
    WHEN u.billing_origin_product IN ('APPS', 'LAKEBASE') THEN initcap(u.billing_origin_product)
    ELSE 'Other serverless'
  END AS category,
  CASE WHEN u.billing_origin_product IN ('MODEL_SERVING', 'AI_RUNTIME', 'AGENT_BRICKS', 'SUPERVISOR_AGENT', 'AGENT_EVALUATION',
                                         'AI_FUNCTIONS', 'GENIE', 'VECTOR_SEARCH', 'AI_GATEWAY')
            OR u.usage_type = 'GPU_TIME' THEN 'AI' ELSE 'Data & apps' END AS domain,
  u.sku_name LIKE '%LAUNCH%' AS is_cold_start,
  coalesce(nullif(u.usage_metadata.endpoint_name, ''), nullif(u.usage_metadata.app_name, ''),
           nullif(u.usage_metadata.job_name, ''), nullif(u.usage_metadata.warehouse_id, ''),
           nullif(u.usage_metadata.notebook_path, ''), '(n/a)') AS resource,
  coalesce(nullif(u.usage_metadata.budget_policy_id, ''), '(no usage policy)') AS usage_policy_id,
  coalesce(nullif(u.identity_metadata.run_as, ''), nullif(u.identity_metadata.owned_by, ''),
           nullif(u.identity_metadata.created_by, ''), '(system)') AS billed_identity,
  coalesce(u.custom_tags['project'], '(untagged)') AS tag_project,
  coalesce(u.custom_tags['env'], '(untagged)') AS tag_env,
  coalesce(u.custom_tags['cost_center'], '(untagged)') AS tag_cost_center,
  coalesce(u.custom_tags['model_size'], '(n/a)') AS tag_model_size,
  coalesce(u.custom_tags['precision'], '(n/a)') AS tag_precision,
  sum(u.usage_quantity) AS dbus,
  sum(CASE WHEN u.custom_tags['project'] IS NULL AND u.custom_tags['cost_center'] IS NULL THEN u.usage_quantity * CAST(lp.pricing.default AS DOUBLE) END) AS untagged_usd,
  sum(CASE WHEN coalesce(u.usage_metadata.budget_policy_id, '') = '' THEN u.usage_quantity * CAST(lp.pricing.default AS DOUBLE) END) AS no_policy_usd,
  sum(u.usage_quantity * CAST(lp.pricing.default AS DOUBLE)) AS list_usd
FROM system.billing.usage u
LEFT JOIN system.billing.list_prices lp
  ON u.sku_name = lp.sku_name AND u.cloud = lp.cloud AND u.usage_unit = lp.usage_unit
 AND u.usage_start_time >= lp.price_start_time
 AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
WHERE u.usage_date >= date_sub(current_date(), 90)
  AND coalesce(u.product_features.is_serverless, true)
  AND u.billing_origin_product NOT IN ('NETWORKING', 'DEFAULT_STORAGE')
GROUP BY ALL
