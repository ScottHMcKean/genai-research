WITH cost AS (
  SELECT u.usage_date, u.workspace_id, u.usage_metadata.endpoint_name AS endpoint,
         coalesce(u.custom_tags['model_size'], '(n/a)') AS tag_model_size,
         coalesce(u.custom_tags['precision'], '(n/a)') AS tag_precision,
         sum(u.usage_quantity * CAST(lp.pricing.default AS DOUBLE)) AS list_usd,
         sum(CASE WHEN u.sku_name LIKE '%LAUNCH%' THEN u.usage_quantity * CAST(lp.pricing.default AS DOUBLE) END) AS cold_start_usd,
         sum((unix_timestamp(u.usage_end_time) - unix_timestamp(u.usage_start_time)) / 3600.0) AS billed_hours
  FROM system.billing.usage u
  LEFT JOIN system.billing.list_prices lp
    ON u.sku_name = lp.sku_name AND u.cloud = lp.cloud AND u.usage_unit = lp.usage_unit
   AND u.usage_start_time >= lp.price_start_time
   AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
  WHERE u.billing_origin_product = 'MODEL_SERVING'
    AND u.product_features.serving_type IN ('GPU_MODEL', 'MODEL')
    AND u.usage_date >= date_sub(current_date(), 90)
  GROUP BY ALL
),
entities AS (
  SELECT served_entity_id, any_value(endpoint_name) AS endpoint_name FROM system.serving.served_entities GROUP BY 1
),
traffic AS (
  SELECT date(eu.request_time) AS usage_date, e.endpoint_name AS endpoint,
         count(*) AS requests, count(DISTINCT eu.requester) AS requesters,
         sum(eu.output_token_count) AS output_tokens, sum(eu.input_token_count) AS input_tokens
  FROM system.serving.endpoint_usage eu JOIN entities e ON eu.served_entity_id = e.served_entity_id
  WHERE eu.request_time >= date_sub(current_date(), 90)
  GROUP BY ALL
)
-- Tokens join through served_entities, which lags new endpoints by hours.
SELECT c.*, coalesce(t.requests, 0) AS requests, coalesce(t.requesters, 0) AS requesters,
       coalesce(t.input_tokens, 0) AS input_tokens, coalesce(t.output_tokens, 0) AS output_tokens,
       c.list_usd / nullif(t.output_tokens, 0) * 1e6 AS usd_per_1m_output_tokens,
       t.requests IS NULL AS no_tracked_traffic
FROM cost c LEFT JOIN traffic t ON c.usage_date = t.usage_date AND c.endpoint = t.endpoint
