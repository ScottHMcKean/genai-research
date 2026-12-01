WITH entities AS (
  SELECT served_entity_id, any_value(endpoint_name) AS endpoint_name, any_value(entity_type) AS entity_type
  FROM system.serving.served_entities GROUP BY served_entity_id
)
SELECT date(eu.request_time) AS request_date, eu.workspace_id,
       'Model Serving endpoint' AS source,
       -- served_entities lags new endpoints by hours; fall back to the ID so their traffic still shows
       coalesce(e.endpoint_name, concat('served_entity:', eu.served_entity_id)) AS endpoint,
       coalesce(e.entity_type, '(pending served_entities)') AS destination_type,
       eu.requester,
       coalesce(eu.usage_context['application'], eu.usage_context['app'], eu.usage_context['project'], '(none)') AS app,
       eu.status_code >= 400 AS is_error,
       count(*) AS requests,
       sum(eu.input_token_count) AS input_tokens,
       sum(eu.output_token_count) AS output_tokens
FROM system.serving.endpoint_usage eu
LEFT JOIN entities e ON eu.served_entity_id = e.served_entity_id
WHERE eu.request_time >= date_sub(current_date(), 90)
GROUP BY ALL
UNION ALL
SELECT date(g.event_time), g.workspace_id, 'Unity Gateway',
       coalesce(nullif(g.service_name, ''), g.endpoint_name), coalesce(nullif(g.destination_type, ''), g.service_type),
       g.requester,
       coalesce(g.request_tags['application'], g.request_tags['app'], g.request_tags['project'], '(none)'),
       g.status_code >= 400,
       count(*), sum(g.input_tokens), sum(g.output_tokens)
FROM system.ai_gateway.usage g
WHERE g.event_time >= date_sub(current_date(), 90)
GROUP BY ALL
