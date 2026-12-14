-- Map the LiteLLM table onto MLflow's trace tables. Run by notebooks/00_setup.py.
--
-- Tokens ${catalog}, ${schema}, ${source_table} are replaced
-- from job parameters. Creates views only (no data is copied here):
--
--   litellm_source              -> the LiteLLM Zerobus table (${source_table})
--   litellm_mlflow_calls        -> one row per LiteLLM call: ids, user/session, AS OF price, cost, tags
--   litellm_mlflow_spans        -> rows shaped exactly like <prefix>_otel_spans
--   litellm_mlflow_annotations  -> rows shaped exactly like <prefix>_otel_annotations (trace metadata + tags)
--
-- One LiteLLM call (litellm_call_id) = one MLflow trace with one root span. The span matches what
-- LiteLLM's own MLflow callback (mlflow.litellm.autolog) writes, plus MLflow keys that callback leaves
-- empty (tools, model/provider/cost, user/session) and the rest of the LiteLLM row as litellm.*.

CREATE OR REPLACE VIEW ${catalog}.${schema}.litellm_source
COMMENT 'The LiteLLM Zerobus trace table this pipeline reads'
AS SELECT * FROM ${source_table};

-- ---------------------------------------------------------------------------------------------
-- Per-call fields, including the AS OF price match and the cost.
-- ---------------------------------------------------------------------------------------------
CREATE OR REPLACE VIEW ${catalog}.${schema}.litellm_mlflow_calls AS
WITH base AS (
  SELECT
    s.*,
    md5(coalesce(s.litellm_call_id, s.id))                                AS mlflow_trace_id,
    substr(md5(concat('span:', coalesce(s.litellm_call_id, s.id))), 1, 16) AS mlflow_span_id,
    concat('litellm-', coalesce(s.call_type, 'completion'))               AS span_name,
    s.status = 'failure'                                                  AS is_error,
    nullif(s.session_id, '')                                              AS session,
    -- who the call was made for: the OpenAI `user` param (end_user) first, then the key owner.
    -- The proxy master key logs user_id = 'default_user_id', which identifies nobody.
    coalesce(nullif(s.end_user, ''),
             nullif(s.metadata:user_api_key_end_user_id::string, ''),
             nullif(nullif(s.user_id, ''), 'default_user_id'),
             nullif(s.metadata:user_api_key_user_email::string, ''))     AS trace_user,
    -- price-match keys: proxy rows carry "provider/model", SDK rows carry "model"
    lower(s.custom_llm_provider)                                          AS provider_key,
    lower(IF(startswith(lower(s.model), concat(lower(s.custom_llm_provider), '/')),
             substr(s.model, length(s.custom_llm_provider) + 2), s.model)) AS model_key,
    lower(nullif(s.model_group, ''))                                      AS model_group_key,
    -- cached input tokens (OpenAI and Anthropic usage shapes)
    coalesce(s.metadata:usage_object.prompt_tokens_details.cached_tokens::bigint,
             s.metadata:usage_object.cache_read_input_tokens::bigint,
             s.response:usage.prompt_tokens_details.cached_tokens::bigint,
             s.response:usage.cache_read_input_tokens::bigint, 0)        AS cache_read_tokens,
    coalesce(s.metadata:usage_object.cache_creation_input_tokens::bigint,
             s.response:usage.cache_creation_input_tokens::bigint, 0)    AS cache_creation_tokens,
    try_cast(s.hidden_params:additional_headers['x-litellm-attempted-retries']::string AS INT)   AS retries,
    try_cast(s.hidden_params:additional_headers['x-litellm-attempted-fallbacks']::string AS INT) AS fallbacks,
    nullif(concat_ws('/',
      s.metadata:requester_custom_headers['x-stainless-lang']::string,
      s.metadata:requester_custom_headers['x-stainless-package-version']::string), '')   AS client_sdk,
    -- client-supplied request metadata, minus fields mapped elsewhere and the raw request headers
    map_filter(try_variant_get(s.metadata, '$.requester_metadata', 'MAP<STRING, VARIANT>'),
               (k, v) -> k NOT IN ('tags', 'spend_logs_metadata', 'headers', 'trace_id',
                                   'session_id', 'used_client_oauth_token'))      AS requester_md,
    try_variant_get(s.metadata, '$.spend_logs_metadata', 'MAP<STRING, VARIANT>')  AS spend_md
  FROM ${catalog}.${schema}.litellm_source s
),
price AS (   -- AS OF join: the price row valid at the call's start_time, highest priority wins
  SELECT b.mlflow_trace_id,
         p.input_cost_per_token AS p_in, p.output_cost_per_token AS p_out,
         p.cache_read_input_cost_per_token AS p_cache_read,
         p.cache_creation_input_cost_per_token AS p_cache_creation,
         p.source AS p_source, p.valid_from AS p_valid_from, p.currency AS p_currency
  FROM base b
  JOIN ${catalog}.${schema}.litellm_model_prices_scd2 p
    ON ((p.provider = b.provider_key AND p.model = b.model_key)
        OR (p.provider = '*' AND p.model = b.model_group_key))
   AND b.start_time >= p.valid_from
   AND (p.valid_to IS NULL OR b.start_time < p.valid_to)
  QUALIFY row_number() OVER (PARTITION BY b.mlflow_trace_id
                             ORDER BY p.priority DESC, p.provider = '*', p.valid_from DESC) = 1
),
costed AS (
  SELECT b.*, p.p_in, p.p_out, p.p_cache_read, p.p_cache_creation, p.p_source, p.p_valid_from,
    CASE WHEN p.p_source IS NOT NULL AND coalesce(b.total_tokens, 0) > 0 THEN 'price_table'
         WHEN coalesce(b.response_cost, 0) > 0                         THEN 'litellm'
         ELSE 'none' END                                                AS cost_source,
    greatest(coalesce(b.prompt_tokens, 0) - b.cache_read_tokens - b.cache_creation_tokens, 0)
                                                                        AS uncached_input_tokens
  FROM base b LEFT JOIN price p USING (mlflow_trace_id)
),
priced AS (
  SELECT c.*,
    CASE c.cost_source
      WHEN 'price_table' THEN c.uncached_input_tokens * coalesce(c.p_in, 0)
                            + c.cache_read_tokens     * coalesce(c.p_cache_read, c.p_in, 0)
                            + c.cache_creation_tokens * coalesce(c.p_cache_creation, c.p_in, 0)
      WHEN 'litellm'     THEN coalesce(c.cost_breakdown:input_cost::double, 0) END   AS input_cost,
    CASE c.cost_source
      WHEN 'price_table' THEN coalesce(c.completion_tokens, 0) * coalesce(c.p_out, 0)
      WHEN 'litellm'     THEN coalesce(c.cost_breakdown:output_cost::double, 0) END  AS output_cost,
    CASE c.cost_source
      WHEN 'price_table' THEN input_cost + output_cost
      WHEN 'litellm'     THEN coalesce(c.cost_breakdown:total_cost::double, c.response_cost) END AS total_cost
  FROM costed c
)
SELECT
  c.*,
  -- span inputs exactly as LiteLLM's MLflow callback builds them (_construct_input)
  to_json(named_struct(
    'messages',    c.messages,
    'functions',   c.model_parameters:functions,
    'tools',       c.model_parameters:tools,
    'stream',      c.model_parameters:stream,
    'tool_choice', c.model_parameters:tool_choice,
    'user',        c.model_parameters:user,
    'prediction',  c.model_parameters:prediction))                      AS inputs_json,
  IF(c.is_error, NULL, to_json(c.response))                             AS outputs_json,
  to_json(named_struct(
    'input_tokens', c.prompt_tokens, 'output_tokens', c.completion_tokens,
    'total_tokens', c.total_tokens,
    'cache_read_input_tokens',     IF(c.cache_read_tokens > 0, c.cache_read_tokens, NULL),
    'cache_creation_input_tokens', IF(c.cache_creation_tokens > 0, c.cache_creation_tokens, NULL)))
                                                                        AS usage_json,
  IF(c.cost_source = 'none', NULL,
     to_json(named_struct('input_cost', c.input_cost, 'output_cost', c.output_cost,
                          'total_cost', c.total_cost)))                 AS cost_json,
  to_json(named_struct('source', c.p_source, 'valid_from', c.p_valid_from,
                       'input_cost_per_token', c.p_in, 'output_cost_per_token', c.p_out,
                       'cache_read_input_cost_per_token', c.p_cache_read,
                       'cache_creation_input_cost_per_token', c.p_cache_creation)) AS price_json,
  -- previews: last user message in, first choice's content out
  element_at(filter(CAST(c.messages AS ARRAY<VARIANT>), m -> m:role::string = 'user'), -1):content::string
                                                                        AS last_user_text,
  c.response:choices[0].message.content::string                        AS first_choice_text,
  -- trace tags (k, v): request tags "k:v" / "k: v" (incl. User-Agent and extra_spend_tag_headers),
  -- spend_logs_metadata as spend.<k>, and a few litellm.* facets for filtering in the UI
  filter(concat(
    coalesce(transform(CAST(c.request_tags AS ARRAY<STRING>),
               t -> named_struct('k', trim(split_part(t, ':', 1)),
                                 'v', IF(instr(t, ':') > 0, trim(substr(t, instr(t, ':') + 1)), ''))),
             CAST(array() AS ARRAY<STRUCT<k: STRING, v: STRING>>)),
    coalesce(transform(map_entries(c.spend_md),
               e -> named_struct('k', concat('spend.', e.key), 'v', substr(e.value::string, 1, 4096))),
             CAST(array() AS ARRAY<STRUCT<k: STRING, v: STRING>>)),
    array(
      named_struct('k', 'litellm.model_group', 'v', nullif(c.model_group, '')),
      named_struct('k', 'litellm.provider',    'v', c.custom_llm_provider),
      named_struct('k', 'litellm.team',        'v', c.team_alias),
      named_struct('k', 'litellm.key_alias',   'v', c.api_key_alias),
      named_struct('k', 'litellm.end_user',    'v', c.trace_user),
      named_struct('k', 'litellm.status',      'v', c.status),
      named_struct('k', 'litellm.cost_source', 'v', c.cost_source),
      named_struct('k', 'litellm.error',       'v', IF(c.is_error,
          coalesce(nullif(c.error_information:normalized_error::string, ''),
                   nullif(c.error_information:error_class::string, '')), NULL)),
      named_struct('k', 'litellm.retries',     'v', IF(c.retries > 0, string(c.retries), NULL)),
      named_struct('k', 'litellm.fallbacks',   'v', IF(c.fallbacks > 0, string(c.fallbacks), NULL)))
  ), x -> x.k <> '' AND x.v IS NOT NULL)                                AS tag_pairs
FROM priced c;

-- ---------------------------------------------------------------------------------------------
-- Spans: one root span per call, same columns as <prefix>_otel_spans.
-- ---------------------------------------------------------------------------------------------
CREATE OR REPLACE VIEW ${catalog}.${schema}.litellm_mlflow_spans AS
SELECT
  coalesce(c.id, c.litellm_call_id)                                     AS record_id,
  c.start_time                                                          AS time,
  to_date(c.start_time)                                                 AS date,
  'litellm'                                                             AS service_name,
  c.mlflow_trace_id                                                     AS trace_id,
  c.mlflow_span_id                                                      AS span_id,
  ''                                                                    AS trace_state,
  ''                                                                    AS parent_span_id,
  0                                                                     AS flags,
  c.span_name                                                           AS name,
  'SPAN_KIND_INTERNAL'                                                  AS kind,
  unix_micros(c.start_time) * 1000                                      AS start_time_unix_nano,
  unix_micros(c.end_time) * 1000                                        AS end_time_unix_nano,
  -- to_json drops NULL fields; LiteLLM's callback keeps an explicit null cache_hit, so splice it back
  parse_json(IF(c.cache_hit IS NULL, concat('{"cache_hit":null,', substr(attrs_json, 2)), attrs_json))
                                                                        AS attributes,
  0                                                                     AS dropped_attributes_count,
  -- failed calls: the OTel exception event LiteLLM's MLflow callback records
  IF(c.is_error,
     array(named_struct(
       'time_unix_nano', unix_micros(c.end_time) * 1000,
       'name', 'exception',
       'attributes', parse_json(to_json(named_struct(
          'exception.message',    c.error_str,
          'exception.type',       nullif(c.error_information:error_class::string, ''),
          'exception.stacktrace', nullif(c.error_information:traceback::string, '')))),
       'dropped_attributes_count', 0)),
     CAST(array() AS ARRAY<STRUCT<time_unix_nano: BIGINT, name: STRING, attributes: VARIANT,
                                  dropped_attributes_count: INT>>))     AS events,
  0                                                                     AS dropped_events_count,
  CAST(array() AS ARRAY<STRUCT<trace_id: STRING, span_id: STRING, trace_state: STRING,
                               attributes: VARIANT, dropped_attributes_count: INT,
                               flags: INT>>)                            AS links,
  0                                                                     AS dropped_links_count,
  -- native leaves the status description empty; the error text is on the exception event
  named_struct('message', '',
               'code', IF(c.is_error, 'STATUS_CODE_ERROR', 'STATUS_CODE_OK')) AS status,
  named_struct('attributes', parse_json('{"service.name":"litellm"}'),
               'dropped_attributes_count', 0)                           AS resource,
  ''                                                                    AS resource_schema_url,
  named_struct('name', 'litellm-zerobus-mlflow-mapping', 'version', '3',
               'attributes', parse_json('{}'), 'dropped_attributes_count', 0) AS instrumentation_scope,
  ''                                                                    AS span_schema_url
FROM (
  SELECT c.*, to_json(named_struct(
    -- MLflow span keys
    'mlflow.spanType',        IF(c.call_type IN ('embedding', 'aembedding', 'embeddings'), 'EMBEDDING', 'LLM'),
    'mlflow.spanInputs',      parse_json(c.inputs_json),
    'mlflow.spanOutputs',     IF(c.outputs_json IS NULL, NULL, parse_json(c.outputs_json)),
    'mlflow.spanLogLevel',    IF(c.is_error, 40, 20),
    'mlflow.spanStartTimeNs', unix_micros(c.start_time) * 1000,
    'mlflow.chat.tokenUsage', parse_json(c.usage_json),
    'mlflow.chat.tools',      c.model_parameters:tools,
    'mlflow.llm.model',       c.model,
    'mlflow.llm.provider',    c.custom_llm_provider,
    'mlflow.llm.cost',        IF(c.cost_json IS NULL, NULL, parse_json(c.cost_json)),
    'mlflow.message.format',  'openai',
    'user.id',                c.trace_user,
    'session.id',             c.session,
    -- the attributes LiteLLM's MLflow callback writes (_extract_attributes)
    'litellm_call_id',        c.litellm_call_id,
    'call_type',              c.call_type,
    'model',                  c.model,
    'api_base',               c.api_base,
    'cache_hit',              c.cache_hit,
    'raw_llm_response',       c.response,
    'response_cost',          c.response_cost,
    'saved_cache_cost',       c.saved_cache_cost,
    'request_tags',           c.request_tags,
    -- cost provenance
    'litellm.cost_source',           c.cost_source,
    'litellm.price',                 IF(c.p_source IS NULL, NULL, parse_json(c.price_json)),
    'litellm.list_cost_usd',         c.response_cost,
    'litellm.cost_breakdown',        c.cost_breakdown,
    'litellm.cache_read_tokens',     IF(c.cache_read_tokens > 0, c.cache_read_tokens, NULL),
    'litellm.cache_creation_tokens', IF(c.cache_creation_tokens > 0, c.cache_creation_tokens, NULL),
    -- who / where
    'litellm.end_user',              c.end_user,
    'litellm.user_id',               c.user_id,
    'litellm.user_email',            c.metadata:user_api_key_user_email::string,
    'litellm.api_key_hash',          c.api_key_hash,
    'litellm.api_key_alias',         c.api_key_alias,
    'litellm.team_id',               c.team_id,
    'litellm.team_alias',            c.team_alias,
    'litellm.org_id',                c.org_id,
    'litellm.org_alias',             c.metadata:user_api_key_org_alias::string,
    'litellm.project_id',            c.metadata:user_api_key_project_id::string,
    'litellm.project_alias',         c.metadata:user_api_key_project_alias::string,
    'litellm.request_route',         c.metadata:user_api_key_request_route::string,
    'litellm.requester_ip_address',  c.requester_ip_address,
    'litellm.user_agent',            c.user_agent,
    'litellm.client_sdk',            c.client_sdk,
    'litellm.requester_metadata',    IF(size(c.requester_md) > 0, parse_json(to_json(c.requester_md)), NULL),
    'litellm.requester_custom_headers', c.metadata:requester_custom_headers,
    'litellm.spend_logs_metadata',   c.metadata:spend_logs_metadata,
    -- routing / model
    'litellm.id',                    c.id,
    'litellm.trace_id',              c.trace_id,
    'litellm.session_id',            c.session,
    'litellm.status',                c.status,
    'litellm.model_group',           nullif(c.model_group, ''),
    'litellm.model_id',              c.model_id,
    'litellm.deployment_id',         c.hidden_params:model_id::string,
    'litellm.custom_llm_provider',   c.custom_llm_provider,
    'litellm.retries',               c.retries,
    'litellm.fallbacks',             c.fallbacks,
    'litellm.additional_headers',    c.hidden_params:additional_headers,
    -- timing
    'litellm.stream',                c.stream,
    'litellm.completion_start_time', c.completion_start_time,
    'litellm.time_to_first_token_ms',
        round((unix_micros(c.completion_start_time) - unix_micros(c.start_time)) / 1000.0, 3),
    'litellm.response_time_s',       c.response_time,
    -- request details
    'litellm.model_parameters',      c.model_parameters,
    'litellm.usage_object',          c.metadata:usage_object,
    'litellm.hidden_params',         c.hidden_params,
    'litellm.guardrail_information', c.guardrail_information,
    'litellm.applied_guardrails',    c.metadata:applied_guardrails,
    'litellm.mcp_tool_call_metadata',      c.metadata:mcp_tool_call_metadata,
    'litellm.prompt_management_metadata',  c.metadata:prompt_management_metadata,
    'litellm.vector_store_request_metadata', c.metadata:vector_store_request_metadata,
    'litellm.error_str',             IF(c.is_error, c.error_str, NULL),
    'litellm.error_information',     IF(c.is_error, c.error_information, NULL)
  )) AS attrs_json
  FROM ${catalog}.${schema}.litellm_mlflow_calls c
) c;

-- ---------------------------------------------------------------------------------------------
-- Annotations: the trace METADATA row and TAG rows MLflow writes for every trace.
-- Same columns as <prefix>_otel_annotations. IDs are deterministic so MERGE can dedupe.
-- Trace metadata values are capped at 250 characters, as MLflow does.
-- ---------------------------------------------------------------------------------------------
CREATE OR REPLACE VIEW ${catalog}.${schema}.litellm_mlflow_annotations AS
WITH c AS (
  SELECT *,
    IF(length(inputs_json)  > 250, concat(substr(inputs_json,  1, 247), '...'), inputs_json)  AS ti,
    IF(length(outputs_json) > 250, concat(substr(outputs_json, 1, 247), '...'), outputs_json) AS tou
  FROM ${catalog}.${schema}.litellm_mlflow_calls
),
meta AS (
  SELECT c.mlflow_trace_id, c.end_time,
    substr(coalesce(c.last_user_text, c.inputs_json), 1, 10000)                       AS request_preview,
    substr(coalesce(nullif(c.first_choice_text, ''), c.outputs_json, c.error_str), 1, 10000) AS response_preview,
    map_filter(map_concat(
      map(
        'mlflow.trace_schema.version', '4',
        'mlflow.traceInputs',          c.ti,
        'mlflow.traceOutputs',         c.tou,
        'mlflow.trace.tokenUsage',     c.usage_json,
        'mlflow.trace.cost',           c.cost_json,
        'mlflow.trace.user',           c.trace_user,
        'mlflow.trace.session',        c.session,
        'mlflow.source.name',          'litellm',
        'mlflow.source.type',          'EXTERNAL',
        'litellm.call_id',             c.litellm_call_id,
        'litellm.trace_id',            c.trace_id,
        'litellm.status',              c.status,
        'litellm.model',               c.model,
        'litellm.model_group',         nullif(c.model_group, ''),
        'litellm.provider',            c.custom_llm_provider,
        'litellm.deployment_id',       c.hidden_params:model_id::string,
        'litellm.end_user',            c.end_user,
        'litellm.user_id',             c.user_id,
        'litellm.user_email',          c.metadata:user_api_key_user_email::string,
        'litellm.team_id',             c.team_id,
        'litellm.team_alias',          c.team_alias,
        'litellm.api_key_alias',       c.api_key_alias,
        'litellm.org_id',              c.org_id,
        'litellm.org_alias',           c.metadata:user_api_key_org_alias::string,
        'litellm.project_alias',       c.metadata:user_api_key_project_alias::string,
        'litellm.request_route',       c.metadata:user_api_key_request_route::string,
        'litellm.requester_ip',        c.requester_ip_address,
        'litellm.user_agent',          substr(c.user_agent, 1, 250),
        'litellm.client_sdk',          c.client_sdk,
        'litellm.cache_hit',           string(c.cache_hit),
        'litellm.retries',             string(c.retries),
        'litellm.fallbacks',           string(c.fallbacks),
        'litellm.error_class',         IF(c.is_error, nullif(c.error_information:error_class::string, ''), NULL),
        'litellm.normalized_error',    IF(c.is_error, nullif(c.error_information:normalized_error::string, ''), NULL),
        'litellm.cost_source',         c.cost_source,
        'litellm.price_source',        c.p_source,
        'litellm.cost_usd',            string(c.total_cost),
        'litellm.list_cost_usd',       string(c.response_cost)),
      -- client-supplied request metadata (e.g. agent id / version) as litellm.req.<key>
      coalesce(map_from_entries(transform(map_entries(c.requester_md),
                 e -> struct(concat('litellm.req.', e.key), substr(e.value::string, 1, 250)))),
               CAST(map() AS MAP<STRING, STRING>))
    ), (k, v) -> v IS NOT NULL AND v <> '')                                         AS trace_metadata
  FROM c
),
tags AS (   -- repeated keys (e.g. two User-Agent tags): last one wins, as in LiteLLM's tag dict
  SELECT c.mlflow_trace_id, c.end_time, t.k, max_by(t.v, pos) AS v
  FROM c LATERAL VIEW posexplode(c.tag_pairs) x AS pos, t
  GROUP BY c.mlflow_trace_id, c.end_time, t.k
),
ann AS (
  SELECT mlflow_trace_id AS target_id, 'METADATA' AS annotation_type, 'metadata' AS name,
         parse_json(to_json(named_struct('request_preview', request_preview,
                                         'response_preview', response_preview,
                                         'trace_metadata', trace_metadata))) AS value,
         end_time AS ts
  FROM meta
  UNION ALL
  SELECT mlflow_trace_id, 'TAG', 'mlflow.traceName', CAST(span_name AS VARIANT), end_time FROM c
  UNION ALL
  SELECT mlflow_trace_id, 'TAG', k, CAST(v AS VARIANT), end_time FROM tags
)
SELECT
  -- deterministic UUID-shaped id from (trace, type, name)
  concat_ws('-', substr(h, 1, 8), substr(h, 9, 4), substr(h, 13, 4), substr(h, 17, 4), substr(h, 21, 12))
                                AS annotation_id,
  'TRACE'                       AS target_type,
  target_id, annotation_type, name, value,
  ''                            AS comment,
  CAST(NULL AS VARIANT)         AS metadata,
  ts                            AS created_at,
  'litellm-mapping'             AS created_by,
  ts                            AS updated_at,
  'litellm-mapping'             AS updated_by,
  CAST(NULL AS TIMESTAMP)       AS deleted_at,
  CAST(NULL AS STRING)          AS deleted_by,
  'insert'                      AS _change_type
FROM (SELECT *, md5(concat(target_id, ':', annotation_type, ':', name)) AS h FROM ann);
