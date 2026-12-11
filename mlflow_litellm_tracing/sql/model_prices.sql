-- Model prices as SCD Type 2, insert-only. Run by notebooks/00_setup.py.
--
-- After creating these, setup seeds the log from LiteLLM's price map and data/price_overrides.csv.
--
-- litellm_model_price_changes is an append-only log: to change a price, INSERT a row with a new
-- effective_from. Never UPDATE or DELETE (the table rejects both). litellm_model_prices_scd2 derives the
-- SCD2 validity window per (provider, model, source) with LEAD(), so traces can be priced AS OF
-- their start_time. Several sources can price the same model; the highest priority wins
-- (e.g. contract = 100 beats LiteLLM's public price map = 10).
--
-- Matching rules (applied in sql/mapping_views.sql):
--   provider = custom_llm_provider AND model = LiteLLM `model` without the "<provider>/" prefix
--   provider = '*'                 AND model = LiteLLM `model_group` (the name clients call)

CREATE TABLE IF NOT EXISTS ${catalog}.${schema}.litellm_model_price_changes (
  provider                            STRING    NOT NULL COMMENT 'LiteLLM custom_llm_provider, or * to match model_group',
  model                               STRING    NOT NULL COMMENT 'model without provider prefix, or the model_group when provider = *',
  input_cost_per_token                DOUBLE,
  output_cost_per_token               DOUBLE,
  cache_read_input_cost_per_token     DOUBLE    COMMENT 'NULL = charge cached reads at input_cost_per_token',
  cache_creation_input_cost_per_token DOUBLE    COMMENT 'NULL = charge cache writes at input_cost_per_token',
  currency                            STRING,
  source                              STRING    NOT NULL COMMENT 'e.g. contract, litellm',
  priority                            INT       NOT NULL COMMENT 'higher wins when sources overlap',
  effective_from                      TIMESTAMP NOT NULL,
  recorded_at                         TIMESTAMP NOT NULL,
  note                                STRING
)
COMMENT 'Append-only log of model price changes. Insert a new row to change a price.'
TBLPROPERTIES ('delta.appendOnly' = 'true');

CREATE OR REPLACE VIEW ${catalog}.${schema}.litellm_model_prices_scd2 AS
SELECT
  lower(provider) AS provider, lower(model) AS model,
  input_cost_per_token, output_cost_per_token,
  cache_read_input_cost_per_token, cache_creation_input_cost_per_token,
  currency, source, priority, note, recorded_at,
  effective_from                                                         AS valid_from,
  lead(effective_from) OVER (PARTITION BY lower(provider), lower(model), source
                             ORDER BY effective_from, recorded_at)       AS valid_to,
  valid_to IS NULL                                                       AS is_current
FROM ${catalog}.${schema}.litellm_model_price_changes;
