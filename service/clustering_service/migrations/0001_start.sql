-- People. The admin has no password here: it is in APP_PASSWORD. `external_id` is for a sign-in service later.
CREATE TABLE users (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), name text NOT NULL CHECK (name <> ''), password_hash text,
  is_admin boolean NOT NULL DEFAULT false, external_id text UNIQUE, created_at timestamptz NOT NULL DEFAULT now());
CREATE UNIQUE INDEX users_name ON users (lower(name));
CREATE UNIQUE INDEX one_admin ON users (is_admin) WHERE is_admin;
CREATE TABLE sessions (
  token_hash bytea PRIMARY KEY, user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE, password_mark bytea NOT NULL,
  expires_at timestamptz NOT NULL);

-- Projects and who can use them.
CREATE TABLE projects (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), name text NOT NULL, domain text NOT NULL DEFAULT '',
  monthly_limit_usd numeric(10,2) NOT NULL DEFAULT 20 CHECK (monthly_limit_usd >= 0), import_key text UNIQUE,
  created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE project_members (
  project_id uuid REFERENCES projects ON DELETE CASCADE, user_id uuid REFERENCES users ON DELETE CASCADE,
  role text NOT NULL CHECK (role IN ('owner','editor','viewer')), created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (project_id, user_id));
CREATE INDEX ON project_members (user_id);
CREATE TABLE project_invites (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE,
  token_hash bytea UNIQUE NOT NULL, note text NOT NULL DEFAULT '', role text NOT NULL CHECK (role IN ('owner','editor','viewer')),
  invited_by uuid REFERENCES users ON DELETE CASCADE, created_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL, accepted_by uuid REFERENCES users ON DELETE CASCADE, accepted_at timestamptz);
CREATE INDEX ON project_invites (project_id);
CREATE TABLE api_keys (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE, name text NOT NULL,
  prefix text NOT NULL, key_hash bytea UNIQUE NOT NULL, role text NOT NULL CHECK (role IN ('editor','viewer')),
  created_by uuid REFERENCES users ON DELETE SET NULL, created_at timestamptz NOT NULL DEFAULT now(), last_used_at timestamptz,
  revoked_at timestamptz);
CREATE INDEX ON api_keys (project_id);

-- The raw texts.
CREATE TABLE datasets (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE, name text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (project_id, id));
CREATE TABLE items (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, project_id uuid NOT NULL, dataset_id uuid NOT NULL, external_id text NOT NULL,
  text text NOT NULL, metadata jsonb NOT NULL DEFAULT '{}',
  search tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
  UNIQUE (dataset_id, external_id), UNIQUE (project_id, id),
  FOREIGN KEY (project_id, dataset_id) REFERENCES datasets (project_id, id) ON DELETE CASCADE);
CREATE INDEX ON items USING gin (search);
CREATE INDEX ON items USING gin (metadata jsonb_path_ops);
CREATE TABLE notes (
  item_id bigint PRIMARY KEY REFERENCES items ON DELETE CASCADE, text text NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(), user_id uuid REFERENCES users ON DELETE SET NULL,
  api_key_id uuid REFERENCES api_keys ON DELETE SET NULL);

-- Runs. The table is also the queue: a worker holds a run until `lease_until`.
CREATE TABLE runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE, name text NOT NULL,
  config jsonb NOT NULL, item_ids bigint[] NOT NULL,
  entry_ids bigint[], -- only in an imported run: the ids of its texts in the old file, in the order of `item_ids`
  idempotency_key text, inputs_hash text,
  status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','done','failed','cancelled')),
  worker uuid, lease_until timestamptz, attempts int NOT NULL DEFAULT 0,
  steps jsonb NOT NULL DEFAULT '[]', examples jsonb NOT NULL DEFAULT '[]', error text, seconds real,
  limit_usd numeric(10,2) NOT NULL CHECK (limit_usd >= 0), cost_usd numeric(12,6) NOT NULL DEFAULT 0,
  created_by uuid REFERENCES users ON DELETE SET NULL, created_by_key uuid REFERENCES api_keys ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz,
  UNIQUE (project_id, idempotency_key));
CREATE INDEX ON runs (project_id, created_at DESC);
CREATE INDEX runs_queue ON runs (created_at) WHERE status IN ('queued','running');
-- `model_label` never changes. A person changes `label`, or merges a theme into another one.
CREATE TABLE themes (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, run_id uuid NOT NULL REFERENCES runs ON DELETE CASCADE,
  label text NOT NULL, model_label text NOT NULL, description text NOT NULL DEFAULT '', merged_into bigint,
  UNIQUE (run_id, id), FOREIGN KEY (run_id, merged_into) REFERENCES themes (run_id, id) ON DELETE CASCADE);
-- One row for each point (or each text, in a run with no split). A NULL theme is OTHER. `model_theme_id` never changes.
CREATE TABLE run_items (
  run_id uuid REFERENCES runs ON DELETE CASCADE, position int, item_id bigint NOT NULL REFERENCES items ON DELETE CASCADE,
  text text NOT NULL, kind text, quote text, model_theme_id bigint, theme_id bigint, fit real NOT NULL, dist jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (run_id, position),
  FOREIGN KEY (run_id, model_theme_id) REFERENCES themes (run_id, id) ON DELETE CASCADE,
  FOREIGN KEY (run_id, theme_id) REFERENCES themes (run_id, id) ON DELETE CASCADE);
CREATE INDEX ON run_items (run_id, theme_id);
CREATE INDEX ON run_items (item_id);

-- What was paid for, so that nothing is paid twice. `spend` stays when a run or a dataset goes: the monthly limit reads it.
CREATE TABLE llm_replies (
  project_id uuid REFERENCES projects ON DELETE CASCADE, key bytea, reply text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (project_id, key));
CREATE TABLE spend (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE,
  run_id uuid REFERENCES runs ON DELETE SET NULL, model text NOT NULL, input_tokens int NOT NULL, output_tokens int NOT NULL,
  cost_usd numeric(12,6) NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
CREATE INDEX ON spend (project_id, created_at);
CREATE TABLE embeddings (
  project_id uuid REFERENCES projects ON DELETE CASCADE, text_hash bytea, vector bytea NOT NULL, PRIMARY KEY (project_id, text_hash));

-- What happened, for the Activity list and for agents that poll. `data` holds ids, names and numbers, never a text.
CREATE TABLE events (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, project_id uuid NOT NULL REFERENCES projects ON DELETE CASCADE, kind text NOT NULL,
  user_id uuid REFERENCES users ON DELETE SET NULL, api_key_id uuid REFERENCES api_keys ON DELETE SET NULL,
  run_id uuid REFERENCES runs ON DELETE CASCADE, data jsonb NOT NULL DEFAULT '{}', created_at timestamptz NOT NULL DEFAULT now());
CREATE INDEX ON events (project_id, id);
