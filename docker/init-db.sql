-- PostgreSQL + pgvector bootstrap with least-privilege runtime application role.
-- Executed automatically on first container startup via /docker-entrypoint-initdb.d/.

\getenv app_db_user APP_DB_USER
\getenv app_db_password APP_DB_PASSWORD
\getenv target_db POSTGRES_DB

CREATE EXTENSION IF NOT EXISTS vector;

-- Lock down default public schema permissions
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

-- Create least-privilege application role (no superuser, no createdb, no createrole)
SELECT set_config('app.init_user', COALESCE(NULLIF(:'app_db_user', ''), 'support_app'), false);
SELECT set_config('app.init_pass', COALESCE(NULLIF(:'app_db_password', ''), 'CHANGE_ME_APP_LOCAL_ONLY'), false);
SELECT set_config('app.init_db', COALESCE(NULLIF(:'target_db', ''), current_database()), false);

DO $$
DECLARE
    v_user text := current_setting('app.init_user');
    v_pass text := current_setting('app.init_pass');
    v_db   text := current_setting('app.init_db');
BEGIN
    EXECUTE format('REVOKE ALL ON DATABASE %I FROM PUBLIC', v_db);

    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = v_user) THEN
        EXECUTE format(
            'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION CONNECTION LIMIT 50 PASSWORD %L',
            v_user,
            v_pass
        );
    END IF;

    EXECUTE format('GRANT CONNECT ON DATABASE %I TO %I', v_db, v_user);
    EXECUTE format('GRANT USAGE ON SCHEMA public TO %I', v_user);
    EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO %I', v_user);
    EXECUTE format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO %I', v_user);
    EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO %I', v_user);
    EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO %I', v_user);
END
$$;
