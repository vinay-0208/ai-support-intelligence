-- PostgreSQL + pgvector bootstrap with least-privilege runtime application role.
-- Executed automatically on first container startup via /docker-entrypoint-initdb.d/.

CREATE EXTENSION IF NOT EXISTS vector;

-- Lock down default public schema permissions
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON DATABASE support_intelligence FROM PUBLIC;

-- Create least-privilege application role (no superuser, no createdb, no createrole)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'support_app') THEN
        CREATE ROLE support_app WITH
            LOGIN
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOREPLICATION
            CONNECTION LIMIT 50
            PASSWORD 'CHANGE_ME_APP_LOCAL_ONLY';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE support_intelligence TO support_app;
GRANT USAGE ON SCHEMA public TO support_app;

-- Grant DML-only privileges on existing and future application tables/sequences
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO support_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO support_app;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO support_app;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO support_app;
