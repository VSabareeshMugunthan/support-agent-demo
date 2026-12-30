-- Demo users for the LOCAL database. "npx supabase db reset" runs this after the migrations.
-- They have no password or email, so nobody can sign in as them.
-- The ids match DEMO_USERS in src/support_agent/vault/ask.py.
insert into auth.users (id) values
  ('00000000-0000-4000-8000-000000000001'),
  ('00000000-0000-4000-8000-000000000002'),
  ('00000000-0000-4000-8000-000000000003');

insert into vault_rag.members (user_id, tenant_id, groups) values
  ('00000000-0000-4000-8000-000000000001', 'acme',   '{support}'),
  ('00000000-0000-4000-8000-000000000002', 'acme',   '{hr}'),
  ('00000000-0000-4000-8000-000000000003', 'globex', '{support}');
