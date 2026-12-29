-- Run with: npx supabase test db
-- Everything happens inside one transaction and is rolled back.
begin;
create extension if not exists pgtap with schema extensions;
set local search_path = public, extensions;
select plan(19);

insert into auth.users (id) values
  ('00000000-0000-0000-0000-00000000000a'),  -- acme support
  ('00000000-0000-0000-0000-00000000000b'),  -- globex, every group
  ('00000000-0000-0000-0000-00000000000c'),  -- acme, no groups
  ('00000000-0000-0000-0000-00000000000d');  -- signed in, no membership
insert into vault_rag.members values
  ('00000000-0000-0000-0000-00000000000a', 'acme',   '{support}'),
  ('00000000-0000-0000-0000-00000000000b', 'globex', '{support,hr,finance}'),
  ('00000000-0000-0000-0000-00000000000c', 'acme',   '{}');
insert into vault_rag.documents values
  ('t-acme-refunds',   'acme',   '{support}', 'Refunds'),
  ('t-acme-salaries',  'acme',   '{hr}',      'Salaries'),
  ('t-globex-refunds', 'globex', '{support}', 'Refunds');
insert into vault_rag.chunks
  select doc_id, 0, 'text of ' || doc_id, array_fill(1::real, array[768])::vector
  from vault_rag.documents where doc_id like 't-%';

create function pg_temp.login(id text) returns void language sql as $$
  select set_config('request.jwt.claims',
    case when id is null then '' else json_build_object('sub', '00000000-0000-0000-0000-00000000000' || id, 'role', 'authenticated')::text end, true),
    set_config('request.jwt.claim.sub', '', true);
$$;
create function pg_temp.found() returns text[] language sql as $$
  select coalesce(array_agg(doc_id order by doc_id), '{}')
  from public.search_documents(array_fill(1::real, array[768])::extensions.vector, 10)
  where doc_id like 't-%';
$$;

set local role authenticated;

select pg_temp.login('a');
select is(pg_temp.found(), '{t-acme-refunds}', 'acme support finds only its own refunds document');
select is((select count(*)::int from vault_rag.documents where doc_id like 't-%'), 1, 'same rule when reading documents directly');
select is((select count(*)::int from vault_rag.chunks where doc_id like 't-%'), 1, 'same rule when reading chunks directly');
select is((select count(*)::int from vault_rag.members), 1, 'a user sees only their own membership');
select throws_ok($$update vault_rag.members set groups = '{hr}'$$, '42501', null, 'a user cannot give themselves a group');
select throws_ok($$insert into vault_rag.documents values ('x','acme','{support}','x')$$, '42501', null, 'a user cannot add documents');
select throws_ok($$update vault_rag.documents set allowed_groups = '{support}'$$, '42501', null, 'a user cannot relabel documents');

select pg_temp.login('b');
select is(pg_temp.found(), '{t-globex-refunds}', 'every group at globex still finds nothing from acme');
select pg_temp.login('c');
select is(pg_temp.found(), '{}', 'right tenant, no groups: nothing');
select pg_temp.login('d');
select is(pg_temp.found(), '{}', 'signed in without a membership: nothing');
select pg_temp.login(null);
select is(pg_temp.found(), '{}', 'missing identity: nothing');

reset role;
update vault_rag.members set groups = '{}' where user_id = '00000000-0000-0000-0000-00000000000a';
set local role authenticated;
select pg_temp.login('a');
select is(pg_temp.found(), '{}', 'a revoked group stops working on the next query');

set local role anon;
select throws_ok($$select * from public.search_documents(null)$$, '42501', null, 'anonymous callers cannot search');
select throws_ok($$select * from vault_rag.documents$$, '42501', null, 'anonymous callers cannot read documents');

reset role;
select throws_ok($$insert into vault_rag.documents values ('x','acme','{}','x')$$, '23514', null, 'a document with no groups is refused');
select throws_ok($$insert into vault_rag.documents values ('x',' ','{support}','x')$$, '23514', null, 'a blank tenant is refused');
delete from vault_rag.documents where doc_id = 't-acme-refunds';
select is((select count(*)::int from vault_rag.chunks where doc_id = 't-acme-refunds'), 0, 'deleting a document deletes its chunks');
select is((select prosecdef from pg_proc where oid = 'public.search_documents(extensions.vector,int)'::regprocedure), false, 'search runs as the caller');

select is(has_function_privilege('anon', 'public.search_documents(extensions.vector,int)', 'execute'), false, 'anonymous callers have no right to run search');

select * from finish();
rollback;
