-- VaultRAG: documents, chunks and who may read them.
-- Mirrors can_read() in src/support_agent/vault/access.py: same tenant AND a shared group.
-- Tables live in "vault_rag", which the API does not expose. The only way in is search_documents().

create extension if not exists vector with schema extensions;

create schema vault_rag;

-- Names must be plain lowercase, so blanks, padding or capitals cannot make two groups
-- that look the same. Nested lists are refused too, because Postgres would match inside them.
-- Stricter than the Python rule on purpose: bad names fail on insert.
create function vault_rag.plain_names(names text[]) returns boolean
language sql immutable
set search_path = ''
as $$
  select coalesce(array_ndims(names), 1) = 1 and not exists (
    select 1 from unnest(names) as n where n is null or n !~ '^[a-z0-9][a-z0-9_-]*$'
  );
$$;

-- One row is one verified identity. Deleting or editing it takes effect on the next query.
create table vault_rag.members (
  user_id   uuid primary key references auth.users (id) on delete cascade,
  tenant_id text not null check (vault_rag.plain_names(array[tenant_id])),
  groups    text[] not null default '{}' check (vault_rag.plain_names(groups))
);

-- The access label is stored here and nowhere else, so it cannot drift from its chunks.
create table vault_rag.documents (
  doc_id         text primary key check (doc_id ~ '\S'),
  tenant_id      text not null check (vault_rag.plain_names(array[tenant_id])),
  allowed_groups text[] not null
    check (cardinality(allowed_groups) > 0 and vault_rag.plain_names(allowed_groups)),
  title          text not null check (title ~ '\S')
);

create table vault_rag.chunks (
  doc_id      text not null references vault_rag.documents (doc_id) on delete cascade,
  chunk_index int  not null check (chunk_index >= 0),
  content     text not null check (content ~ '\S'),
  embedding   extensions.vector(768) not null,
  primary key (doc_id, chunk_index)
);
-- No vector index yet: an exact search is fast at this size, and it cannot miss rows
-- the way an approximate index can when the access rule filters most of them out.

alter table vault_rag.members   enable row level security;
alter table vault_rag.documents enable row level security;
alter table vault_rag.chunks    enable row level security;

create policy "read own membership" on vault_rag.members
  for select to authenticated
  using (user_id = (select auth.uid()));

create policy "same tenant and a shared group" on vault_rag.documents
  for select to authenticated
  using (exists (
    select 1 from vault_rag.members m
    where m.user_id = (select auth.uid())
      and m.tenant_id = documents.tenant_id
      and m.groups && documents.allowed_groups
  ));

-- The inner query is filtered by the documents policy, so the rule is written only once.
create policy "readable document" on vault_rag.chunks
  for select to authenticated
  using (exists (select 1 from vault_rag.documents d where d.doc_id = chunks.doc_id));

revoke all on schema vault_rag from public;
grant usage on schema vault_rag to authenticated, service_role;
grant select on all tables in schema vault_rag to authenticated;
grant select, insert, update, delete on all tables in schema vault_rag to service_role;

-- Runs as the caller (security invoker), so the policies above always apply.
-- It takes no tenant or group argument: a caller, or a model, cannot ask for someone else's.
create function public.search_documents(
  query_embedding extensions.vector(768),
  match_count int default 4
)
returns table (doc_id text, title text, chunk_index int, content text, similarity float8)
language sql stable security invoker
set search_path = ''
as $$
  select c.doc_id, d.title, c.chunk_index, c.content,
         1 - (c.embedding operator(extensions.<=>) query_embedding)
  from vault_rag.chunks c
  join vault_rag.documents d using (doc_id)
  order by c.embedding operator(extensions.<=>) query_embedding, c.doc_id, c.chunk_index
  limit greatest(1, least(coalesce(match_count, 4), 10));
$$;

revoke execute on function public.search_documents(extensions.vector, int) from public, anon, service_role;
grant  execute on function public.search_documents(extensions.vector, int) to authenticated;
