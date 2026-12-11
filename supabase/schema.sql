-- Paste into Supabase > SQL Editor > Run
create table if not exists tickets (
  id bigint generated always as identity primary key,
  customer_email text not null,
  subject text not null,
  status text not null default 'open',
  created_at timestamptz default now()
);

create table if not exists messages (
  id bigint generated always as identity primary key,
  session_id text not null,
  role text not null check (role in ('user','assistant')),
  content text not null,
  created_at timestamptz default now()
);

create index if not exists messages_session_idx on messages (session_id, created_at);

-- Lock tables from the public anon key. Backend uses the secret key (bypasses RLS).
-- Real per-user policies = Sat stretch goal.
alter table tickets  enable row level security;
alter table messages enable row level security;

-- quick check
insert into tickets (customer_email, subject) values ('demo@example.com', 'Seed ticket');
select * from tickets;
