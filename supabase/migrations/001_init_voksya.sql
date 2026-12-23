-- VOKSYA Database Schema & Row Level Security (Supabase / PostgreSQL)

-- 1. Profiles
create table if not exists public.profiles (
  id uuid primary key references auth.users on delete cascade,
  full_name text not null,
  role text not null default 'siswa' check (role in ('pengajar', 'siswa')),
  caption_size text not null default 'M' check (caption_size in ('S', 'M', 'L')),
  created_at timestamptz not null default now()
);

-- 2. Classes
create table if not exists public.classes (
  id uuid primary key default gen_random_uuid(),
  teacher_id uuid not null references public.profiles(id) on delete cascade,
  title text not null,
  join_code text not null unique,
  created_at timestamptz not null default now()
);

-- 3. Class Members
create table if not exists public.class_members (
  class_id uuid references public.classes(id) on delete cascade,
  user_id uuid references public.profiles(id) on delete cascade,
  joined_at timestamptz not null default now(),
  primary key (class_id, user_id)
);

-- 4. Sessions
create table if not exists public.sessions (
  id uuid primary key default gen_random_uuid(),
  class_id uuid not null references public.classes(id) on delete cascade,
  scheduled_at timestamptz,
  started_at timestamptz default now(),
  ended_at timestamptz
);

-- 5. Vocabulary (BISINDO glosses)
create table if not exists public.vocabulary (
  id serial primary key,
  gloss text not null,
  region text not null,
  model_label int not null,
  model_version text not null,
  validated_by text,
  unique (model_version, model_label)
);

-- 6. Messages (speech, sign, typed)
create table if not exists public.messages (
  id bigint generated always as identity primary key,
  session_id uuid not null references public.sessions(id) on delete cascade,
  sender_id uuid not null references public.profiles(id) on delete cascade,
  source text not null check (source in ('speech', 'sign', 'typed')),
  content text not null,
  confidence real,
  latency_ms int,
  created_at timestamptz not null default now()
);

-- 7. Sign Attempts (evaluation metrics)
create table if not exists public.sign_attempts (
  id bigint generated always as identity primary key,
  session_id uuid references public.sessions(id) on delete cascade,
  user_id uuid references public.profiles(id) on delete cascade,
  predicted int,
  confidence real,
  action text check (action in ('sent', 'retried', 'edited')),
  inference_ms int,
  created_at timestamptz not null default now()
);

-- Auto-create profile when a new user signs up
create or replace function public.handle_new_user()
returns trigger as $$
begin
  insert into public.profiles (id, full_name, role)
  values (
    new.id,
    coalesce(new.raw_user_meta_data->>'full_name', split_part(new.email, '@', 1)),
    coalesce(new.raw_user_meta_data->>'role', 'siswa')
  );
  return new;
end;
$$ language plpgsql security definer;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute procedure public.handle_new_user();

-- ==================== ROW LEVEL SECURITY ====================
alter table public.profiles enable row level security;
alter table public.classes enable row level security;
alter table public.class_members enable row level security;
alter table public.sessions enable row level security;
alter table public.vocabulary enable row level security;
alter table public.messages enable row level security;
alter table public.sign_attempts enable row level security;

-- Profiles: users can read all profiles in their classes & update only their own name/caption_size (not role)
create policy "Profiles readable by authenticated users"
  on public.profiles for select to authenticated using (true);

create policy "Users can update own profile except role"
  on public.profiles for update to authenticated
  using (auth.uid() = id)
  with check (
    auth.uid() = id
    and role = (select role from public.profiles where id = auth.uid())
  );

-- Classes: members & teacher can view; only pengajar can create
create policy "Classes visible to members and teacher"
  on public.classes for select to authenticated
  using (
    teacher_id = auth.uid()
    or exists (
      select 1 from public.class_members cm
      where cm.class_id = id and cm.user_id = auth.uid()
    )
  );

create policy "Teachers can create classes"
  on public.classes for insert to authenticated
  with check (
    teacher_id = auth.uid()
    and exists (select 1 from public.profiles p where p.id = auth.uid() and p.role = 'pengajar')
  );

-- Class members
create policy "Members visible to class participants"
  on public.class_members for select to authenticated
  using (
    user_id = auth.uid()
    or exists (select 1 from public.classes c where c.id = class_id and c.teacher_id = auth.uid())
  );

create policy "Users can join classes as themselves"
  on public.class_members for insert to authenticated
  with check (user_id = auth.uid());

-- Sessions: readable by class members & teacher
create policy "Sessions visible to class members"
  on public.sessions for select to authenticated
  using (
    exists (
      select 1 from public.classes c
      where c.id = class_id
        and (c.teacher_id = auth.uid() or exists (
          select 1 from public.class_members cm where cm.class_id = c.id and cm.user_id = auth.uid()
        ))
    )
  );

-- Vocabulary: readable by all authenticated users
create policy "Vocabulary readable by authenticated"
  on public.vocabulary for select to authenticated using (true);

-- Messages: class members can read; sender can only insert as themselves
create policy "Messages readable by class members"
  on public.messages for select to authenticated
  using (
    exists (
      select 1 from public.sessions s
      join public.classes c on c.id = s.class_id
      where s.id = session_id
        and (c.teacher_id = auth.uid() or exists (
          select 1 from public.class_members cm where cm.class_id = c.id and cm.user_id = auth.uid()
        ))
    )
  );

create policy "Users can insert own messages"
  on public.messages for insert to authenticated
  with check (sender_id = auth.uid());

-- Sign attempts: users can insert & read their own evaluation attempts
create policy "Users manage own sign attempts"
  on public.sign_attempts for all to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());
