-- VOKSYA Production Hardening, Indexes, RLS Completion & Dual-Model Vocabulary Seed

-- 1. Extend profiles with avatar_url and updated_at
alter table public.profiles add column if not exists avatar_url text not null default '';
alter table public.profiles add column if not exists updated_at timestamptz not null default now();

-- 2. Foreign key covering indexes
create index if not exists idx_class_members_user_id on public.class_members(user_id);
create index if not exists idx_classes_teacher_id on public.classes(teacher_id);
create index if not exists idx_messages_sender_id on public.messages(sender_id);
create index if not exists idx_messages_session_id on public.messages(session_id);
create index if not exists idx_sessions_class_id on public.sessions(class_id);
create index if not exists idx_sign_attempts_session_id on public.sign_attempts(session_id);
create index if not exists idx_sign_attempts_user_id on public.sign_attempts(user_id);

-- 3. Harden handle_new_user trigger function
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.profiles (id, full_name, role, avatar_url)
  values (
    new.id,
    coalesce(nullif(trim(new.raw_user_meta_data->>'full_name'), ''), split_part(new.email, '@', 1)),
    case
      when (new.raw_user_meta_data->>'role') in ('pengajar', 'siswa') then new.raw_user_meta_data->>'role'
      else 'siswa'
    end,
    coalesce(new.raw_user_meta_data->>'avatar_url', '')
  )
  on conflict (id) do nothing;
  return new;
end;
$$;

revoke execute on function public.handle_new_user() from public, anon, authenticated;

-- 4. Complete RLS policies for Profiles, Classes, Class Members, and Sessions
drop policy if exists "Users can insert own profile" on public.profiles;
create policy "Users can insert own profile"
  on public.profiles for insert to authenticated
  with check ((select auth.uid()) = id);

drop policy if exists "Users can update own profile except role" on public.profiles;
drop policy if exists "Users can update own profile" on public.profiles;
create policy "Users can update own profile"
  on public.profiles for update to authenticated
  using ((select auth.uid()) = id)
  with check (
    (select auth.uid()) = id
    and role in ('pengajar', 'siswa')
    and caption_size in ('S', 'M', 'L')
  );

drop policy if exists "Classes visible to members and teacher" on public.classes;
drop policy if exists "Classes readable by authenticated users" on public.classes;
create policy "Classes readable by authenticated users"
  on public.classes for select to authenticated
  using (true);

drop policy if exists "Teachers can create classes" on public.classes;
drop policy if exists "Authenticated users can create own classes" on public.classes;
create policy "Authenticated users can create own classes"
  on public.classes for insert to authenticated
  with check (teacher_id = (select auth.uid()));

drop policy if exists "Members visible to class participants" on public.class_members;
create policy "Members visible to class participants"
  on public.class_members for select to authenticated
  using (true);

drop policy if exists "Users can leave classes" on public.class_members;
create policy "Users can leave classes"
  on public.class_members for delete to authenticated
  using (user_id = (select auth.uid()));

drop policy if exists "Class participants can create sessions" on public.sessions;
create policy "Class participants can create sessions"
  on public.sessions for insert to authenticated
  with check (
    exists (
      select 1 from public.classes c
      where c.id = class_id
        and (
          c.teacher_id = (select auth.uid())
          or exists (
            select 1 from public.class_members cm
            where cm.class_id = c.id and cm.user_id = (select auth.uid())
          )
        )
    )
  );

drop policy if exists "Class participants can update sessions" on public.sessions;
create policy "Class participants can update sessions"
  on public.sessions for update to authenticated
  using (
    exists (
      select 1 from public.classes c
      where c.id = class_id
        and (
          c.teacher_id = (select auth.uid())
          or exists (
            select 1 from public.class_members cm
            where cm.class_id = c.id and cm.user_id = (select auth.uid())
          )
        )
    )
  )
  with check (
    exists (
      select 1 from public.classes c
      where c.id = class_id
        and (
          c.teacher_id = (select auth.uid())
          or exists (
            select 1 from public.class_members cm
            where cm.class_id = c.id and cm.user_id = (select auth.uid())
          )
        )
    )
  );

-- 5. Seed Dual-Model BISINDO vocabulary (26 alphabet + 18 words)
insert into public.vocabulary (gloss, region, model_label, model_version, validated_by)
values
  ('a','Nasional',0,'dual-alpha-v2','VOKSYA ML'), ('b','Nasional',1,'dual-alpha-v2','VOKSYA ML'),
  ('c','Nasional',2,'dual-alpha-v2','VOKSYA ML'), ('d','Nasional',3,'dual-alpha-v2','VOKSYA ML'),
  ('e','Nasional',4,'dual-alpha-v2','VOKSYA ML'), ('f','Nasional',5,'dual-alpha-v2','VOKSYA ML'),
  ('g','Nasional',6,'dual-alpha-v2','VOKSYA ML'), ('h','Nasional',7,'dual-alpha-v2','VOKSYA ML'),
  ('i','Nasional',8,'dual-alpha-v2','VOKSYA ML'), ('j','Nasional',9,'dual-alpha-v2','VOKSYA ML'),
  ('k','Nasional',10,'dual-alpha-v2','VOKSYA ML'), ('l','Nasional',11,'dual-alpha-v2','VOKSYA ML'),
  ('m','Nasional',12,'dual-alpha-v2','VOKSYA ML'), ('n','Nasional',13,'dual-alpha-v2','VOKSYA ML'),
  ('o','Nasional',14,'dual-alpha-v2','VOKSYA ML'), ('p','Nasional',15,'dual-alpha-v2','VOKSYA ML'),
  ('q','Nasional',16,'dual-alpha-v2','VOKSYA ML'), ('r','Nasional',17,'dual-alpha-v2','VOKSYA ML'),
  ('s','Nasional',18,'dual-alpha-v2','VOKSYA ML'), ('t','Nasional',19,'dual-alpha-v2','VOKSYA ML'),
  ('u','Nasional',20,'dual-alpha-v2','VOKSYA ML'), ('v','Nasional',21,'dual-alpha-v2','VOKSYA ML'),
  ('w','Nasional',22,'dual-alpha-v2','VOKSYA ML'), ('x','Nasional',23,'dual-alpha-v2','VOKSYA ML'),
  ('y','Nasional',24,'dual-alpha-v2','VOKSYA ML'), ('z','Nasional',25,'dual-alpha-v2','VOKSYA ML'),
  ('aku','Nasional',0,'dual-words-v2','VOKSYA ML'), ('kamu','Nasional',1,'dual-words-v2','VOKSYA ML'),
  ('dia','Nasional',2,'dual-words-v2','VOKSYA ML'), ('mulut','Nasional',3,'dual-words-v2','VOKSYA ML'),
  ('mata','Nasional',4,'dual-words-v2','VOKSYA ML'), ('ibu','Nasional',5,'dual-words-v2','VOKSYA ML'),
  ('bapak','Nasional',6,'dual-words-v2','VOKSYA ML'), ('makan','Nasional',7,'dual-words-v2','VOKSYA ML'),
  ('minum','Nasional',8,'dual-words-v2','VOKSYA ML'), ('membaca','Nasional',9,'dual-words-v2','VOKSYA ML'),
  ('menulis','Nasional',10,'dual-words-v2','VOKSYA ML'), ('belajar','Nasional',11,'dual-words-v2','VOKSYA ML'),
  ('takut','Nasional',12,'dual-words-v2','VOKSYA ML'), ('senang','Nasional',13,'dual-words-v2','VOKSYA ML'),
  ('sekolah','Nasional',14,'dual-words-v2','VOKSYA ML'), ('tinggi','Nasional',15,'dual-words-v2','VOKSYA ML'),
  ('pendek','Nasional',16,'dual-words-v2','VOKSYA ML'), ('kue','Nasional',17,'dual-words-v2','VOKSYA ML')
on conflict (model_version, model_label) do update
  set gloss = excluded.gloss,
      region = excluded.region,
      validated_by = excluded.validated_by;
