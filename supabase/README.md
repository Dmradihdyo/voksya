# Konfigurasi Supabase VOKSYA

Project aktif: **`voksya`** (`htdizkqbbmavyfawqxue`, region `ap-southeast-1`).

## 1. Skema & Migrasi Database
Urutan migrasi di `supabase/migrations/` (sudah diterapkan penuh di project produksi):
1. `001_init_voksya.sql` — 7 tabel utama (`profiles`, `classes`, `class_members`, `sessions`, `vocabulary`, `messages`, `sign_attempts`), trigger `handle_new_user`, dan Row-Level Security dasar.
2. `002_complete_voksya.sql` — Kolom `avatar_url` & `updated_at` pada `profiles`, 7 indeks *foreign key*, penguatan `handle_new_user` (`set search_path = ''`), kebijakan RLS lengkap untuk alur pembuatan/gabung kelas & sesi, serta *seed* 44 kosakata BISINDO Dual-Model (`26` abjad + `18` kata).

## 2. Kredensial Frontend (`UI/supabase-client.js`)
Menggunakan **Publishable Key** resmi Supabase (aman untuk kode publik/frontend; jangan pernah menaruh `service_role` / `secret` key di frontend):
```js
const SUPABASE_URL = "https://htdizkqbbmavyfawqxue.supabase.co";
const SUPABASE_PUBLISHABLE_KEY = "sb_publishable_YIPPoOBl6wejWWMDdNgmEg__NAO2zYl";
```

## 3. Pengaturan Hosting Produksi (Setelah Deploy Web)
1. **Authentication → URL Configuration**:
   - **Site URL**: `https://<domain-hosting-anda>`
   - **Redirect URLs**: tambahkan `https://<domain-hosting-anda>/**` (pertahankan `http://localhost:8080/**` untuk uji lokal).
2. **Authentication → Attack Protection / Passwords**:
   - Aktifkan **Leaked Password Protection** di Dashboard ([Panduan Keamanan Kata Sandi](https://supabase.com/docs/guides/auth/password-security#password-strength-and-leaked-password-protection)).
3. **Google Cloud Console (OAuth 2.0 Client `VOKSYA`)**:
   - Tambahkan `https://<domain-hosting-anda>` ke **Authorized JavaScript origins**, dan ubah status OAuth Consent Screen dari *Testing* ke **In Production** bila ingin dibuka untuk semua akun Google publik.
