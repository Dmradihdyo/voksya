# VOKSYA — Ruang Kelas Daring Inklusif (BISINDO Dual-Model AI & Speech-to-Text)

**VOKSYA** adalah aplikasi web ruang kelas daring ringan & responsif yang membantu komunikasi dua arah bagi penyandang **tunarungu dan tunawicara** maupun peserta umum. Baik **Pengajar** maupun **Siswa** memiliki akses penuh ke:
1. **Deteksi Bahasa Isyarat BISINDO ke Teks Real-Time** (*Dual-Model ONNX Runtime Web* + *MediaPipe HandLandmarker & PoseLandmarker* langsung di browser tanpa membebani server).
2. **Pengubah Suara ke Teks Real-Time** (*Web Speech API `id-ID`*).
3. **Autentikasi, Sinkronisasi Profil, Kelas, Pesan, & Realtime Broadcast/Presence** berbasis **Supabase**.

---

## Struktur Proyek

- `UI/` — Aplikasi web produksi (*Vanilla HTML, CSS, JS* — ringan di HP, tablet, dan laptop):
  - `index.html`, `styles.css`, `script.js`, `favicon.svg`
  - `sign-detector.js` — Inferensi Dual-Model BISINDO di browser + overlay pelacakan tangan (`L/R TRACK`) & jangkar tubuh (mata, mulut, bahu).
  - `supabase-client.js` — Klien Supabase Auth (Google OAuth, Login Email, Daftar Akun, Lupa Kata Sandi), sinkronisasi `profiles`, `classes`, `sessions`, `messages`, `sign_attempts`, dan Realtime.
  - `models/` — Model produksi ringan:
    - `bisindo_alpha.onnx` (`320.7 KB`, 26 abjad statis + `diam`, `p50 ~0.04 ms`) & `alpha_labels.json`
    - `bisindo_words.onnx` (`1.28 MB`, 18 kata dinamis + `diam`, `p50 ~0.55 ms`) & `word_labels.json`
- `ml/` — Pipeline pelatihan & pengujian kamera Python (`extract.py`, `hand_tracker.py`, `palm_features.py`, `collect_live.py`, `train_dual.py`, `test_gesture.py`).
- `supabase/migrations/` — Skema PostgreSQL, indeks, Row-Level Security (RLS), dan kamus kosakata BISINDO (`001_init_voksya.sql`, `002_complete_voksya.sql`).
- `vercel.json` & `netlify.toml` — Konfigurasi siap deploy statis satu klik dari root repositori.

---

## Menjalankan Secara Lokal

### 1. Aplikasi Web (`http://localhost:8080`)
```powershell
.\ml\.venv\Scripts\python.exe -m http.server 8080 --directory UI
```
Lalu buka `http://localhost:8080` di Google Chrome.

### 2. Uji Kamera Mandiri Python (Luar Web)
```powershell
.\ml\.venv\Scripts\python.exe ml\test_gesture.py
```

---

## Panduan Push ke GitHub & Hosting (Vercel / Netlify / Cloudflare Pages)

### 1. Push ke GitHub
File besar lokal (`ml/.venv/`, dataset mentah `.mp4`/foto, dan `.task`) sudah dikecualikan otomatis lewat `.gitignore`, sehingga ukuran repositori sangat ringan (~2 MB) dan siap di-push:
```powershell
git add .
git commit -m "Release VOKSYA web, Dual-Model BISINDO ONNX & Supabase integration"
git remote add origin https://github.com/<USERNAME>/<NAMA-REPO>.git
git push -u origin main
```

### 2. Deploy Hosting
- **Vercel**: Import repositori GitHub → langsung klik **Deploy** (`vercel.json` otomatis mengarahkan `outputDirectory` ke `UI/`).
- **Netlify**: Import repositori GitHub → langsung klik **Deploy** (`netlify.toml` otomatis mempublikasikan `UI/`).
- **Cloudflare Pages / GitHub Pages**: Set *Build output directory* ke `UI`.

### 3. Checklist Supabase Setelah Dapat Domain Hosting (Misal `https://voksya.vercel.app`)
Agar **Lanjutkan dengan Google (OAuth)** dan tautan **Reset Kata Sandi** berfungsi di domain produksi:
1. Buka **Supabase Dashboard → Authentication → URL Configuration**:
   - Ubah **Site URL** ke `https://<domain-hosting-anda>`
   - Tambahkan `https://<domain-hosting-anda>/**` ke daftar **Redirect URLs** (biarkan `http://localhost:8080/**` tetap ada untuk pengembangan lokal).
2. Buka **Google Cloud Console → APIs & Services → Credentials → OAuth 2.0 Client (`VOKSYA`)**:
   - Tambahkan `https://<domain-hosting-anda>` pada **Authorized JavaScript origins**.
   - Jika OAuth Consent Screen masih berstatus *Testing*, klik **Publish App** (atau tambahkan Gmail penguji di daftar *Test users*) agar juri/pengguna luar bisa login dengan Google.
