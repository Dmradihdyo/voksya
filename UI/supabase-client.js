// VOKSYA Production Supabase Client: Auth (Google OAuth, Login, Sign-Up, Reset Password),
// Profile DB Sync, Class/Session Persistence, Telemetry & Realtime Broadcast + Presence
const SUPABASE_URL = "https://htdizkqbbmavyfawqxue.supabase.co";
const SUPABASE_PUBLISHABLE_KEY = "sb_publishable_YIPPoOBl6wejWWMDdNgmEg__NAO2zYl";

window.VoksyaRealtime = (() => {
  let client = null;
  let channel = null;
  let activeSessionId = null;
  let activeClassId = null;
  let localPresenceKey = "";
  let currentPresenceMeta = null;

  function isConfigured() {
    return Boolean(SUPABASE_URL && SUPABASE_PUBLISHABLE_KEY && window.supabase);
  }

  function init() {
    if (!isConfigured()) return false;
    client = window.supabase.createClient(SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true
      }
    });
    return true;
  }

  function translateAuthError(err) {
    const raw = (err?.message || String(err || "")).trim();
    const low = raw.toLowerCase();
    if (!raw) return "Terjadi kendala autentikasi. Silakan coba lagi.";
    if (low.includes("invalid login credentials")) {
      return "Email atau kata sandi salah. Periksa kembali atau daftar akun baru.";
    }
    if (low.includes("email not confirmed")) {
      return "Email belum diverifikasi. Silakan buka kotak masuk Gmail Anda lalu klik tautan verifikasi.";
    }
    if (low.includes("user already registered") || low.includes("already been registered")) {
      return "Email ini sudah terdaftar. Silakan gunakan tab Masuk.";
    }
    if (low.includes("password should be at least")) {
      return "Kata sandi minimal 6 karakter.";
    }
    if (low.includes("rate limit") || low.includes("too many requests") || low.includes("over_email_send_rate_limit")) {
      return "Terlalu banyak percobaan dalam waktu singkat. Tunggu beberapa saat lalu coba lagi.";
    }
    if (low.includes("unable to validate email") || low.includes("invalid format")) {
      return "Format alamat email tidak valid.";
    }
    if (low.includes("failed to fetch") || low.includes("network")) {
      return "Gagal terhubung ke server autentikasi. Periksa koneksi internet Anda.";
    }
    return raw;
  }

  function currentRedirectUrl() {
    const url = new URL(window.location.href);
    url.hash = "";
    url.searchParams.delete("error");
    url.searchParams.delete("error_code");
    url.searchParams.delete("error_description");
    url.searchParams.delete("code");
    return url.toString();
  }

  async function getAuthSession() {
    if (!client) return null;
    const { data } = await client.auth.getSession();
    return data?.session || null;
  }

  function onAuthStateChange(callback) {
    if (!client) return;
    client.auth.onAuthStateChange((event, session) => {
      callback(session, event);
    });
  }

  async function signInWithGoogle() {
    if (!client) return { localFallback: true };
    return client.auth.signInWithOAuth({
      provider: "google",
      options: {
        redirectTo: currentRedirectUrl(),
        queryParams: { prompt: "select_account" }
      }
    });
  }

  async function signInWithPassword(email, password) {
    if (!client) return { localFallback: true };
    return client.auth.signInWithPassword({ email, password });
  }

  async function signUpWithEmail({ email, password, fullName, role = "siswa" }) {
    if (!client) return { localFallback: true };
    const cleanRole = role === "pengajar" ? "pengajar" : "siswa";
    const cleanName = (fullName || "").trim() || email.split("@")[0];
    return client.auth.signUp({
      email,
      password,
      options: {
        emailRedirectTo: currentRedirectUrl(),
        data: { full_name: cleanName, role: cleanRole }
      }
    });
  }

  async function resetPassword(email) {
    if (!client) return { error: { message: "Layanan autentikasi belum siap." } };
    return client.auth.resetPasswordForEmail(email, {
      redirectTo: currentRedirectUrl()
    });
  }

  async function updatePassword(newPassword) {
    if (!client) return { error: { message: "Layanan autentikasi belum siap." } };
    return client.auth.updateUser({ password: newPassword });
  }

  async function signOut() {
    await leaveSessionChannel();
    if (client) await client.auth.signOut();
  }

  // ==================== PROFILE SYNC (public.profiles) ====================
  async function syncProfile(user, fallback = {}) {
    if (!client || !user?.id) return null;
    try {
      const { data: existing, error: selErr } = await client
        .from("profiles")
        .select("id, full_name, role, caption_size, avatar_url")
        .eq("id", user.id)
        .maybeSingle();

      if (!selErr && existing) {
        return existing;
      }

      const meta = user.user_metadata || {};
      const payload = {
        id: user.id,
        full_name: fallback.displayName || meta.full_name || meta.name || user.email?.split("@")[0] || "Pengguna",
        role: ["pengajar", "siswa"].includes(fallback.role || meta.role) ? (fallback.role || meta.role) : "siswa",
        caption_size: ["S", "M", "L"].includes(fallback.captionSize) ? fallback.captionSize : "M",
        avatar_url: fallback.avatarUrl || meta.avatar_url || meta.picture || "",
        updated_at: new Date().toISOString()
      };
      const { data: created } = await client
        .from("profiles")
        .upsert(payload, { onConflict: "id" })
        .select("id, full_name, role, caption_size, avatar_url")
        .maybeSingle();
      return created || payload;
    } catch (err) {
      console.warn("Gagal sinkronisasi profil:", err);
      return null;
    }
  }

  async function updateProfile(patch) {
    if (!client) return null;
    const session = await getAuthSession();
    const userId = session?.user?.id;
    if (!userId) return null;
    const dbPatch = { updated_at: new Date().toISOString() };
    if (typeof patch.displayName === "string" && patch.displayName.trim()) {
      dbPatch.full_name = patch.displayName.trim();
    }
    if (patch.role === "pengajar" || patch.role === "siswa") {
      dbPatch.role = patch.role;
    }
    if (["S", "M", "L"].includes(patch.captionSize)) {
      dbPatch.caption_size = patch.captionSize;
    }
    if (typeof patch.avatarUrl === "string") {
      dbPatch.avatar_url = patch.avatarUrl;
    }
    try {
      const { data } = await client
        .from("profiles")
        .update(dbPatch)
        .eq("id", userId)
        .select("id, full_name, role, caption_size, avatar_url")
        .maybeSingle();
      return data;
    } catch (err) {
      console.warn("Gagal memperbarui profil di DB:", err);
      return null;
    }
  }

  // ==================== CLASS, SESSION, MESSAGES & TELEMETRY ====================
  async function enterClassSession(joinCode, title = "") {
    activeSessionId = null;
    activeClassId = null;
    if (!client || !joinCode) return null;
    const session = await getAuthSession();
    const user = session?.user;
    if (!user?.id) return null;

    try {
      await syncProfile(user);

      let { data: cls } = await client
        .from("classes")
        .select("id, teacher_id, title, join_code")
        .eq("join_code", joinCode)
        .maybeSingle();

      if (!cls) {
        const { data: createdCls } = await client
          .from("classes")
          .insert({
            teacher_id: user.id,
            title: title || `Kelas ${joinCode}`,
            join_code: joinCode
          })
          .select("id, teacher_id, title, join_code")
          .maybeSingle();
        cls = createdCls;
      }
      if (!cls?.id) return null;
      activeClassId = cls.id;

      await client
        .from("class_members")
        .upsert({ class_id: cls.id, user_id: user.id }, { onConflict: "class_id,user_id" });

      let { data: sess } = await client
        .from("sessions")
        .select("id, class_id, started_at")
        .eq("class_id", cls.id)
        .is("ended_at", null)
        .order("started_at", { ascending: false })
        .limit(1)
        .maybeSingle();

      if (!sess) {
        const { data: createdSess } = await client
          .from("sessions")
          .insert({ class_id: cls.id })
          .select("id, class_id, started_at")
          .maybeSingle();
        sess = createdSess;
      }
      if (!sess?.id) return { classRow: cls, sessionRow: null, messages: [] };
      activeSessionId = sess.id;

      const { data: msgs } = await client
        .from("messages")
        .select("id, source, content, created_at, sender_id, profiles(full_name)")
        .eq("session_id", sess.id)
        .eq("source", "typed")
        .order("created_at", { ascending: true })
        .limit(40);

      return { classRow: cls, sessionRow: sess, messages: msgs || [] };
    } catch (err) {
      console.warn("Gagal menyiapkan sesi kelas di DB:", err);
      return null;
    }
  }

  async function recordMessage({ source, content, confidence = null, latencyMs = null }) {
    if (!client || !activeSessionId || !content) return;
    const session = await getAuthSession();
    const userId = session?.user?.id;
    if (!userId) return;
    try {
      await client.from("messages").insert({
        session_id: activeSessionId,
        sender_id: userId,
        source,
        content: String(content).slice(0, 500),
        confidence,
        latency_ms: latencyMs
      });
    } catch {}
  }

  async function recordSignAttempt({ predicted, confidence, inferenceMs, action = "sent" }) {
    if (!client || typeof predicted !== "number" || predicted < 0) return;
    const session = await getAuthSession();
    const userId = session?.user?.id;
    if (!userId) return;
    try {
      await client.from("sign_attempts").insert({
        session_id: activeSessionId,
        user_id: userId,
        predicted,
        confidence,
        action,
        inference_ms: inferenceMs
      });
    } catch {}
  }

  // ==================== REALTIME BROADCAST, WEBRTC SIGNALING & PRESENCE ====================
  function joinSessionChannel(classCode, handlers = {}) {
    if (!client) return;
    leaveSessionChannel();
    localPresenceKey = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    currentPresenceMeta = handlers.selfMeta ? { ...handlers.selfMeta, key: localPresenceKey } : null;

    channel = client
      .channel(`voksya:session:${classCode}`, {
        config: {
          presence: { key: localPresenceKey },
          broadcast: { self: false }
        }
      })
      .on("broadcast", { event: "caption" }, ({ payload }) => handlers.onCaption?.(payload))
      .on("broadcast", { event: "chat" }, ({ payload }) => handlers.onChat?.(payload))
      .on("broadcast", { event: "webrtc" }, ({ payload }) => {
        if (!payload || payload.to !== localPresenceKey) return;
        handlers.onSignal?.(payload);
      })
      .on("presence", { event: "sync" }, () => {
        if (!channel) return;
        const state = channel.presenceState();
        const peers = [];
        for (const key of Object.keys(state)) {
          if (key === localPresenceKey) continue;
          const entry = state[key]?.[0];
          if (entry) peers.push({ ...entry, key });
        }
        handlers.onPresence?.(peers);
      })
      .subscribe(async (status) => {
        if (status === "SUBSCRIBED" && currentPresenceMeta) {
          try {
            await channel.track(currentPresenceMeta);
          } catch {}
        }
      });
  }

  function getPresenceKey() {
    return localPresenceKey;
  }

  async function updatePresence(patch = {}) {
    if (!channel || !currentPresenceMeta) return;
    currentPresenceMeta = { ...currentPresenceMeta, ...patch, key: localPresenceKey };
    try {
      await channel.track(currentPresenceMeta);
    } catch {}
  }

  function sendSignal(targetKey, data) {
    if (!channel || !targetKey || !localPresenceKey) return;
    channel.send({
      type: "broadcast",
      event: "webrtc",
      payload: { from: localPresenceKey, to: targetKey, ...data }
    });
  }

  function broadcastCaption(payload) {
    channel?.send({ type: "broadcast", event: "caption", payload });
  }

  function broadcastChat(payload) {
    channel?.send({ type: "broadcast", event: "chat", payload });
  }

  async function leaveSessionChannel() {
    activeSessionId = null;
    activeClassId = null;
    localPresenceKey = "";
    currentPresenceMeta = null;
    if (channel && client) {
      try {
        await channel.untrack();
      } catch {}
      await client.removeChannel(channel);
      channel = null;
    }
  }

  return {
    init,
    isConfigured,
    translateAuthError,
    getAuthSession,
    onAuthStateChange,
    signInWithGoogle,
    signInWithPassword,
    signUpWithEmail,
    resetPassword,
    updatePassword,
    signOut,
    syncProfile,
    updateProfile,
    enterClassSession,
    recordMessage,
    recordSignAttempt,
    joinSessionChannel,
    getPresenceKey,
    updatePresence,
    sendSignal,
    broadcastCaption,
    broadcastChat,
    leaveSessionChannel
  };
})();
