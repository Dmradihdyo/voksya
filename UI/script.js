const meetingCodeInput = document.getElementById("meetingCodeInput");
const joinBtn = document.getElementById("joinBtn");
const toastEl = document.getElementById("toast");

const loginView = document.getElementById("loginView");
const homeView = document.getElementById("homeView");
const meetingRoomView = document.getElementById("meetingRoomView");
const roomCodeLabel = document.getElementById("roomCodeLabel");

const SESSION_KEY = "voksya_session";
const CAPTION_SIZE_KEY = "voksya_caption_size";

function parseRoomCodeFromInput(raw) {
  const val = (raw || "").trim();
  if (!val) return "";
  try {
    if (val.includes("://") || val.includes("kelas=")) {
      const u = new URL(val.startsWith("http") ? val : `https://${val}`);
      const q = u.searchParams.get("kelas") || u.searchParams.get("room");
      if (q) return q.trim();
      const parts = u.pathname.split("/").filter(Boolean);
      const kIdx = parts.indexOf("kelas");
      if (kIdx >= 0 && parts[kIdx + 1]) return parts[kIdx + 1].trim();
      if (parts.length > 0) return parts[parts.length - 1].trim();
    }
  } catch {}
  return val.replace(/^\/+|\/+$/g, "");
}

function generateClassCode() {
  const chars = "abcdefghijkmnpqrstuvwxyz";
  const seg = (n) => Array.from({ length: n }, () => chars[Math.floor(Math.random() * chars.length)]).join("");
  return `${seg(3)}-${seg(4)}-${seg(3)}`;
}

function getPendingRoomFromUrl() {
  try {
    const u = new URL(window.location.href);
    const q = u.searchParams.get("kelas") || u.searchParams.get("room");
    if (q) return q.trim();
    const m = u.pathname.match(/\/kelas\/([a-z0-9-]+)/i);
    return m ? m[1] : "";
  } catch {
    return "";
  }
}

function getSession() {
  try {
    const raw = localStorage.getItem(SESSION_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function saveSession(session) {
  localStorage.setItem(SESSION_KEY, JSON.stringify(session));
}

function applyAvatarEl(el, initial, avatarUrl) {
  if (!el) return;
  if (avatarUrl) {
    el.style.backgroundImage = `url(${avatarUrl})`;
    el.textContent = "";
  } else {
    el.style.backgroundImage = "";
    el.textContent = initial;
  }
}

function applySessionUI(session) {
  if (!session) return;
  const initial = (session.displayName || session.email || "U").trim().charAt(0).toUpperCase();
  document.getElementById("profileGmailText").textContent = session.email;
  document.getElementById("profileNameText").textContent = session.displayName;
  document.getElementById("profileNameInput").value = session.displayName;

  applyAvatarEl(document.getElementById("dockAvatarCircle"), initial, session.avatarUrl);
  applyAvatarEl(document.getElementById("profileAvatarLg"), initial, session.avatarUrl);
  applyAvatarEl(document.querySelector(".room-mini-avatar"), initial, session.avatarUrl);
  applyAvatarEl(document.querySelector(".video-avatar-big"), initial, session.avatarUrl);
  applyAvatarEl(document.querySelector(".person-row .avatar-circle"), initial, session.avatarUrl);

  const tileLabelSpan = document.querySelector(".tile-bottom-label > span:nth-child(2)");
  if (tileLabelSpan) tileLabelSpan.textContent = session.displayName;
  const personNameEl = document.querySelector(".person-name");
  if (personNameEl) personNameEl.textContent = `${session.displayName} (Anda)`;
  const role = session.role || "pengajar";
  const personRoleEl = document.querySelector(".person-role");
  if (personRoleEl) personRoleEl.textContent = role === "siswa" ? "Siswa" : "Pengajar";
  document.querySelectorAll(".profile-role-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.role === role);
  });
}

// Initialize Supabase client before auth check
window.VoksyaRealtime?.init();

let authMode = "signin"; // "signin" | "signup"
let signupRole = "siswa";
let pendingRoomCode = getPendingRoomFromUrl();

const authFeedbackBox = document.getElementById("authFeedbackBox");
const authSignupFields = document.getElementById("authSignupFields");
const authForgotRow = document.getElementById("authForgotRow");
const authSubmitBtn = document.getElementById("authSubmitBtn");
const authCardTitle = document.getElementById("authCardTitle");
const manualLoginForm = document.getElementById("manualLoginForm");
const passwordRecoveryForm = document.getElementById("passwordRecoveryForm");
const googleAuthBtn = document.getElementById("googleAuthBtn");

function showAuthFeedback(msg, isSuccess = false) {
  if (!authFeedbackBox) return;
  if (!msg) {
    authFeedbackBox.hidden = true;
    authFeedbackBox.textContent = "";
    authFeedbackBox.classList.remove("is-success");
    return;
  }
  authFeedbackBox.textContent = msg;
  authFeedbackBox.classList.toggle("is-success", isSuccess);
  authFeedbackBox.hidden = false;
}

function setAuthMode(mode) {
  authMode = mode === "signup" ? "signup" : "signin";
  showAuthFeedback("");
  passwordRecoveryForm.hidden = true;
  manualLoginForm.hidden = false;
  googleAuthBtn.hidden = false;
  document.getElementById("authGoogleDivider").hidden = false;
  document.getElementById("authModeTabs").hidden = false;

  document.querySelectorAll(".auth-mode-tab").forEach((tab) => {
    const active = tab.dataset.authMode === authMode;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });

  const isSignup = authMode === "signup";
  authSignupFields.hidden = !isSignup;
  authForgotRow.hidden = isSignup;
  document.getElementById("loginNameInput").required = isSignup;
  document.getElementById("loginPasswordInput").autocomplete = isSignup ? "new-password" : "current-password";
  authSubmitBtn.textContent = isSignup ? "Daftar & Masuk" : "Masuk";
  if (authCardTitle) {
    authCardTitle.textContent = isSignup ? "Buat akun Voksya" : "Masuk untuk melanjutkan";
  }
}

document.querySelectorAll(".auth-mode-tab").forEach((tab) => {
  tab.addEventListener("click", () => setAuthMode(tab.dataset.authMode));
});

document.querySelectorAll(".auth-role-option").forEach((opt) => {
  opt.addEventListener("click", () => {
    signupRole = opt.dataset.signupRole === "pengajar" ? "pengajar" : "siswa";
    document.querySelectorAll(".auth-role-option").forEach((b) => {
      b.classList.toggle("active", b === opt);
    });
  });
});

function lockProtectedRoutes() {
  loginView.hidden = false;
  homeView.hidden = true;
  meetingRoomView.hidden = true;
}

function unlockProtectedRoutes(session) {
  applySessionUI(session);
  loginView.hidden = true;
  if (pendingRoomCode) {
    const codeToJoin = pendingRoomCode;
    pendingRoomCode = "";
    enterMeetingRoom(codeToJoin);
  } else if (meetingRoomView.hidden) {
    homeView.hidden = false;
  }
}

async function hydrateAuthenticatedUser(user, fallbackName = "", fallbackRole = "") {
  const existing = getSession();
  const profile = await window.VoksyaRealtime?.syncProfile(user, {
    displayName: fallbackName || existing?.displayName,
    role: fallbackRole || existing?.role,
    captionSize: localStorage.getItem(CAPTION_SIZE_KEY) || "M",
    avatarUrl: existing?.avatarUrl || ""
  });
  const synced = {
    id: user.id,
    email: user.email,
    displayName:
      profile?.full_name ||
      fallbackName ||
      existing?.displayName ||
      user.user_metadata?.full_name ||
      user.email.split("@")[0],
    role: profile?.role || fallbackRole || existing?.role || "siswa",
    avatarUrl: profile?.avatar_url || existing?.avatarUrl || user.user_metadata?.avatar_url || ""
  };
  if (profile?.caption_size && ["S", "M", "L"].includes(profile.caption_size)) {
    localStorage.setItem(CAPTION_SIZE_KEY, profile.caption_size);
    if (typeof applyCaptionSize === "function") applyCaptionSize(profile.caption_size);
  }
  saveSession(synced);
  unlockProtectedRoutes(synced);
  return synced;
}

function checkOAuthErrorInUrl() {
  try {
    const url = new URL(window.location.href);
    const errDesc =
      url.searchParams.get("error_description") ||
      new URLSearchParams(url.hash.replace(/^#/, "")).get("error_description");
    if (errDesc) {
      showAuthFeedback(decodeURIComponent(errDesc.replace(/\+/g, " ")));
      url.searchParams.delete("error");
      url.searchParams.delete("error_code");
      url.searchParams.delete("error_description");
      window.history.replaceState({}, document.title, url.pathname + url.search);
    }
  } catch {}
}

async function initAuth() {
  checkOAuthErrorInUrl();
  const sbSession = await window.VoksyaRealtime?.getAuthSession();
  if (sbSession?.user) {
    await hydrateAuthenticatedUser(sbSession.user);
  } else {
    localStorage.removeItem(SESSION_KEY);
    lockProtectedRoutes();
  }

  window.VoksyaRealtime?.onAuthStateChange(async (newSbSession, event) => {
    if (event === "PASSWORD_RECOVERY") {
      lockProtectedRoutes();
      manualLoginForm.hidden = true;
      googleAuthBtn.hidden = true;
      document.getElementById("authGoogleDivider").hidden = true;
      document.getElementById("authModeTabs").hidden = true;
      passwordRecoveryForm.hidden = false;
      if (authCardTitle) authCardTitle.textContent = "Atur kata sandi baru";
      showAuthFeedback("Silakan masukkan kata sandi baru untuk akun Anda.", true);
      return;
    }
    if (newSbSession?.user) {
      await hydrateAuthenticatedUser(newSbSession.user);
    } else if (event === "SIGNED_OUT") {
      localStorage.removeItem(SESSION_KEY);
      lockProtectedRoutes();
    }
  });
}

function completeLogin(email, displayName, role = "pengajar") {
  const cleanEmail = email.trim();
  const cleanName = (displayName || "").trim() || cleanEmail.split("@")[0];
  const session = { email: cleanEmail, displayName: cleanName, role, avatarUrl: "" };
  saveSession(session);
  unlockProtectedRoutes(session);
  showToast(`Selamat datang, ${cleanName}`);
}

googleAuthBtn.addEventListener("click", async () => {
  showAuthFeedback("");
  googleAuthBtn.disabled = true;
  try {
    const res = await window.VoksyaRealtime?.signInWithGoogle();
    if (res?.localFallback) {
      completeLogin("damar.adi@gmail.com", "damar adi");
    } else if (res?.error) {
      showAuthFeedback(window.VoksyaRealtime?.translateAuthError(res.error));
    }
  } finally {
    googleAuthBtn.disabled = false;
  }
});

manualLoginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  showAuthFeedback("");
  const email = document.getElementById("loginGmailInput").value.trim();
  const name = document.getElementById("loginNameInput").value.trim();
  const password = document.getElementById("loginPasswordInput").value;
  if (!email) return;
  if (password.length < 6) {
    showAuthFeedback("Kata sandi minimal 6 karakter.");
    return;
  }

  const prevLabel = authSubmitBtn.textContent;
  authSubmitBtn.disabled = true;
  authSubmitBtn.textContent = "Memproses…";

  try {
    if (authMode === "signup") {
      const res = await window.VoksyaRealtime?.signUpWithEmail({
        email,
        password,
        fullName: name,
        role: signupRole
      });
      if (res?.localFallback) {
        completeLogin(email, name, signupRole);
        return;
      }
      if (res?.error) {
        showAuthFeedback(window.VoksyaRealtime?.translateAuthError(res.error));
        return;
      }
      if (res?.data?.user && Array.isArray(res.data.user.identities) && res.data.user.identities.length === 0) {
        showAuthFeedback("Email ini sudah terdaftar. Silakan pindah ke tab Masuk.");
        return;
      }
      if (res?.data?.session) {
        const synced = await hydrateAuthenticatedUser(res.data.user, name, signupRole);
        showToast(`Selamat datang, ${synced.displayName}`);
      } else {
        setAuthMode("signin");
        showAuthFeedback(
          "Pendaftaran berhasil! Cek kotak masuk email Anda untuk klik tautan verifikasi, lalu masuk di sini.",
          true
        );
      }
    } else {
      const res = await window.VoksyaRealtime?.signInWithPassword(email, password);
      if (res?.localFallback) {
        completeLogin(email, name);
        return;
      }
      if (res?.error) {
        showAuthFeedback(window.VoksyaRealtime?.translateAuthError(res.error));
        return;
      }
      if (res?.data?.session) {
        const synced = await hydrateAuthenticatedUser(res.data.user);
        showToast(`Selamat datang kembali, ${synced.displayName}`);
      }
    }
  } finally {
    authSubmitBtn.disabled = false;
    authSubmitBtn.textContent = authMode === "signup" ? "Daftar & Masuk" : prevLabel;
  }
});

document.getElementById("forgotPwdBtn").addEventListener("click", async () => {
  const email = document.getElementById("loginGmailInput").value.trim();
  if (!email) {
    showAuthFeedback("Masukkan alamat email Anda terlebih dahulu, lalu klik Lupa kata sandi.");
    document.getElementById("loginGmailInput").focus();
    return;
  }
  const res = await window.VoksyaRealtime?.resetPassword(email);
  if (res?.error) {
    showAuthFeedback(window.VoksyaRealtime?.translateAuthError(res.error));
  } else {
    showAuthFeedback(`Tautan pengaturan ulang kata sandi telah dikirim ke ${email}.`, true);
  }
});

passwordRecoveryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const newPwd = document.getElementById("recoveryNewPwdInput").value;
  if (newPwd.length < 6) {
    showAuthFeedback("Kata sandi baru minimal 6 karakter.");
    return;
  }
  const btn = document.getElementById("recoverySubmitBtn");
  btn.disabled = true;
  try {
    const res = await window.VoksyaRealtime?.updatePassword(newPwd);
    if (res?.error) {
      showAuthFeedback(window.VoksyaRealtime?.translateAuthError(res.error));
    } else {
      setAuthMode("signin");
      showToast("Kata sandi berhasil diperbarui");
    }
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("toggleLoginPwdBtn").addEventListener("click", () => {
  const pwdInput = document.getElementById("loginPasswordInput");
  const isPwd = pwdInput.type === "password";
  pwdInput.type = isPwd ? "text" : "password";
  document.querySelector("#toggleLoginPwdBtn .material-symbols-outlined").textContent = isPwd
    ? "visibility_off"
    : "visibility";
});

initAuth();

let toastTimer = null;

function showToast(message) {
  toastEl.textContent = message;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.hidden = true;
  }, 2600);
}

// ==================== REAL CAMERA (getUserMedia) ====================
const camVideoEl = document.getElementById("camVideo");
let camStream = null;
let livePeers = [];
const peerConnections = new Map(); // peerKey -> { pc, stream, iceQueue, makingOffer }
const PEER_COLORS = ["#00832d", "#b3261e", "#6750a4", "#0b57d0", "#039be5", "#e67c73", "#8e24aa"];
const RTC_CONFIG = {
  iceServers: [
    { urls: ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"] }
  ]
};

async function startCamera() {
  if (camStream && camStream.getVideoTracks().some((t) => t.readyState === "live")) {
    camStream.getVideoTracks().forEach((t) => {
      t.enabled = !camOff;
    });
    if (camVideoEl) camVideoEl.srcObject = camStream;
    videoAvatarFallback.hidden = Boolean(!camOff);
    return;
  }
  try {
    let newStream = null;
    try {
      newStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 } },
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      });
    } catch {
      newStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 } }
      });
    }
    if (camStream) {
      camStream.getTracks().forEach((t) => t.stop());
    }
    camStream = newStream;
    camStream.getAudioTracks().forEach((t) => {
      t.enabled = !micMuted;
    });
    camStream.getVideoTracks().forEach((t) => {
      t.enabled = !camOff;
    });
    if (camVideoEl) camVideoEl.srcObject = camStream;
    videoAvatarFallback.hidden = Boolean(!camOff);
    syncLocalTracksToPeers();
  } catch {
    videoAvatarFallback.hidden = false;
    showToast("Kamera tidak bisa diakses. Periksa izin browser atau HTTPS.");
  }
}

function setVideoEnabled(enabled) {
  if (camStream) {
    camStream.getVideoTracks().forEach((t) => {
      t.enabled = enabled;
    });
  }
  videoAvatarFallback.hidden = enabled && Boolean(camStream);
}

function stopCamera() {
  camStream?.getTracks().forEach((t) => t.stop());
  camStream = null;
  if (camVideoEl) camVideoEl.srcObject = null;
}

function buildClassUrl(code) {
  if (location.protocol === "file:") return `https://voksya.app/?kelas=${code}`;
  return `${location.origin}${location.pathname}?kelas=${code}`;
}

// ==================== WEBRTC PEER-TO-PEER MESH (REAL PARTICIPANTS) ====================
function attachTracksToPc(pc) {
  if (!camStream) return;
  const senders = pc.getSenders();
  for (const track of camStream.getTracks()) {
    const existing = senders.find((s) => s.track && s.track.kind === track.kind);
    if (existing) {
      existing.replaceTrack(track).catch(() => {});
    } else {
      pc.addTrack(track, camStream);
    }
  }
}

function syncLocalTracksToPeers() {
  for (const entry of peerConnections.values()) {
    attachTracksToPc(entry.pc);
  }
}

function getOrCreatePeerEntry(peerKey) {
  if (peerConnections.has(peerKey)) return peerConnections.get(peerKey);

  const pc = new RTCPeerConnection(RTC_CONFIG);
  const remoteStream = new MediaStream();
  const entry = { pc, stream: remoteStream, iceQueue: [], makingOffer: false };
  peerConnections.set(peerKey, entry);

  attachTracksToPc(pc);

  pc.onicecandidate = (e) => {
    if (e.candidate) {
      window.VoksyaRealtime?.sendSignal(peerKey, { type: "ice", candidate: e.candidate });
    }
  };

  pc.ontrack = (e) => {
    const tracks = e.streams?.[0]?.getTracks() || [e.track];
    tracks.forEach((t) => {
      if (!remoteStream.getTracks().some((rt) => rt.id === t.id)) {
        remoteStream.addTrack(t);
      }
    });
    bindRemoteStreamToTile(peerKey, remoteStream);
  };

  pc.onnegotiationneeded = async () => {
    const myKey = window.VoksyaRealtime?.getPresenceKey() || "";
    if (!myKey || myKey > peerKey || entry.makingOffer) return;
    try {
      entry.makingOffer = true;
      const offer = await pc.createOffer();
      if (pc.signalingState !== "stable") return;
      await pc.setLocalDescription(offer);
      window.VoksyaRealtime?.sendSignal(peerKey, { type: "sdp", sdp: pc.localDescription });
    } catch {} finally {
      entry.makingOffer = false;
    }
  };

  return entry;
}

async function initiateOfferIfLeader(peerKey) {
  const myKey = window.VoksyaRealtime?.getPresenceKey() || "";
  if (!myKey || myKey === peerKey) return;
  const entry = getOrCreatePeerEntry(peerKey);
  if (myKey < peerKey && entry.pc.signalingState === "stable" && !entry.pc.localDescription) {
    try {
      entry.makingOffer = true;
      const offer = await entry.pc.createOffer({ offerToReceiveAudio: true, offerToReceiveVideo: true });
      await entry.pc.setLocalDescription(offer);
      window.VoksyaRealtime?.sendSignal(peerKey, { type: "sdp", sdp: entry.pc.localDescription });
    } catch {} finally {
      entry.makingOffer = false;
    }
  }
}

async function handleWebRtcSignal(payload) {
  const peerKey = payload.from;
  if (!peerKey) return;
  const entry = getOrCreatePeerEntry(peerKey);
  const { pc } = entry;
  const myKey = window.VoksyaRealtime?.getPresenceKey() || "";
  const polite = myKey > peerKey;

  try {
    if (payload.type === "sdp" && payload.sdp) {
      const desc = new RTCSessionDescription(payload.sdp);
      const offerCollision = desc.type === "offer" && (entry.makingOffer || pc.signalingState !== "stable");
      if (offerCollision && !polite) return;

      await pc.setRemoteDescription(desc);
      while (entry.iceQueue.length > 0) {
        const cand = entry.iceQueue.shift();
        await pc.addIceCandidate(new RTCIceCandidate(cand)).catch(() => {});
      }

      if (desc.type === "offer") {
        attachTracksToPc(pc);
        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        window.VoksyaRealtime?.sendSignal(peerKey, { type: "sdp", sdp: pc.localDescription });
      }
    } else if (payload.type === "ice" && payload.candidate) {
      if (pc.remoteDescription && pc.remoteDescription.type) {
        await pc.addIceCandidate(new RTCIceCandidate(payload.candidate)).catch(() => {});
      } else {
        entry.iceQueue.push(payload.candidate);
      }
    }
  } catch (err) {
    console.warn("WebRTC signal warning:", err);
  }
}

function closeAllPeerConnections() {
  for (const entry of peerConnections.values()) {
    try {
      entry.pc.close();
    } catch {}
  }
  peerConnections.clear();
}

function bindRemoteStreamToTile(peerKey, stream) {
  const tile = videoGrid.querySelector(`.guest-tile[data-peer-key="${CSS.escape(peerKey)}"]`);
  if (!tile) return;
  const vid = tile.querySelector("video.peer-video");
  if (vid && vid.srcObject !== stream) {
    vid.srcObject = stream;
    vid.play?.().catch(() => {});
  }
  const peerMeta = livePeers.find((p) => p.key === peerKey);
  const hasVideo = stream.getVideoTracks().length > 0 && !peerMeta?.camOff;
  const fallback = tile.querySelector(".video-avatar-fallback");
  if (fallback) fallback.hidden = hasVideo;
}

function renderChatItem(sender, text) {
  const msg = document.createElement("div");
  msg.className = "chat-msg";
  msg.innerHTML = `<div class="chat-msg-meta"></div><div></div>`;
  msg.firstElementChild.textContent = sender || "Peserta";
  msg.lastElementChild.textContent = text;
  const box = document.getElementById("chatMessages");
  box.appendChild(msg);
  box.scrollTop = box.scrollHeight;
}

// ==================== ENTER / LEAVE CLASSROOM ====================
async function enterMeetingRoom(rawCode = "") {
  const session = getSession();
  if (!session) {
    pendingRoomCode = parseRoomCodeFromInput(rawCode) || generateClassCode();
    lockProtectedRoutes();
    showToast("Silakan masuk terlebih dahulu");
    return;
  }
  const code = parseRoomCodeFromInput(rawCode) || generateClassCode();
  roomCodeLabel.textContent = code;
  document.getElementById("detailsRoomLink").textContent = buildClassUrl(code);
  document.getElementById("chatMessages").innerHTML = "";
  livePeers = [];
  syncParticipantGrid();

  homeView.hidden = true;
  meetingRoomView.hidden = false;
  closeAllPopovers();
  if (!camOff) await startCamera();
  // Preload model MediaPipe + ONNX di background agar tombol Bahasa Isyarat instan tanpa delay
  window.VoksyaSignDetector?.preload?.();

  try {
    const u = new URL(window.location.href);
    u.searchParams.set("kelas", code);
    window.history.replaceState({}, document.title, u.pathname + u.search);
  } catch {}

  window.VoksyaRealtime?.joinSessionChannel(code, {
    selfMeta: {
      name: session.displayName || "Peserta",
      role: session.role || "siswa",
      email: session.email || "",
      avatarUrl: session.avatarUrl || "",
      micMuted,
      camOff,
      handRaised: !handRaisedBadge.hidden
    },
    onCaption: (payload) => {
      if (!payload?.text) return;
      liveCaptionsBar.hidden = false;
      const baseName = payload.speaker || "Peserta";
      captionSpeakerEl.textContent = payload.source === "sign" ? `${baseName} (Isyarat):` : `${baseName}:`;
      captionTextEl.textContent = payload.text;
    },
    onChat: (payload) => {
      if (!payload?.text) return;
      renderChatItem(payload.sender, payload.text);
    },
    onSignal: (payload) => {
      handleWebRtcSignal(payload);
    },
    onPresence: (peers) => {
      livePeers = peers;
      const activeKeys = new Set(peers.map((p) => p.key));
      for (const [key, entry] of peerConnections.entries()) {
        if (!activeKeys.has(key)) {
          try {
            entry.pc.close();
          } catch {}
          peerConnections.delete(key);
        }
      }
      syncParticipantGrid();
      for (const p of peers) {
        if (p.key) initiateOfferIfLeader(p.key);
      }
    }
  });

  const dbState = await window.VoksyaRealtime?.enterClassSession(code, `Kelas ${code}`);
  if (dbState?.messages?.length) {
    document.getElementById("chatMessages").innerHTML = "";
    for (const m of dbState.messages) {
      const sender = m.profiles?.full_name || "Peserta";
      renderChatItem(sender, m.content);
    }
  }
}

function leaveMeetingRoom() {
  stopLiveSubtitles();
  stopSignDetection();
  closeAllPeerConnections();
  stopCamera();
  window.VoksyaRealtime?.leaveSessionChannel();
  livePeers = [];
  syncParticipantGrid();
  setPresentationMode(false);
  meetingRoomView.hidden = true;
  homeView.hidden = false;
  try {
    const u = new URL(window.location.href);
    u.searchParams.delete("kelas");
    u.searchParams.delete("room");
    window.history.replaceState({}, document.title, u.pathname + u.search);
  } catch {}
  showToast("Anda telah meninggalkan kelas");
}

// Enable/disable "Gabung" button based on input
meetingCodeInput.addEventListener("input", () => {
  joinBtn.disabled = meetingCodeInput.value.trim().length === 0;
});

joinBtn.addEventListener("click", () => {
  const code = meetingCodeInput.value.trim();
  if (code) enterMeetingRoom(code);
});

meetingCodeInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && meetingCodeInput.value.trim()) {
    enterMeetingRoom(meetingCodeInput.value.trim());
  }
});

// ==================== DROPDOWNS & POPOVERS ====================
const dropdownPairs = [
  { btn: document.getElementById("headerNewBtn"), menu: document.getElementById("headerNewMenu") },
  { btn: document.getElementById("heroNewBtn"), menu: document.getElementById("heroNewMenu") },
  { btn: document.getElementById("dockJoinBtn"), menu: document.getElementById("joinPopover") },
  { btn: document.getElementById("accountBtn"), menu: document.getElementById("accountPopover") },
  { btn: document.getElementById("roomMoreBtn"), menu: document.getElementById("roomMoreMenu") },
  { btn: document.getElementById("audioMenuBtn"), menu: document.getElementById("audioQuickMenu") },
  { btn: document.getElementById("videoMenuBtn"), menu: document.getElementById("videoQuickMenu") }
];

function closeAllPopovers(except = null) {
  dropdownPairs.forEach(({ btn, menu }) => {
    if (menu && menu !== except) {
      menu.hidden = true;
      btn.setAttribute("aria-expanded", "false");
    }
  });
  const calPopover = document.getElementById("calendarPopover");
  if (calPopover !== except) {
    calPopover.hidden = true;
    document.getElementById("calendarToggleBtn").setAttribute("aria-expanded", "false");
  }
  const reactPopover = document.getElementById("reactionsPopover");
  if (reactPopover !== except) {
    reactPopover.hidden = true;
  }
}

dropdownPairs.forEach(({ btn, menu }) => {
  if (!btn || !menu) return;
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpening = menu.hidden;
    closeAllPopovers(isOpening ? menu : null);
    menu.hidden = !isOpening;
    btn.setAttribute("aria-expanded", String(isOpening));
    if (isOpening && menu.id === "joinPopover") {
      setTimeout(() => meetingCodeInput.focus(), 0);
    }
  });
});

document.getElementById("joinPopover").addEventListener("click", (e) => {
  e.stopPropagation();
});

// "Baru" menu actions
document.querySelectorAll("[data-action='create-later']").forEach((btn) => {
  btn.addEventListener("click", () => {
    closeAllPopovers();
    const code = generateClassCode();
    document.getElementById("generatedMeetLink").textContent = buildClassUrl(code);
    document.getElementById("linkModalBackdrop").hidden = false;
  });
});

document.querySelectorAll("[data-action='start-instant']").forEach((btn) => {
  btn.addEventListener("click", () => {
    enterMeetingRoom(generateClassCode());
  });
});

const scheduleModalBackdrop = document.getElementById("scheduleModalBackdrop");
document.querySelectorAll("[data-action='schedule']").forEach((btn) => {
  btn.addEventListener("click", () => {
    closeAllPopovers();
    scheduleModalBackdrop.hidden = false;
  });
});

document.getElementById("closeScheduleModalBtn").addEventListener("click", () => {
  scheduleModalBackdrop.hidden = true;
});
scheduleModalBackdrop.addEventListener("click", (e) => {
  if (e.target === scheduleModalBackdrop) scheduleModalBackdrop.hidden = true;
});

document.getElementById("scheduleForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const title = document.getElementById("scheduleTitleInput").value.trim();
  const time = document.getElementById("scheduleTimeInput").value;
  if (!title) return;

  const list = document.getElementById("scheduledMeetingsList");
  const card = document.createElement("div");
  card.className = "scheduled-card";
  card.innerHTML = `
    <div>
      <div class="scheduled-title"></div>
      <div class="scheduled-time"></div>
    </div>
    <button class="scheduled-join-btn">Gabung</button>
  `;
  card.querySelector(".scheduled-title").textContent = title;
  card.querySelector(".scheduled-time").textContent = `Hari ini • ${time}`;
  card.querySelector(".scheduled-join-btn").addEventListener("click", () => {
    enterMeetingRoom("jad-wal-baru");
  });
  list.appendChild(card);
  list.hidden = false;
  document.getElementById("emptyHero").hidden = true;
  scheduleModalBackdrop.hidden = true;
  document.getElementById("scheduleTitleInput").value = "";
  showToast(`Rapat "${title}" dijadwalkan pukul ${time}`);
});

// ==================== LINK MODAL ("Berikut info akses Anda") ====================
const linkModalBackdrop = document.getElementById("linkModalBackdrop");
document.getElementById("closeLinkModalBtn").addEventListener("click", () => {
  linkModalBackdrop.hidden = true;
});
linkModalBackdrop.addEventListener("click", (e) => {
  if (e.target === linkModalBackdrop) linkModalBackdrop.hidden = true;
});
document.getElementById("copyMeetLinkBtn").addEventListener("click", () => {
  const link = document.getElementById("generatedMeetLink").textContent;
  navigator.clipboard?.writeText(link).catch(() => {});
  showToast("Link rapat disalin");
});

// ==================== SETTINGS MODAL ("Setelan") ====================
const settingsModalBackdrop = document.getElementById("settingsModalBackdrop");
const settingsTabs = document.querySelectorAll(".settings-tab");
const settingsPanels = document.querySelectorAll(".settings-panel");

function openSettingsModal(initialTab = "audio") {
  closeAllPopovers();
  settingsModalBackdrop.hidden = false;
  const tabBtn = document.querySelector(`.settings-tab[data-settings-tab="${initialTab}"]`);
  if (tabBtn) tabBtn.click();
}

document.getElementById("settingsBtn").addEventListener("click", () => openSettingsModal("audio"));
document.getElementById("roomOpenSettingsItem").addEventListener("click", () => openSettingsModal("audio"));
document.getElementById("quickAudioMoreSettings").addEventListener("click", () => openSettingsModal("audio"));
document.getElementById("quickVideoMoreSettings").addEventListener("click", () => openSettingsModal("video"));
document.getElementById("closeSettingsBtn").addEventListener("click", () => {
  settingsModalBackdrop.hidden = true;
});
settingsModalBackdrop.addEventListener("click", (e) => {
  if (e.target === settingsModalBackdrop) settingsModalBackdrop.hidden = true;
});

settingsTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    settingsTabs.forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");

    const targetId = `settingsTab-${tab.dataset.settingsTab}`;
    settingsPanels.forEach((panel) => {
      panel.hidden = panel.id !== targetId;
    });
  });
});

document.getElementById("testSpeakerBtn").addEventListener("click", () => {
  showToast("Memutar nada uji pengeras suara...");
});

document.getElementById("callControlsExpandBtn").addEventListener("click", () => {
  const extra = document.getElementById("callControlsExtra");
  extra.hidden = !extra.hidden;
});

// ==================== WEEK STRIP & MINI CALENDAR ====================
const dayPills = document.querySelectorAll(".day-pill");
const currentDateTitle = document.getElementById("currentDateTitle");
const heroTitle = document.getElementById("heroTitle");

dayPills.forEach((pill) => {
  pill.addEventListener("click", () => {
    dayPills.forEach((p) => {
      p.classList.remove("active");
      p.setAttribute("aria-pressed", "false");
    });
    pill.classList.add("active");
    pill.setAttribute("aria-pressed", "true");
    const label = pill.dataset.label;
    currentDateTitle.textContent = label;
    heroTitle.textContent =
      label === "Sab, 5 Des"
        ? "Tidak ada rapat yang dijadwalkan untuk hari ini"
        : `Tidak ada rapat yang dijadwalkan untuk ${label}`;
  });
});

const calendarToggleBtn = document.getElementById("calendarToggleBtn");
const calendarPopover = document.getElementById("calendarPopover");
const calendarGridDays = document.getElementById("calendarGridDays");
const todayChipBtn = document.getElementById("todayChipBtn");

function renderCalendarDays(activeDay = 5) {
  calendarGridDays.innerHTML = "";
  for (let i = 0; i < 2; i++) {
    calendarGridDays.appendChild(document.createElement("span"));
  }
  for (let day = 1; day <= 31; day++) {
    const btn = document.createElement("button");
    btn.className = "cal-day-btn" + (day === activeDay ? " active" : "");
    btn.textContent = String(day);
    btn.addEventListener("click", () => {
      renderCalendarDays(day);
      currentDateTitle.textContent = `${day} Des`;
      heroTitle.textContent =
        day === 5
          ? "Tidak ada rapat yang dijadwalkan untuk hari ini"
          : `Tidak ada rapat yang dijadwalkan untuk ${day} Des`;
      closeAllPopovers();
    });
    calendarGridDays.appendChild(btn);
  }
}

renderCalendarDays(5);

calendarToggleBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const isOpening = calendarPopover.hidden;
  closeAllPopovers(isOpening ? calendarPopover : null);
  calendarPopover.hidden = !isOpening;
  calendarToggleBtn.setAttribute("aria-expanded", String(isOpening));
});

todayChipBtn.addEventListener("click", () => {
  renderCalendarDays(5);
  currentDateTitle.textContent = "Sab, 5 Des";
  heroTitle.textContent = "Tidak ada rapat yang dijadwalkan untuk hari ini";
  dayPills.forEach((p) => {
    const isToday = p.dataset.label === "Sab, 5 Des";
    p.classList.toggle("active", isToday);
    p.setAttribute("aria-pressed", String(isToday));
  });
  closeAllPopovers();
});

// ==================== MEETING ROOM INTERACTIONS ====================
const micToggleBtn = document.getElementById("micToggleBtn");
const camToggleBtn = document.getElementById("camToggleBtn");
const tileMuteBadge = document.getElementById("tileMuteBadge");
const videoAvatarFallback = document.getElementById("videoAvatarFallback");
const captionsBtn = document.getElementById("captionsBtn");
const liveCaptionsBar = document.getElementById("liveCaptionsBar");
const raiseHandBtn = document.getElementById("raiseHandBtn");
const handRaisedBadge = document.getElementById("handRaisedBadge");
const reactionsBtn = document.getElementById("reactionsBtn");
const reactionsPopover = document.getElementById("reactionsPopover");

let micMuted = false;
micToggleBtn.addEventListener("click", () => {
  micMuted = !micMuted;
  micToggleBtn.classList.toggle("is-off", micMuted);
  micToggleBtn.setAttribute("aria-pressed", String(micMuted));
  micToggleBtn.querySelector(".material-symbols-outlined").textContent = micMuted ? "mic_off" : "mic";
  tileMuteBadge.hidden = !micMuted;
  camStream?.getAudioTracks().forEach((t) => {
    t.enabled = !micMuted;
  });
  window.VoksyaRealtime?.updatePresence({ micMuted });
});

let camOff = false;
camToggleBtn.addEventListener("click", async () => {
  camOff = !camOff;
  camToggleBtn.classList.toggle("is-off", camOff);
  camToggleBtn.setAttribute("aria-pressed", String(camOff));
  camToggleBtn.querySelector(".material-symbols-outlined").textContent = camOff ? "videocam_off" : "videocam";
  if (camOff) {
    setVideoEnabled(false);
  } else {
    await startCamera();
    setVideoEnabled(true);
  }
  window.VoksyaRealtime?.updatePresence({ camOff });
});

const captionSpeakerEl = document.getElementById("captionSpeaker");
const captionTextEl = document.getElementById("captionText");
const bisindoToggleBtn = document.getElementById("bisindoToggleBtn");
const signDetectBadge = document.getElementById("signDetectBadge");

const sampleSignTexts = [
  "Halo, selamat pagi semuanya.",
  "Saya ingin menyampaikan pendapat.",
  "Mohon maaf, bisa diulang pelan-pelan?",
  "Terima kasih atas perhatiannya."
];

let speechRec = null;
let speechFatalError = false;
let speechRestartTimer = null;
let signDetectTimer = null;
let signDetectIdx = 0;

function updateCaptionsVisibility() {
  const ccOn = captionsBtn.classList.contains("is-active");
  const signOn = bisindoToggleBtn.classList.contains("is-active");
  liveCaptionsBar.hidden = !(ccOn || signOn);
}

async function startLiveSubtitles() {
  const session = getSession();
  const speakerName = session?.displayName || "Pengajar";
  const signActive = bisindoToggleBtn.classList.contains("is-active");
  if (!signActive) {
    captionSpeakerEl.textContent = "Subtitle:";
    captionTextEl.textContent = "Menampilkan suara peserta lain…";
  }
  speechFatalError = false;

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    if (!signActive) {
      captionTextEl.textContent = "Browser ini tidak mendukung pengiriman subtitle suara (gunakan Google Chrome).";
    }
    return;
  }

  if (!captionsBtn.classList.contains("is-active")) return;

  const langMap = { Indonesia: "id-ID", English: "en-US", "Bahasa Melayu": "ms-MY" };
  const selectedLang = langMap[document.getElementById("captionLangSelect")?.value] || "id-ID";

  let lastFinal = "";
  let sentNoticeTimer = null;

  try {
    speechRec = new SpeechRec();
    speechRec.lang = selectedLang;
    speechRec.continuous = true;
    speechRec.interimResults = true;
    speechRec.maxAlternatives = 3;

    speechRec.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        let best = res[0];
        for (let j = 1; j < res.length; j++) {
          if (res[j].confidence > best.confidence) best = res[j];
        }
        if (res.isFinal) {
          lastFinal = best.transcript.trim();
          if (lastFinal) {
            window.VoksyaRealtime?.recordMessage({
              source: "speech",
              content: lastFinal,
              confidence: typeof best.confidence === "number" ? best.confidence : null
            });
          }
        } else {
          interim += best.transcript;
        }
      }

      const display = (interim.trim() || lastFinal).trim();
      if (display) {
        // Kirim suara kita hanya ke layar peserta lain (tidak menampilkan teks suara sendiri di layar kita)
        const clipped = display.length > 140 ? `…${display.slice(-138)}` : display;
        window.VoksyaRealtime?.broadcastCaption({ speaker: speakerName, text: clipped, source: "speech" });
        if (!bisindoToggleBtn.classList.contains("is-active") && captionSpeakerEl.textContent === "Subtitle:") {
          captionTextEl.textContent = "Suara Anda terdeteksi & terkirim ke peserta lain…";
          clearTimeout(sentNoticeTimer);
          sentNoticeTimer = setTimeout(() => {
            if (captionsBtn.classList.contains("is-active") && captionSpeakerEl.textContent === "Subtitle:") {
              captionTextEl.textContent = "Menampilkan suara peserta lain…";
            }
          }, 2200);
        }
      }
    };
    speechRec.onend = () => {
      if (captionsBtn.classList.contains("is-active") && !speechFatalError) {
        clearTimeout(speechRestartTimer);
        speechRestartTimer = setTimeout(() => {
          try {
            speechRec?.start();
          } catch {}
        }, 120);
      }
    };
    speechRec.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;
      if (e.error === "not-allowed" || e.error === "service-not-allowed") {
        speechFatalError = true;
        showToast("Izin mikrofon ditolak di browser.");
      } else if (e.error === "network") {
        speechFatalError = true;
        showToast("Speech-to-Text membutuhkan koneksi internet.");
      } else if (e.error === "audio-capture") {
        speechFatalError = true;
        showToast("Mikrofon tidak ditemukan atau sedang dipakai aplikasi lain.");
      }
    };
    speechRec.start();
  } catch {
    showToast("Tidak dapat memulai mikrofon Speech-to-Text.");
  }
}

function stopLiveSubtitles() {
  clearTimeout(speechRestartTimer);
  speechRestartTimer = null;
  speechFatalError = true;
  if (speechRec) {
    try {
      speechRec.stop();
    } catch {}
    speechRec = null;
  }
}

async function startSignDetection() {
  if (!camOff) await startCamera();
  const session = getSession();
  const speakerName = session?.displayName || "Pengguna";
  signDetectBadge.hidden = false;
  const badgeText = signDetectBadge.querySelector("span:last-child");

  let composedTokens = [];
  let lastWord = "";
  let lastWordAt = 0;
  let handsVisible = false;
  let sentenceClearTimer = null;
  const MAX_CAPTION_LEN = 140;

  function scheduleClearIfHandsDown() {
    clearTimeout(sentenceClearTimer);
    if (handsVisible) return;
    sentenceClearTimer = setTimeout(() => {
      if (handsVisible) return;
      composedTokens = [];
      lastWord = "";
      if (bisindoToggleBtn.classList.contains("is-active") && captionSpeakerEl.textContent === `${speakerName} (Isyarat Anda):`) {
        captionTextEl.textContent = "Siap — lakukan isyarat atau tunggu teks peserta lain…";
      }
    }, 8000);
  }

  function appendSignToken(rawGloss) {
    const now = Date.now();
    const token = rawGloss.replace(/_/g, " ").trim();
    if (!token || token === "diam") return;
    if (token === lastWord && now - lastWordAt < 1200) return;

    clearTimeout(sentenceClearTimer);

    const isLetter = token.length === 1;
    if (isLetter && composedTokens.length > 0 && composedTokens[composedTokens.length - 1].isLetter) {
      composedTokens[composedTokens.length - 1].text += token;
    } else {
      composedTokens.push({ text: token, isLetter });
    }

    // Jika teks sudah penuh, mulai rangkaian teks baru dari token terbaru
    let sentence = composedTokens.map((t) => t.text).join(" ");
    if (sentence.length > MAX_CAPTION_LEN) {
      composedTokens = [{ text: token, isLetter }];
      sentence = token;
    }

    lastWord = token;
    lastWordAt = now;
    captionSpeakerEl.textContent = `${speakerName} (Isyarat Anda):`;
    captionTextEl.textContent = sentence;
    window.VoksyaRealtime?.broadcastCaption({ speaker: speakerName, text: sentence, source: "sign" });

    // Jangan hapus selama tangan masih di depan kamera
    if (!handsVisible) scheduleClearIfHandsDown();
  }

  if (window.VoksyaSignDetector && camVideoEl) {
    captionSpeakerEl.textContent = `${speakerName} (Isyarat Anda):`;
    captionTextEl.textContent = "Memuat AI Deteksi Isyarat…";
    const overlayCanvas = document.getElementById("signOverlayCanvas");

    window.VoksyaSignDetector.start(
      camVideoEl,
      {
        onStatus: (statusText) => {
          if (badgeText) badgeText.textContent = statusText;
          if (statusText.includes("Aktif") && composedTokens.length === 0 && captionSpeakerEl.textContent === `${speakerName} (Isyarat Anda):`) {
            captionTextEl.textContent = "Siap — lakukan isyarat atau tunggu teks peserta lain…";
          }
        },
        onHandsPresence: (isPresent) => {
          handsVisible = isPresent;
          if (isPresent) {
            clearTimeout(sentenceClearTimer);
          } else if (composedTokens.length > 0) {
            scheduleClearIfHandsDown();
          }
        },
        onHandsDetected: () => {
          signDetectIdx = (signDetectIdx + 1) % sampleSignTexts.length;
          const text = sampleSignTexts[signDetectIdx];
          captionSpeakerEl.textContent = `${speakerName} (SIMULASI):`;
          captionTextEl.textContent = text;
          window.VoksyaRealtime?.broadcastCaption({ speaker: `${speakerName} (Isyarat)`, text, source: "sign" });
        },
        onResult: (res) => {
          if (res.type === "accept") {
            appendSignToken(res.gloss);
            window.VoksyaRealtime?.recordMessage({
              source: "sign",
              content: res.gloss,
              confidence: res.conf,
              latencyMs: res.latency
            });
            window.VoksyaRealtime?.recordSignAttempt({
              predicted: res.labelIdx,
              confidence: res.conf,
              inferenceMs: res.latency,
              action: "sent"
            });
          }
        },
        onFallback: (msg) => {
          if (badgeText) badgeText.textContent = msg;
          captionSpeakerEl.textContent = `${speakerName}:`;
          captionTextEl.textContent = msg;
        }
      },
      overlayCanvas
    );
    return;
  }

  captionSpeakerEl.textContent = `AI Isyarat • ${speakerName} (SIMULASI):`;
  captionTextEl.textContent = sampleSignTexts[0];
  signDetectTimer = setInterval(() => {
    signDetectIdx = (signDetectIdx + 1) % sampleSignTexts.length;
    captionSpeakerEl.textContent = `AI Isyarat • ${speakerName} (SIMULASI):`;
    captionTextEl.textContent = sampleSignTexts[signDetectIdx];
  }, 3500);
}

function stopSignDetection() {
  window.VoksyaSignDetector?.stop();
  clearInterval(signDetectTimer);
  signDetectTimer = null;
  signDetectBadge.hidden = true;
  bisindoToggleBtn.classList.remove("is-active");
  bisindoToggleBtn.setAttribute("aria-pressed", "false");
  updateCaptionsVisibility();
}

captionsBtn.addEventListener("click", () => {
  const active = !captionsBtn.classList.contains("is-active");
  captionsBtn.classList.toggle("is-active", active);
  captionsBtn.setAttribute("aria-pressed", String(active));
  updateCaptionsVisibility();
  if (active) startLiveSubtitles();
  else stopLiveSubtitles();
});

// ==================== AI SIGN-LANGUAGE CAMERA DETECTION -> TEXT ====================
bisindoToggleBtn.addEventListener("click", () => {
  const active = !bisindoToggleBtn.classList.contains("is-active");
  bisindoToggleBtn.classList.toggle("is-active", active);
  bisindoToggleBtn.setAttribute("aria-pressed", String(active));
  updateCaptionsVisibility();
  if (active) {
    startSignDetection();
    showToast("AI Deteksi Bahasa Isyarat ke Teks aktif");
  } else {
    stopSignDetection();
    showToast("Deteksi Bahasa Isyarat dimatikan");
  }
});

raiseHandBtn.addEventListener("click", () => {
  const active = handRaisedBadge.hidden;
  handRaisedBadge.hidden = !active;
  raiseHandBtn.classList.toggle("is-active", active);
  raiseHandBtn.setAttribute("aria-pressed", String(active));
  window.VoksyaRealtime?.updatePresence({ handRaised: active });
});

reactionsBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const isOpening = reactionsPopover.hidden;
  closeAllPopovers(isOpening ? reactionsPopover : null);
  reactionsPopover.hidden = !isOpening;
});

reactionsPopover.querySelectorAll(".emoji-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    showToast(`Reaksi dikirim: ${btn.dataset.emoji}`);
    reactionsPopover.hidden = true;
  });
});

const roomStage = document.getElementById("roomStage");
const presentationTile = document.getElementById("presentationTile");
const shareScreenBtn = document.getElementById("shareScreenBtn");

function setPresentationMode(isPresenting) {
  presentationTile.hidden = !isPresenting;
  roomStage.classList.toggle("is-presenting", isPresenting);
  shareScreenBtn.classList.toggle("is-active", isPresenting);
}

shareScreenBtn.addEventListener("click", () => {
  const nextState = presentationTile.hidden;
  setPresentationMode(nextState);
  showToast(nextState ? "Mode presentasi aktif" : "Berbagi layar dihentikan");
});

document.getElementById("stopShareBtn").addEventListener("click", () => {
  setPresentationMode(false);
  showToast("Berbagi layar dihentikan");
});

// Real Multi-Participant Grid (Supabase Presence + WebRTC Live Video/Audio)
const videoGrid = document.getElementById("videoGrid");
const roomPeopleCount = document.getElementById("roomPeopleCount");
const peopleCountLabel = document.getElementById("peopleCountLabel");
const peopleListContainer = document.getElementById("peopleListContainer");

function syncParticipantGrid() {
  const total = 1 + livePeers.length;
  videoGrid.dataset.count = total <= 6 ? String(total) : "many";
  roomPeopleCount.textContent = String(total);
  peopleCountLabel.textContent = `DI DALAM KELAS (${total})`;

  const activeKeys = new Set(livePeers.map((p) => p.key));
  videoGrid.querySelectorAll(".guest-tile").forEach((el) => {
    if (!activeKeys.has(el.dataset.peerKey)) el.remove();
  });
  peopleListContainer.querySelectorAll(".guest-person-row").forEach((el) => {
    el.remove();
  });

  livePeers.forEach((peer, idx) => {
    const peerKey = peer.key || `peer-${idx}`;
    const name = peer.name || "Peserta";
    const roleLabel = peer.role === "pengajar" ? "Pengajar" : "Siswa";
    const color = PEER_COLORS[idx % PEER_COLORS.length];
    const initial = name.trim().charAt(0).toUpperCase() || "P";

    let tile = videoGrid.querySelector(`.guest-tile[data-peer-key="${CSS.escape(peerKey)}"]`);
    if (!tile) {
      tile = document.createElement("div");
      tile.className = "video-tile guest-tile";
      tile.dataset.peerKey = peerKey;
      tile.innerHTML = `
        <video class="peer-video" autoplay playsinline></video>
        <div class="video-avatar-fallback">
          <div class="video-avatar-big"></div>
        </div>
        <div class="tile-bottom-label">
          <span class="material-symbols-outlined tile-mute-badge" hidden>mic_off</span>
          <span class="peer-tile-name"></span>
          <span class="hand-raised-pill" hidden>
            <span class="material-symbols-outlined">back_hand</span> Tangan diangkat
          </span>
        </div>
      `;
      videoGrid.appendChild(tile);
    }

    const avatarEl = tile.querySelector(".video-avatar-big");
    avatarEl.style.backgroundColor = color;
    applyAvatarEl(avatarEl, initial, peer.avatarUrl);
    tile.querySelector(".peer-tile-name").textContent = name;
    tile.querySelector(".tile-mute-badge").hidden = !peer.micMuted;
    tile.querySelector(".hand-raised-pill").hidden = !peer.handRaised;

    const entry = peerConnections.get(peerKey);
    const hasStream = entry?.stream && entry.stream.getVideoTracks().length > 0 && !peer.camOff;
    if (entry?.stream) {
      const vid = tile.querySelector("video.peer-video");
      if (vid && vid.srcObject !== entry.stream) {
        vid.srcObject = entry.stream;
        vid.play?.().catch(() => {});
      }
    }
    tile.querySelector(".video-avatar-fallback").hidden = Boolean(hasStream);

    const row = document.createElement("div");
    row.className = "person-row guest-person-row";
    row.innerHTML = `
      <span class="avatar-circle small"></span>
      <div class="person-info">
        <div class="person-name"></div>
        <div class="person-role"></div>
      </div>
      <span class="material-symbols-outlined person-mic-icon"></span>
    `;
    const rowAvatar = row.querySelector(".avatar-circle");
    rowAvatar.style.backgroundColor = color;
    applyAvatarEl(rowAvatar, initial, peer.avatarUrl);
    row.querySelector(".person-name").textContent = name;
    row.querySelector(".person-role").textContent = roleLabel;
    row.querySelector(".person-mic-icon").textContent = peer.micMuted ? "mic_off" : "mic";
    peopleListContainer.appendChild(row);
  });
}

document.getElementById("leaveCallBtn").addEventListener("click", leaveMeetingRoom);

// Week prev/next buttons
let weekOffset = 0;
function shiftWeek(delta) {
  weekOffset += delta;
  const baseDate = new Date(2026, 10, 29 + weekOffset * 7);
  const dayNames = ["MIN", "SEN", "SEL", "RAB", "KAM", "JUM", "SAB"];
  const monthShort = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"];
  dayPills.forEach((pill, idx) => {
    const d = new Date(baseDate);
    d.setDate(baseDate.getDate() + idx);
    pill.querySelector(".day-name").textContent = dayNames[d.getDay()];
    pill.querySelector(".day-num").textContent = String(d.getDate());
    pill.dataset.label = `${dayNames[d.getDay()].charAt(0) + dayNames[d.getDay()].slice(1).toLowerCase()}, ${d.getDate()} ${monthShort[d.getMonth()]}`;
  });
}
document.getElementById("prevWeekBtn").addEventListener("click", () => shiftWeek(-1));
document.getElementById("nextWeekBtn").addEventListener("click", () => shiftWeek(1));

// Support, Apps & Tile buttons
document.querySelectorAll("#supportMenu .menu-item").forEach((item) => {
  item.addEventListener("click", () => {
    closeAllPopovers();
    showToast(`Membuka ${item.textContent.trim()}`);
  });
});

document.querySelectorAll(".app-tile").forEach((tile) => {
  tile.addEventListener("click", () => {
    closeAllPopovers();
    showToast(`Membuka ${tile.querySelector("span:last-child").textContent}`);
  });
});

document.getElementById("reframeBtn").addEventListener("click", () => {
  showToast("Bingkai ulang otomatis disesuaikan");
});
document.getElementById("tileMoreBtn").addEventListener("click", () => {
  showToast("Tile disematkan ke layar utama");
});

// Room More Menu items
document.getElementById("roomRecordItem").addEventListener("click", () => {
  closeAllPopovers();
  const badge = document.getElementById("recBadge");
  badge.hidden = !badge.hidden;
  showToast(badge.hidden ? "Perekaman dihentikan" : "Perekaman rapat dimulai");
});

document.getElementById("roomLayoutItem").addEventListener("click", () => {
  closeAllPopovers();
  showToast("Tampilan diatur ke: Otomatis");
});

document.getElementById("roomFullscreenItem").addEventListener("click", () => {
  closeAllPopovers();
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
});

// Quick Audio & Video Device Radio Selection
document.querySelectorAll(".quick-pop-option").forEach((option) => {
  option.addEventListener("click", (e) => {
    e.stopPropagation();
    const group = option.dataset.group;
    document.querySelectorAll(`.quick-pop-option[data-group="${group}"]`).forEach((el) => {
      el.classList.remove("active");
      el.setAttribute("aria-checked", "false");
    });
    option.classList.add("active");
    option.setAttribute("aria-checked", "true");
    const deviceName = option.querySelector("span:last-child").textContent;
    showToast(`Perangkat dipilih: ${deviceName}`);
    closeAllPopovers();
  });
});

document.getElementById("quickVideoEffectsBtn").addEventListener("click", () => {
  closeAllPopovers();
  toggleSidePanel("effects");
});

// Side Panels (Chat, People, Activities, Host Controls)
const roomSidePanel = document.getElementById("roomSidePanel");
const sidePanelTitle = document.getElementById("sidePanelTitle");
const panelBodies = {
  chat: document.getElementById("panelChatBody"),
  people: document.getElementById("panelPeopleBody"),
  activities: document.getElementById("panelActivitiesBody"),
  host: document.getElementById("panelHostBody"),
  details: document.getElementById("panelDetailsBody"),
  effects: document.getElementById("panelEffectsBody")
};
const panelTitles = {
  chat: "Pesan dalam panggilan",
  people: "Orang",
  activities: "Alat rapat",
  host: "Kontrol penyelenggara",
  details: "Detail rapat",
  effects: "Latar belakang dan efek"
};

let currentPanel = null;
function toggleSidePanel(panelKey) {
  if (!roomSidePanel.hidden && currentPanel === panelKey) {
    roomSidePanel.hidden = true;
    currentPanel = null;
    return;
  }
  currentPanel = panelKey;
  sidePanelTitle.textContent = panelTitles[panelKey];
  Object.entries(panelBodies).forEach(([k, el]) => {
    el.hidden = k !== panelKey;
  });
  roomSidePanel.hidden = false;
}

document.getElementById("toggleChatBtn").addEventListener("click", () => toggleSidePanel("chat"));
document.getElementById("roomPeoplePillBtn").addEventListener("click", () => toggleSidePanel("people"));
document.getElementById("toggleActivitiesBtn").addEventListener("click", () => toggleSidePanel("activities"));
document.getElementById("toggleHostBtn").addEventListener("click", () => toggleSidePanel("host"));
document.getElementById("roomInfoTopBtn").addEventListener("click", () => toggleSidePanel("details"));
document.getElementById("effectsTileBtn").addEventListener("click", () => toggleSidePanel("effects"));
document.getElementById("roomEffectsMenuItem").addEventListener("click", () => {
  closeAllPopovers();
  toggleSidePanel("effects");
});
document.getElementById("roomMenuChatItem").addEventListener("click", () => {
  closeAllPopovers();
  toggleSidePanel("chat");
});
document.getElementById("roomMenuActivitiesItem").addEventListener("click", () => {
  closeAllPopovers();
  toggleSidePanel("activities");
});
document.getElementById("roomMenuHostItem").addEventListener("click", () => {
  closeAllPopovers();
  toggleSidePanel("host");
});
document.getElementById("roomMenuReactionsItem").addEventListener("click", (e) => {
  e.stopPropagation();
  closeAllPopovers(reactionsPopover);
  reactionsPopover.hidden = false;
});

document.getElementById("copyDetailsLinkBtn").addEventListener("click", () => {
  const link = document.getElementById("detailsRoomLink").textContent;
  navigator.clipboard?.writeText(link).catch(() => {});
  showToast("Info akses rapat disalin");
});

document.querySelectorAll(".effect-card").forEach((card) => {
  card.addEventListener("click", () => {
    document.querySelectorAll(".effect-card").forEach((c) => c.classList.remove("active"));
    card.classList.add("active");
    document.getElementById("videoTile").style.background = card.dataset.bg;
    showToast(`Efek diterapkan: ${card.textContent}`);
  });
});

document.querySelectorAll(".activity-card").forEach((card) => {
  card.addEventListener("click", () => {
    showToast(`Membuka ${card.querySelector(".activity-title").textContent}`);
  });
});
document.getElementById("closeSidePanelBtn").addEventListener("click", () => {
  roomSidePanel.hidden = true;
  currentPanel = null;
});

// In-call Chat Form
document.getElementById("chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = document.getElementById("chatInput");
  const text = input.value.trim();
  if (!text) return;

  const session = getSession();
  const senderName = session?.displayName || "Anda";
  renderChatItem(senderName, text);
  window.VoksyaRealtime?.broadcastChat({ sender: senderName, text });
  window.VoksyaRealtime?.recordMessage({ source: "typed", content: text });
  input.value = "";
});

// Profile Menu: prevent closing when interacting inside
document.getElementById("accountPopover").addEventListener("click", (e) => {
  e.stopPropagation();
});

document.getElementById("editProfileNameBtn").addEventListener("click", () => {
  document.getElementById("profileNameDisplayRow").hidden = true;
  document.getElementById("profileNameEditForm").hidden = false;
  const input = document.getElementById("profileNameInput");
  input.focus();
  input.select();
});

document.getElementById("profileNameEditForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const newName = document.getElementById("profileNameInput").value.trim();
  if (!newName) return;
  const session = getSession();
  if (session) {
    session.displayName = newName;
    saveSession(session);
    applySessionUI(session);
    window.VoksyaRealtime?.updateProfile({ displayName: newName });
  }
  document.getElementById("profileNameEditForm").hidden = true;
  document.getElementById("profileNameDisplayRow").hidden = false;
  showToast("Nama pengguna diperbarui");
});

function compressAvatarImage(file, maxDim = 160) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = maxDim;
        canvas.height = maxDim;
        const ctx = canvas.getContext("2d");
        const side = Math.min(img.width, img.height);
        const sx = (img.width - side) * 0.5;
        const sy = (img.height - side) * 0.5;
        ctx.drawImage(img, sx, sy, side, side, 0, 0, maxDim, maxDim);
        resolve(canvas.toDataURL("image/jpeg", 0.82));
      };
      img.onerror = () => resolve(reader.result);
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

document.getElementById("profilePhotoInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const dataUrl = await compressAvatarImage(file, 160);
  const session = getSession();
  if (session && dataUrl) {
    session.avatarUrl = dataUrl;
    saveSession(session);
    applySessionUI(session);
    window.VoksyaRealtime?.updateProfile({ avatarUrl: dataUrl });
    showToast("Foto profil diperbarui");
  }
});

document.querySelectorAll(".profile-role-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const session = getSession();
    if (!session) return;
    session.role = btn.dataset.role;
    saveSession(session);
    applySessionUI(session);
    window.VoksyaRealtime?.updateProfile({ role: btn.dataset.role });
    showToast(`Peran diubah ke: ${btn.dataset.role === "siswa" ? "Siswa" : "Pengajar"}`);
  });
});

document.getElementById("logoutBtn").addEventListener("click", async () => {
  await window.VoksyaRealtime?.signOut();
  localStorage.removeItem(SESSION_KEY);
  closeAllPopovers();
  lockProtectedRoutes();
  showToast("Anda telah keluar");
});

document.addEventListener("click", () => closeAllPopovers());


// ==================== CAPTION SIZE (S / M / L) ====================
function applyCaptionSize(size) {
  liveCaptionsBar.classList.remove("size-S", "size-M", "size-L");
  liveCaptionsBar.classList.add(`size-${size}`);
  document.querySelectorAll(".caption-size-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.size === size);
  });
}

const savedCaptionSize = localStorage.getItem(CAPTION_SIZE_KEY) || "M";
applyCaptionSize(savedCaptionSize);

document.querySelectorAll(".caption-size-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const size = btn.dataset.size;
    localStorage.setItem(CAPTION_SIZE_KEY, size);
    applyCaptionSize(size);
    window.VoksyaRealtime?.updateProfile({ captionSize: size });
    showToast(`Ukuran subtitle diatur ke ${size}`);
  });
});
