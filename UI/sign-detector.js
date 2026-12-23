// VOKSYA Dual-Model Browser Sign-Language Detector (HandLandmarker + PoseLandmarker + ONNX Runtime Web)
// Static Alphabet : models/bisindo_alpha.onnx  ([1, 172] = 128 base + 44 L/R palm geom)
// Dynamic Words   : models/bisindo_words.onnx  ([1, 30, 194] = 134 base + 16 body anchors + 44 palm geom)

window.VoksyaSignDetector = (() => {
  const MODEL_VER = "20261223";
  const SEQ_LEN = 30;
  const NUM_FEATURES = 150; // 134 base + 16 body anchors (mata, mulut, bahu)
  const PALM_FEAT_PER_HAND = 22;
  const PALM_FEAT_TOTAL = 44;
  const ALPHA_DIM = 128 + PALM_FEAT_TOTAL; // 172
  const WORD_DIM = NUM_FEATURES + PALM_FEAT_TOTAL; // 194
  const MAX_HOLD_FRAMES = 2;
  const MAX_MATCH_DIST = 0.26;
  const MIN_HANDEDNESS_SCORE = 0.65;
  const MIN_HAND_STREAK = 2;

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
  ];

  let handLandmarker = null;
  let poseLandmarker = null;
  let alphaSession = null;
  let wordSession = null;
  let alphaLabels = null;
  let wordLabels = null;
  let running = false;
  let rafId = null;
  let activeOverlay = null;
  let frameBuffer = [];
  let lastHandAt = 0;
  let lastInferAt = 0;
  let lastPred = "";
  let debounceCnt = 0;
  let handStreak = 0;
  let latchedLabel = "";
  let failCnt = 0;

  let prevL = null;
  let prevR = null;
  let missL = 999;
  let missR = 999;

  function resetTracker() {
    prevL = null;
    prevR = null;
    missL = 999;
    missR = 999;
  }

  function dist2(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  function palmCenter(lm) {
    return { x: (lm[0].x + lm[9].x) * 0.5, y: (lm[0].y + lm[9].y) * 0.5 };
  }

  function isPlausibleHand(lm) {
    const w = lm[0];
    const idxMcp = lm[5], midMcp = lm[9], pnkMcp = lm[17];
    const palmSize = Math.hypot(midMcp.x - w.x, midMcp.y - w.y);
    if (palmSize < 0.032 || palmSize > 0.52) return false;
    const palmWidth = Math.hypot(idxMcp.x - pnkMcp.x, idxMcp.y - pnkMcp.y);
    if (palmWidth < 0.18 * palmSize || palmWidth > 2.4 * palmSize) return false;
    for (const t of [4, 8, 12, 16, 20]) {
      if (Math.hypot(lm[t].x - w.x, lm[t].y - w.y) > 3.6 * palmSize) return false;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < 21; i++) {
      if (lm[i].x < minX) minX = lm[i].x;
      if (lm[i].x > maxX) maxX = lm[i].x;
      if (lm[i].y < minY) minY = lm[i].y;
      if (lm[i].y > maxY) maxY = lm[i].y;
    }
    const bw = maxX - minX, bh = maxY - minY;
    if (bh < 0.04 || bw < 0.03) return false;
    const ratio = bw / Math.max(1e-5, bh);
    return ratio >= 0.22 && ratio <= 4.2;
  }

  function smoothHand(prev, curr) {
    if (!prev) return curr.map((p) => ({ x: p.x, y: p.y, z: p.z || 0 }));
    const jump = dist2(curr[0], prev[0]);
    if (jump > 0.18) return curr.map((p) => ({ x: p.x, y: p.y, z: p.z || 0 }));
    const alphaW = jump > 0.03 ? 0.78 : 0.52;
    const alphaF = jump > 0.025 ? 0.82 : 0.65;
    return curr.map((p, i) => {
      const a = i === 0 ? alphaW : alphaF;
      const inv = 1 - a;
      return {
        x: a * p.x + inv * prev[i].x,
        y: a * p.y + inv * prev[i].y,
        z: a * (p.z || 0) + inv * prev[i].z
      };
    });
  }

  function trackHands(res) {
    let dets = [];
    if (res.landmarks && res.landmarks.length > 0) {
      for (let i = 0; i < res.landmarks.length; i++) {
        const lm = res.landmarks[i];
        if (!lm || lm.length < 21) continue;
        const cat = res.handednesses?.[i]?.[0];
        if (cat && typeof cat.score === "number" && cat.score < MIN_HANDEDNESS_SCORE) continue;
        if (!isPlausibleHand(lm)) continue;
        const side = (cat?.categoryName || "Right").toLowerCase();
        dets.push({ side, lm, c: palmCenter(lm) });
      }
    }

    const hasPrevL = prevL !== null && missL <= MAX_HOLD_FRAMES;
    const hasPrevR = prevR !== null && missR <= MAX_HOLD_FRAMES;
    const prevCL = hasPrevL ? palmCenter(prevL) : null;
    const prevCR = hasPrevR ? palmCenter(prevR) : null;
    let rawL = null;
    let rawR = null;

    if (dets.length >= 2) {
      const d0 = dets[0];
      const d1 = dets[1];
      if (dist2(d0.c, d1.c) < 0.045) {
        dets = [d0];
      } else if (hasPrevL && hasPrevR) {
        const costKeep = dist2(d0.c, prevCL) + dist2(d1.c, prevCR);
        const costSwap = dist2(d0.c, prevCR) + dist2(d1.c, prevCL);
        if (costKeep <= costSwap) {
          rawL = d0.lm;
          rawR = d1.lm;
        } else {
          rawL = d1.lm;
          rawR = d0.lm;
        }
      } else if (d0.side !== d1.side) {
        if (d0.side === "left") {
          rawL = d0.lm;
          rawR = d1.lm;
        } else {
          rawL = d1.lm;
          rawR = d0.lm;
        }
      } else if (d0.c.x > d1.c.x) {
        rawL = d0.lm;
        rawR = d1.lm;
      } else {
        rawL = d1.lm;
        rawR = d0.lm;
      }
    }

    if (dets.length === 1) {
      const d = dets[0];
      if (hasPrevL && hasPrevR) {
        const dl = dist2(d.c, prevCL);
        const dr = dist2(d.c, prevCR);
        if (dl < dr && dl <= MAX_MATCH_DIST) rawL = d.lm;
        else if (dr <= MAX_MATCH_DIST) rawR = d.lm;
        else if (d.side === "left") rawL = d.lm;
        else rawR = d.lm;
      } else if (hasPrevL && dist2(d.c, prevCL) <= MAX_MATCH_DIST) {
        rawL = d.lm;
      } else if (hasPrevR && dist2(d.c, prevCR) <= MAX_MATCH_DIST) {
        rawR = d.lm;
      } else if (d.side === "left") {
        rawL = d.lm;
      } else {
        rawR = d.lm;
      }
    }

    const anyFresh = rawL !== null || rawR !== null;
    let heldL = false;
    let heldR = false;

    if (rawL) {
      prevL = smoothHand(hasPrevL ? prevL : null, rawL);
      missL = 0;
    } else if (hasPrevL && missL < MAX_HOLD_FRAMES && anyFresh) {
      missL++;
      heldL = true;
    } else {
      missL = 999;
      prevL = null;
    }

    if (rawR) {
      prevR = smoothHand(hasPrevR ? prevR : null, rawR);
      missR = 0;
    } else if (hasPrevR && missR < MAX_HOLD_FRAMES && anyFresh) {
      missR++;
      heldR = true;
    } else {
      missR = 999;
      prevR = null;
    }

    return { lhLm: prevL, rhLm: prevR, heldL, heldR, anyFresh };
  }

  function computeHandGeom(flat, baseOffset, flag, out, outOffset) {
    if (flag < 0.5) return;
    const dist = (a, b) => {
      const ax = flat[baseOffset + a * 3];
      const ay = flat[baseOffset + a * 3 + 1];
      const az = flat[baseOffset + a * 3 + 2];
      const bx = flat[baseOffset + b * 3];
      const by = flat[baseOffset + b * 3 + 1];
      const bz = flat[baseOffset + b * 3 + 2];
      return Math.hypot(ax - bx, ay - by, az - bz);
    };

    const tips = [4, 8, 12, 16, 20];
    let sumTip = 0;
    for (let i = 0; i < 5; i++) {
      const d = dist(tips[i], 0);
      out[outOffset + i] = d;
      sumTip += d;
    }
    const curls = [[4, 2], [8, 5], [12, 9], [16, 13], [20, 17]];
    for (let i = 0; i < 5; i++) out[outOffset + 5 + i] = dist(curls[i][0], curls[i][1]);

    const adj = [[4, 8], [8, 12], [12, 16], [16, 20]];
    for (let i = 0; i < 4; i++) out[outOffset + 10 + i] = dist(adj[i][0], adj[i][1]);

    const thumbOther = [[4, 12], [4, 16], [4, 20]];
    for (let i = 0; i < 3; i++) out[outOffset + 14 + i] = dist(thumbOther[i][0], thumbOther[i][1]);

    out[outOffset + 17] = dist(8, 20);

    const v1x = flat[baseOffset + 15] - flat[baseOffset + 0];
    const v1y = flat[baseOffset + 16] - flat[baseOffset + 1];
    const v1z = flat[baseOffset + 17] - flat[baseOffset + 2];
    const v2x = flat[baseOffset + 51] - flat[baseOffset + 0];
    const v2y = flat[baseOffset + 52] - flat[baseOffset + 1];
    const v2z = flat[baseOffset + 53] - flat[baseOffset + 2];
    const nx = v1y * v2z - v1z * v2y;
    const ny = v1z * v2x - v1x * v2z;
    const nz = v1x * v2y - v1y * v2x;
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-6) {
      out[outOffset + 18] = nx / nLen;
      out[outOffset + 19] = ny / nLen;
      out[outOffset + 20] = nz / nLen;
    }
    out[outOffset + 21] = sumTip / 5;
  }

  function canonicalizeSingleHand128(feat150) {
    const base = feat150.slice(0, 128);
    if (base[126] > 0.5 && base[127] < 0.5) {
      for (let i = 0; i < 21; i++) {
        base[63 + i * 3] = -base[i * 3];
        base[63 + i * 3 + 1] = base[i * 3 + 1];
        base[63 + i * 3 + 2] = base[i * 3 + 2];
        base[i * 3] = 0;
        base[i * 3 + 1] = 0;
        base[i * 3 + 2] = 0;
      }
      base[126] = 0;
      base[127] = 1;
    }
    return base;
  }

  function buildAlphaInput(feat150) {
    const canon = canonicalizeSingleHand128(feat150);
    const out = new Float32Array(ALPHA_DIM);
    out.set(canon, 0);
    computeHandGeom(canon, 0, canon[126], out, 128);
    computeHandGeom(canon, 63, canon[127], out, 128 + PALM_FEAT_PER_HAND);
    return out;
  }

  function buildWordInput(seq30x150) {
    const out = new Float32Array(SEQ_LEN * WORD_DIM);
    for (let t = 0; t < SEQ_LEN; t++) {
      const srcBase = t * NUM_FEATURES;
      const dstBase = t * WORD_DIM;
      out.set(seq30x150.subarray(srcBase, srcBase + NUM_FEATURES), dstBase);
      computeHandGeom(seq30x150, srcBase, seq30x150[srcBase + 126], out, dstBase + NUM_FEATURES);
      computeHandGeom(
        seq30x150,
        srcBase + 63,
        seq30x150[srcBase + 127],
        out,
        dstBase + NUM_FEATURES + PALM_FEAT_PER_HAND
      );
    }
    return out;
  }

  function writeBodyAnchors(poseLm, lhLm, rhLm, feat, offset) {
    if (!poseLm || poseLm.length < 13) return;
    const midEyeX = (poseLm[2].x + poseLm[5].x) * 0.5;
    const midEyeY = (poseLm[2].y + poseLm[5].y) * 0.5;
    const midMouthX = (poseLm[9].x + poseLm[10].x) * 0.5;
    const midMouthY = (poseLm[9].y + poseLm[10].y) * 0.5;
    const midShX = (poseLm[11].x + poseLm[12].x) * 0.5;
    const midShY = (poseLm[11].y + poseLm[12].y) * 0.5;
    const shW = Math.max(0.08, Math.hypot(poseLm[11].x - poseLm[12].x, poseLm[11].y - poseLm[12].y));
    const clamp = (v) => Math.max(-3.0, Math.min(3.0, v));

    const writeHand = (handLm, off) => {
      if (!handLm || handLm.length < 21) return;
      const tip = handLm[8];
      const w = handLm[0];
      const dex = (tip.x - midEyeX) / shW;
      const dey = (tip.y - midEyeY) / shW;
      const dmx = (tip.x - midMouthX) / shW;
      const dmy = (tip.y - midMouthY) / shW;
      const dsx = (w.x - midShX) / shW;
      const dsy = (w.y - midShY) / shW;
      feat[offset + off + 0] = clamp(dex);
      feat[offset + off + 1] = clamp(dey);
      feat[offset + off + 2] = clamp(dmx);
      feat[offset + off + 3] = clamp(dmy);
      feat[offset + off + 4] = clamp(dsx);
      feat[offset + off + 5] = clamp(dsy);
      feat[offset + off + 6] = Math.min(3.0, Math.hypot(dex, dey));
      feat[offset + off + 7] = Math.min(3.0, Math.hypot(dmx, dmy));
    };

    writeHand(lhLm, 0);
    writeHand(rhLm, 8);
  }

  function normalizeFrame(res, poseLm) {
    const feat = new Float32Array(NUM_FEATURES);
    const { lhLm, rhLm, heldL, heldR, anyFresh } = trackHands(res);

    const writeHand = (handLm, offset, wristOutOffset) => {
      if (!handLm || handLm.length < 21) return 0;
      const wrist = handLm[0];
      const midMcp = handLm[9];
      const palmSize = Math.hypot(midMcp.x - wrist.x, midMcp.y - wrist.y, (midMcp.z || 0) - (wrist.z || 0));
      const scale = Math.max(0.03, palmSize);

      for (let i = 0; i < 21; i++) {
        const pt = handLm[i];
        feat[offset + i * 3] = (pt.x - wrist.x) / scale;
        feat[offset + i * 3 + 1] = (pt.y - wrist.y) / scale;
        feat[offset + i * 3 + 2] = (pt.z - wrist.z) / scale;
      }
      feat[wristOutOffset] = wrist.x * 2.0;
      feat[wristOutOffset + 1] = wrist.y * 2.0;
      feat[wristOutOffset + 2] = wrist.z * 2.0;
      return 1;
    };

    feat[126] = writeHand(lhLm, 0, 128);
    feat[127] = writeHand(rhLm, 63, 131);
    writeBodyAnchors(poseLm, lhLm, rhLm, feat, 134);
    return {
      feat,
      hasHands: anyFresh && (feat[126] === 1 || feat[127] === 1),
      lhLm: heldL ? null : lhLm,
      rhLm: heldR ? null : rhLm
    };
  }

  function renderTrackingOverlay(canvas, videoEl, lhLm, rhLm, poseLm) {
    if (!canvas || !videoEl) return;
    const cw = canvas.clientWidth || videoEl.clientWidth;
    const ch = canvas.clientHeight || videoEl.clientHeight;
    if (!cw || !ch) return;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);

    const vw = videoEl.videoWidth || cw;
    const vh = videoEl.videoHeight || ch;
    const scale = Math.max(cw / vw, ch / vh);
    const drawW = vw * scale;
    const drawH = vh * scale;
    const offX = (cw - drawW) * 0.5;
    const offY = (ch - drawH) * 0.5;

    const mapPt = (lm) => ({
      x: offX + (1.0 - lm.x) * drawW,
      y: offY + lm.y * drawH
    });

    if (poseLm && poseLm.length >= 13) {
      const le = mapPt(poseLm[2]), re = mapPt(poseLm[5]);
      const lm = mapPt(poseLm[9]), rm = mapPt(poseLm[10]);
      const ls = mapPt(poseLm[11]), rs = mapPt(poseLm[12]);
      const midEye = { x: (le.x + re.x) * 0.5, y: (le.y + re.y) * 0.5 };
      const midMouth = { x: (lm.x + rm.x) * 0.5, y: (lm.y + rm.y) * 0.5 };

      ctx.strokeStyle = "rgba(168, 199, 250, 0.7)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(ls.x, ls.y);
      ctx.lineTo(rs.x, rs.y);
      ctx.stroke();

      for (const [pt, col] of [
        [ls, "#64b5f6"],
        [rs, "#64b5f6"],
        [midEye, "#ffd54f"],
        [midMouth, "#ff8a80"]
      ]) {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const drawHand = (handLm, color, label) => {
      if (!handLm) return;
      const pts = handLm.map(mapPt);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.beginPath();
        ctx.moveTo(pts[a].x, pts[a].y);
        ctx.lineTo(pts[b].x, pts[b].y);
        ctx.stroke();
      }
      ctx.fillStyle = "#ffffff";
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of pts) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
      const pad = 16;
      const x1 = Math.max(6, minX - pad);
      const y1 = Math.max(28, minY - pad);
      const x2 = Math.min(cw - 6, maxX + pad);
      const y2 = Math.min(ch - 6, maxY + pad);
      const t = 16;

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + t); ctx.lineTo(x1, y1); ctx.lineTo(x1 + t, y1);
      ctx.moveTo(x2 - t, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + t);
      ctx.moveTo(x1, y2 - t); ctx.lineTo(x1, y2); ctx.lineTo(x1 + t, y2);
      ctx.moveTo(x2 - t, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - t);
      ctx.stroke();

      ctx.fillStyle = "rgba(24, 26, 30, 0.88)";
      ctx.fillRect(x1, y1 - 22, 78, 20);
      ctx.fillStyle = color;
      ctx.font = "600 11px 'Plus Jakarta Sans', Roboto, sans-serif";
      ctx.fillText(label, x1 + 6, y1 - 8);
    };

    drawHand(lhLm, "#82eec4", "L  TRACK");
    drawHand(rhLm, "#fac7a8", "R  TRACK");
  }

  function buildSequence30(buf) {
    const out = new Float32Array(SEQ_LEN * NUM_FEATURES);
    const n = buf.length;
    for (let t = 0; t < SEQ_LEN; t++) {
      const srcIdx = n === 1 ? 0 : Math.round((t * (n - 1)) / (SEQ_LEN - 1));
      out.set(buf[srcIdx], t * NUM_FEATURES);
    }
    for (const [flagIdx, sIdx] of [[126, 128], [127, 131]]) {
      let origin = null;
      for (let t = 0; t < SEQ_LEN; t++) {
        const base = t * NUM_FEATURES;
        if (out[base + flagIdx] > 0.5) {
          if (!origin) origin = [out[base + sIdx], out[base + sIdx + 1], out[base + sIdx + 2]];
          out[base + sIdx] -= origin[0];
          out[base + sIdx + 1] -= origin[1];
          out[base + sIdx + 2] -= origin[2];
        }
      }
    }
    return out;
  }

  function top2Probs(probs) {
    let topIdx = 0;
    let p1 = -1;
    let p2 = -1;
    for (let i = 0; i < probs.length; i++) {
      const v = probs[i];
      if (v > p1) {
        p2 = p1;
        p1 = v;
        topIdx = i;
      } else if (v > p2) {
        p2 = v;
      }
    }
    return { topIdx, p1, p2: Math.max(0, p2) };
  }

  function softmax(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
    const exps = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      exps[i] = Math.exp(logits[i] - max);
      sum += exps[i];
    }
    for (let i = 0; i < exps.length; i++) exps[i] /= sum;
    return exps;
  }

  async function initMediaPipe() {
    if (handLandmarker) return true;
    try {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm");
      const fileset = await vision.FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.52,
        minHandPresenceConfidence: 0.48,
        minTrackingConfidence: 0.35
      });
      try {
        poseLandmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.35,
          minPosePresenceConfidence: 0.35
        });
      } catch (pErr) {
        console.warn("PoseLandmarker opsional gagal dimuat:", pErr);
        poseLandmarker = null;
      }
      return true;
    } catch (err) {
      console.warn("MediaPipe HandLandmarker gagal dimuat:", err);
      return false;
    }
  }

  async function initOnnx() {
    if (alphaSession && wordSession) return true;
    if (!window.ort) return false;
    try {
      if (window.ort.env?.wasm) {
        window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
      }
      const [aLbl, wLbl] = await Promise.all([
        fetch(`models/alpha_labels.json?v=${MODEL_VER}`).then((r) => (r.ok ? r.json() : null)),
        fetch(`models/word_labels.json?v=${MODEL_VER}`).then((r) => (r.ok ? r.json() : null))
      ]);
      if (!aLbl || !wLbl) return false;
      alphaLabels = aLbl;
      wordLabels = wLbl;
      [alphaSession, wordSession] = await Promise.all([
        window.ort.InferenceSession.create(`models/bisindo_alpha.onnx?v=${MODEL_VER}`),
        window.ort.InferenceSession.create(`models/bisindo_words.onnx?v=${MODEL_VER}`)
      ]);
      // Warm-up run agar gerakan pertama langsung responsif tanpa jeda kompilasi WASM
      await Promise.all([
        alphaSession.run({ input: new window.ort.Tensor("float32", new Float32Array(ALPHA_DIM), [1, ALPHA_DIM]) }),
        wordSession.run({ input: new window.ort.Tensor("float32", new Float32Array(SEQ_LEN * WORD_DIM), [1, SEQ_LEN, WORD_DIM]) })
      ]);
      return true;
    } catch (err) {
      console.warn("Dual ONNX gagal dimuat:", err);
      return false;
    }
  }

  async function start(videoEl, callbacks, overlayCanvas = null) {
    if (running) return;
    running = true;
    activeOverlay = overlayCanvas;
    if (activeOverlay) activeOverlay.hidden = false;
    frameBuffer = [];
    resetTracker();
    lastPred = "";
    debounceCnt = 0;
    handStreak = 0;
    latchedLabel = "";
    failCnt = 0;
    callbacks.onStatus?.("Memuat Dual-Model AI…");

    const [mpReady, onnxReady] = await Promise.all([initMediaPipe(), initOnnx()]);
    if (!running) return;

    if (!mpReady) {
      callbacks.onFallback?.("MediaPipe offline — periksa koneksi internet");
      return;
    }

    callbacks.onStatus?.(onnxReady ? "AI Isyarat Dual-Model Aktif" : "Hand Tracking Aktif");

    let lastVideoTime = -1;
    let lastHandsReported = false;
    const loop = async () => {
      if (!running) return;
      if (videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
        const now = performance.now();
        if (videoEl.currentTime !== lastVideoTime) {
          lastVideoTime = videoEl.currentTime;
          const res = handLandmarker.detectForVideo(videoEl, now);
          let poseLm = null;
          if (poseLandmarker) {
            const pres = poseLandmarker.detectForVideo(videoEl, now);
            if (pres.landmarks && pres.landmarks[0] && pres.landmarks[0].length >= 13) {
              poseLm = pres.landmarks[0];
            }
          }
          const { feat, hasHands, lhLm, rhLm } = normalizeFrame(res, poseLm);
          if (activeOverlay) {
            renderTrackingOverlay(activeOverlay, videoEl, lhLm, rhLm, poseLm);
          }

          if (hasHands) {
            lastHandAt = now;
            handStreak++;
            frameBuffer.push(feat);
            if (frameBuffer.length > SEQ_LEN) frameBuffer.shift();
            if (!lastHandsReported) {
              lastHandsReported = true;
              callbacks.onHandsPresence?.(true);
            }
          } else {
            handStreak = 0;
            if (lastHandsReported && now - lastHandAt > 1000) {
              lastHandsReported = false;
              callbacks.onHandsPresence?.(false);
            }
            if (now - lastHandAt > 450 && frameBuffer.length > 0) {
              frameBuffer = [];
              lastPred = "";
              debounceCnt = 0;
              latchedLabel = "";
            }
          }

          if (hasHands && handStreak >= MIN_HAND_STREAK && now - lastInferAt > 65) {
            lastInferAt = now;
            if (onnxReady && alphaSession && wordSession) {
              const t0 = performance.now();
              let chosenLabel = "";
              let chosenConf = 0;
              let chosenKey = "";
              let chosenIdx = -1;
              let chosenModel = "";
              let reqK = 2;
              let passed = false;

              // 1) Evaluasi KATA terlebih dahulu bila buffer >= 8 (responsif, tetap tahan false-trigger)
              if (frameBuffer.length >= 8) {
                const flat = buildSequence30(frameBuffer);
                const wordInp = buildWordInput(flat);
                const outW = await wordSession.run({
                  input: new window.ort.Tensor("float32", wordInp, [1, SEQ_LEN, WORD_DIM])
                });
                const { topIdx, p1, p2 } = top2Probs(softmax(outW.logits.data));
                const wLbl = wordLabels[topIdx];
                if (wLbl && wLbl !== "diam" && p1 >= 0.85 && (p1 - p2) >= 0.25) {
                  chosenLabel = wLbl;
                  chosenConf = p1;
                  chosenKey = `W:${wLbl}`;
                  chosenIdx = topIdx;
                  chosenModel = "words";
                  reqK = 2;
                  passed = true;
                }
              }

              // 2) Bila bukan kata, evaluasi ABJAD statis saat tangan tenang (mulai dari 4 frame)
              if (!passed && frameBuffer.length >= 4) {
                const rec = frameBuffer.slice(-Math.min(6, frameBuffer.length));
                let fSum = 0;
                for (let t = 1; t < rec.length; t++) {
                  for (let j = 0; j < 126; j++) fSum += Math.abs(rec[t][j] - rec[t - 1][j]);
                }
                const fMove = fSum / ((rec.length - 1) * 126);
                let wMove = 0;
                for (let j = 128; j < 134; j++) {
                  let mn = Infinity, mx = -Infinity;
                  for (const r of rec) {
                    if (r[j] < mn) mn = r[j];
                    if (r[j] > mx) mx = r[j];
                  }
                  if (mx - mn > wMove) wMove = mx - mn;
                }
                if (fMove < 0.055 && wMove < 0.045) {
                  const alphaInp = buildAlphaInput(feat);
                  const outA = await alphaSession.run({
                    input: new window.ort.Tensor("float32", alphaInp, [1, ALPHA_DIM])
                  });
                  const { topIdx, p1, p2 } = top2Probs(softmax(outA.logits.data));
                  const aLbl = alphaLabels[topIdx];
                  if (aLbl && aLbl !== "diam" && p1 >= 0.90 && (p1 - p2) >= 0.30) {
                    chosenLabel = aLbl;
                    chosenConf = p1;
                    chosenKey = `A:${aLbl}`;
                    chosenIdx = topIdx;
                    chosenModel = "alpha";
                    reqK = 2;
                    passed = true;
                  }
                }
              }
              const latency = Math.max(1, Math.round(performance.now() - t0));

              if (passed) {
                failCnt = 0;
                if (chosenKey === lastPred) debounceCnt++;
                else {
                  lastPred = chosenKey;
                  debounceCnt = 1;
                }
                if (debounceCnt >= reqK && chosenKey !== latchedLabel) {
                  latchedLabel = chosenKey;
                  callbacks.onResult?.({
                    type: "accept",
                    gloss: chosenLabel,
                    conf: chosenConf,
                    latency,
                    labelIdx: chosenIdx,
                    modelType: chosenModel
                  });
                }
              } else {
                debounceCnt = 0;
                failCnt++;
                if (failCnt >= 4) latchedLabel = "";
              }
            } else {
              callbacks.onHandsDetected?.();
            }
          }
        }
      } else if (activeOverlay) {
        const ctx = activeOverlay.getContext("2d");
        ctx?.clearRect(0, 0, activeOverlay.width, activeOverlay.height);
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
  }

  function stop() {
    running = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = null;
    if (activeOverlay) {
      const ctx = activeOverlay.getContext("2d");
      ctx?.clearRect(0, 0, activeOverlay.width, activeOverlay.height);
      activeOverlay.hidden = true;
      activeOverlay = null;
    }
    frameBuffer = [];
    resetTracker();
    lastPred = "";
    debounceCnt = 0;
    handStreak = 0;
    latchedLabel = "";
    failCnt = 0;
  }

  let preloadPromise = null;
  function preload() {
    if (!preloadPromise) {
      preloadPromise = Promise.all([initMediaPipe(), initOnnx()]).catch(() => {});
    }
    return preloadPromise;
  }

  return { start, stop, preload };
})();
