/**
 * Propagasi Gelombang Seismik 1D pada Lapisan Batuan (Transformasi Fourier - Konvensi Kreyszig)
 * Interactive Simulator, Live Radix-2 Spectral FFT Verifier, Telemetry, Lightbox & Code Viewer
 */
(function () {
  "use strict";

  // Konstanta Fisika & Grid Spektral Live (Radix-2 N = 2048 untuk 60 FPS di browser)
  const A_AMP = 1.0;
  const C_SAND = 2200.0; // Batupasir jenuh gas [m/s]
  const C_LIME = 4500.0; // Batugamping kompak [m/s]
  const L_DOM = 2000.0;  // Domain [-1000, 1000) m
  const N_FFT = 2048;
  const DX = L_DOM / N_FFT;

  const COLOR_SAND = "#0b3c5d";
  const COLOR_LIME = "#c0392b";
  const COLOR_INIT = "#7f8c8d";

  // Precompute grid spasial x dan bilangan gelombang omega (fftshifted)
  const xGrid = new Float64Array(N_FFT);
  const omegaGrid = new Float64Array(N_FFT);
  for (let j = 0; j < N_FFT; j++) {
    const kShift = j - N_FFT / 2;
    xGrid[j] = kShift * DX;
    omegaGrid[j] = (2.0 * Math.PI * kShift) / L_DOM;
  }

  // State simulasi interaktif
  const state = {
    t: 0.15,
    alpha: 0.01,
    playing: false,
    speed: 0.5,
    lithoMode: "both", // "both" | "sandstone" | "limestone"
    showInit: true,
    showFFT: true,
    showAnnotations: true,
    lastTimestamp: null,
  };

  // ============================================================================
  // 1. COOLEY-TUKEY RADIX-2 FFT & KONVENSI UNITER KREYSZIG DI JAVASCRIPT
  // ============================================================================
  function fftRadix2(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) {
        j ^= bit;
      }
      j ^= bit;
      if (i < j) {
        let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
        tmp = im[i]; im[i] = im[j]; im[j] = tmp;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = ((inverse ? 2.0 : -2.0) * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0;
        let wIm = 0.0;
        for (let k = 0; k < half; k++) {
          const uRe = re[i + k];
          const uIm = im[i + k];
          const vRe = re[i + k + half] * wRe - im[i + k + half] * wIm;
          const vIm = re[i + k + half] * wIm + im[i + k + half] * wRe;
          re[i + k] = uRe + vRe;
          im[i + k] = uIm + vIm;
          re[i + k + half] = uRe - vRe;
          im[i + k + half] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
    if (inverse) {
      for (let i = 0; i < n; i++) {
        re[i] /= n;
        im[i] /= n;
      }
    }
  }

  function fftShiftArray(arr) {
    const n = arr.length;
    const half = n >> 1;
    const out = new Float64Array(n);
    for (let i = 0; i < half; i++) {
      out[i] = arr[i + half];
      out[i + half] = arr[i];
    }
    return out;
  }

  function solveWaveKreyszigFFT(alpha, c, t) {
    // Syarat awal u(x,0)
    const u0 = new Float64Array(N_FFT);
    for (let j = 0; j < N_FFT; j++) {
      u0[j] = A_AMP * Math.exp(-alpha * xGrid[j] * xGrid[j]);
    }

    // ifftshift -> FFT -> normalisasi Kreyszig dx / sqrt(2*pi) -> fftshift
    const u0Zero = fftShiftArray(u0);
    const re = Float64Array.from(u0Zero);
    const im = new Float64Array(N_FFT);
    fftRadix2(re, im, false);

    const scaleFwd = DX / Math.sqrt(2.0 * Math.PI);
    for (let k = 0; k < N_FFT; k++) {
      re[k] *= scaleFwd;
      im[k] *= scaleFwd;
    }
    const uHat0Re = fftShiftArray(re);
    const uHat0Im = fftShiftArray(im);

    // Propagasi di domain Fourier: kalikan cos(c * omega * t)
    const uHatTRe = new Float64Array(N_FFT);
    const uHatTIm = new Float64Array(N_FFT);
    for (let k = 0; k < N_FFT; k++) {
      const prop = Math.cos(c * omegaGrid[k] * t);
      uHatTRe[k] = uHat0Re[k] * prop;
      uHatTIm[k] = uHat0Im[k] * prop;
    }

    // Inversi: ifftshift -> * sqrt(2*pi)/dx -> IFFT -> fftshift
    const invRe = fftShiftArray(uHatTRe);
    const invIm = fftShiftArray(uHatTIm);
    const scaleInv = Math.sqrt(2.0 * Math.PI) / DX;
    for (let k = 0; k < N_FFT; k++) {
      invRe[k] *= scaleInv;
      invIm[k] *= scaleInv;
    }
    fftRadix2(invRe, invIm, true);
    const uFFT = fftShiftArray(invRe);

    // Solusi analitik eksak d'Alembert & galat L_inf
    const uExact = new Float64Array(N_FFT);
    let maxErr = 0.0;
    for (let j = 0; j < N_FFT; j++) {
      const xm = xGrid[j] - c * t;
      const xp = xGrid[j] + c * t;
      const ex = 0.5 * A_AMP * (Math.exp(-alpha * xm * xm) + Math.exp(-alpha * xp * xp));
      uExact[j] = ex;
      const err = Math.abs(uFFT[j] - ex);
      if (err > maxErr) maxErr = err;
    }

    return { u0, uExact, uFFT, uHat0Re, uHatTRe, maxErr };
  }

  // ============================================================================
  // 2. UTILITAS FORMAT & PENGGAMBARAN KANVAS HIDPI
  // ============================================================================
  function fmtID(val, dec = 2) {
    return Number(val).toFixed(dec).replace(".", ",");
  }

  function prepareCanvas(canvas, cssHeight) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssWidth = Math.max(280, rect.width || 640);
    if (
      canvas.width !== Math.round(cssWidth * dpr) ||
      canvas.height !== Math.round(cssHeight * dpr)
    ) {
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(cssHeight * dpr);
      canvas.style.height = cssHeight + "px";
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);
    return { ctx, w: cssWidth, h: cssHeight };
  }

  function drawAxesAndGrid(ctx, pad, w, h, xMin, xMax, yMin, yMax, xTicks, yTicks, xLabel, yLabel) {
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    const mapX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
    const mapY = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

    // Grid halus
    ctx.save();
    ctx.strokeStyle = "#e6ecf3";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);

    xTicks.forEach((xv) => {
      const px = mapX(xv);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
    });
    yTicks.forEach((yv) => {
      const py = mapY(yv);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
    });
    ctx.restore();

    // Bingkai sumbu
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    // Label tick
    ctx.fillStyle = "#334155";
    ctx.font = "11.5px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    xTicks.forEach((xv) => {
      const px = mapX(xv);
      const lbl = Number.isInteger(xv) ? String(xv) : fmtID(xv, 1);
      ctx.fillText(lbl, px, pad.top + plotH + 6);
    });

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    yTicks.forEach((yv) => {
      const py = mapY(yv);
      const lbl = Math.abs(yv - Math.round(yv)) < 1e-6 ? String(Math.round(yv)) : fmtID(yv, 1);
      ctx.fillText(lbl, pad.left - 7, py);
    });

    // Judul sumbu
    ctx.fillStyle = "#0b1f3a";
    ctx.font = "600 12px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(xLabel, pad.left + plotW / 2, h - 4);

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    return { mapX, mapY, plotW, plotH };
  }

  // ============================================================================
  // 3. RENDER KANVAS UTAMA & SPEKTRAL
  // ============================================================================
  function renderWaveCanvas(canvas, sandData, limeData) {
    const { ctx, w, h } = prepareCanvas(canvas, 310);
    const pad = { left: 56, right: 22, top: 20, bottom: 40 };
    const xMin = -860;
    const xMax = 860;
    const yMin = -0.06;
    const yMax = 1.12;

    const { mapX, mapY } = drawAxesAndGrid(
      ctx,
      pad,
      w,
      h,
      xMin,
      xMax,
      yMin,
      yMax,
      [-800, -600, -400, -200, 0, 200, 400, 600, 800],
      [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
      "Posisi Spasial x (m)",
      "Simpangan u(x, t) (m)"
    );

    // Garis nol
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.moveTo(mapX(xMin), mapY(0));
    ctx.lineTo(mapX(xMax), mapY(0));
    ctx.stroke();

    // Pulsa awal u(x,0)
    if (state.showInit) {
      ctx.save();
      ctx.strokeStyle = COLOR_INIT;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      let started = false;
      for (let j = 0; j < N_FFT; j++) {
        const xv = xGrid[j];
        if (xv < xMin || xv > xMax) continue;
        const px = mapX(xv);
        const py = mapY(sandData.u0[j]);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    function drawMediumCurve(data, color, fillRgba, markerOffset) {
      // Area arsir bawah kurva
      ctx.save();
      ctx.fillStyle = fillRgba;
      ctx.beginPath();
      let firstX = null;
      let lastX = null;
      for (let j = 0; j < N_FFT; j++) {
        const xv = xGrid[j];
        if (xv < xMin || xv > xMax) continue;
        const px = mapX(xv);
        const py = mapY(data.uExact[j]);
        if (firstX === null) {
          firstX = px;
          ctx.moveTo(px, mapY(0));
        }
        ctx.lineTo(px, py);
        lastX = px;
      }
      if (lastX !== null) {
        ctx.lineTo(lastX, mapY(0));
        ctx.closePath();
        ctx.fill();
      }

      // Kurva analitik kontinu
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      let started = false;
      for (let j = 0; j < N_FFT; j++) {
        const xv = xGrid[j];
        if (xv < xMin || xv > xMax) continue;
        const px = mapX(xv);
        const py = mapY(data.uExact[j]);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Titik verifikasi FFT diskrit
      if (state.showFFT) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.3;
        for (let j = markerOffset; j < N_FFT; j += 28) {
          const xv = xGrid[j];
          if (xv < xMin || xv > xMax) continue;
          if (data.uFFT[j] < 0.015) continue;
          const px = mapX(xv);
          const py = mapY(data.uFFT[j]);
          ctx.beginPath();
          ctx.arc(px, py, 3.0, 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    const showSand = state.lithoMode === "both" || state.lithoMode === "sandstone";
    const showLime = state.lithoMode === "both" || state.lithoMode === "limestone";

    if (showSand) {
      drawMediumCurve(sandData, COLOR_SAND, "rgba(11, 60, 93, 0.15)", 0);
    }
    if (showLime) {
      drawMediumCurve(limeData, COLOR_LIME, "rgba(192, 57, 43, 0.15)", 14);
    }

    // Anotasi puncak & separasi Delta x
    if (state.showAnnotations && state.t > 0.004) {
      const x1 = C_SAND * state.t;
      const x2 = C_LIME * state.t;
      ctx.save();
      ctx.font = "700 11px Inter, Segoe UI, sans-serif";
      ctx.textAlign = "center";

      if (showSand && x1 <= xMax - 25) {
        ctx.fillStyle = COLOR_SAND;
        ctx.fillText(`+${fmtID(x1, 0)} m`, mapX(x1), mapY(0.5) - 10);
        ctx.fillText(`-${fmtID(x1, 0)} m`, mapX(-x1), mapY(0.5) - 10);
      }
      if (showLime && x2 <= xMax - 25) {
        ctx.fillStyle = COLOR_LIME;
        ctx.fillText(`+${fmtID(x2, 0)} m`, mapX(x2), mapY(0.5) - 10);
        ctx.fillText(`-${fmtID(x2, 0)} m`, mapX(-x2), mapY(0.5) - 10);
      }

      if (showSand && showLime && x2 <= xMax - 15 && x2 - x1 > 45) {
        const yArr = mapY(0.66);
        const px1 = mapX(x1);
        const px2 = mapX(x2);
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(px1, yArr);
        ctx.lineTo(px2, yArr);
        ctx.stroke();

        // Garis bantu vertikal tipis
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(px1, mapY(0.5));
        ctx.lineTo(px1, yArr);
        ctx.moveTo(px2, mapY(0.5));
        ctx.lineTo(px2, yArr);
        ctx.stroke();
        ctx.setLineDash([]);

        const dxSep = x2 - x1;
        ctx.fillStyle = "#9a6700";
        ctx.fillText(`Δx = ${fmtID(dxSep, 1)} m`, 0.5 * (px1 + px2), yArr - 8);
      }
      ctx.restore();
    }
  }

  function renderSpectrumCanvas(canvas, sandData, limeData) {
    const { ctx, w, h } = prepareCanvas(canvas, 255);
    const pad = { left: 54, right: 18, top: 18, bottom: 38 };

    const peak0 = A_AMP / Math.sqrt(2.0 * state.alpha);
    const yMax = Math.max(3.5, Math.ceil(peak0 * 1.15));
    const wMax = 2.2;

    const yStep = yMax > 8 ? 2 : 1;
    const yTicks = [];
    for (let v = 0; v <= yMax; v += yStep) yTicks.push(v);

    const { mapX, mapY } = drawAxesAndGrid(
      ctx,
      pad,
      w,
      h,
      -wMax,
      wMax,
      0,
      yMax,
      [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
      yTicks,
      "Bilangan Gelombang ω (rad/m)",
      "|û(ω, t)| (m²)"
    );

    // Selubung amplop awal |u_hat(omega, 0)|
    ctx.save();
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    for (let k = 0; k < N_FFT; k++) {
      const wv = omegaGrid[k];
      if (wv < -wMax || wv > wMax) continue;
      const env = Math.abs(sandData.uHat0Re[k]);
      const px = mapX(wv);
      const py = mapY(env);
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    function drawModulatedSpec(data, color) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let st = false;
      for (let k = 0; k < N_FFT; k++) {
        const wv = omegaGrid[k];
        if (wv < -wMax || wv > wMax) continue;
        const mag = Math.abs(data.uHatTRe[k]);
        const px = mapX(wv);
        const py = mapY(mag);
        if (!st) { ctx.moveTo(px, py); st = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    if (state.lithoMode === "both" || state.lithoMode === "sandstone") {
      drawModulatedSpec(sandData, COLOR_SAND);
    }
    if (state.lithoMode === "both" || state.lithoMode === "limestone") {
      if (state.t > 0.001 && state.lithoMode === "limestone") {
        drawModulatedSpec(limeData, COLOR_LIME);
      } else if (state.lithoMode === "both" && state.t <= 0.04) {
        drawModulatedSpec(limeData, COLOR_LIME);
      }
    }

    // Penanda FWHM_omega pada selubung awal
    const fwhmW = 4.0 * Math.sqrt(state.alpha * Math.LN2);
    const halfW = 0.5 * fwhmW;
    if (halfW < wMax) {
      const pyHalf = mapY(0.5 * peak0);
      ctx.save();
      ctx.strokeStyle = "#b9770e";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(mapX(-halfW), pyHalf);
      ctx.lineTo(mapX(halfW), pyHalf);
      ctx.stroke();
      ctx.fillStyle = "#9a6700";
      ctx.font = "700 10.5px Inter, Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`FWHM_ω = ${fmtID(fwhmW, 3)} rad/m`, mapX(halfW) + 6, pyHalf - 2);
      ctx.restore();
    }
  }

  function renderTemporalFreqCanvas(canvas) {
    const { ctx, w, h } = prepareCanvas(canvas, 255);
    const pad = { left: 54, right: 18, top: 18, bottom: 38 };
    const fMax = 550;

    const { mapX, mapY, plotH } = drawAxesAndGrid(
      ctx,
      pad,
      w,
      h,
      0,
      fMax,
      0.0,
      1.06,
      [0, 100, 200, 300, 400, 500],
      [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
      "Frekuensi Temporal Seismik f = cω / 2π (Hz)",
      "|û(f)| / |û(0)|"
    );

    // Pita seismik refleksi konvensional 10 - 80 Hz
    ctx.save();
    ctx.fillStyle = "rgba(17, 122, 101, 0.11)";
    const x10 = mapX(10);
    const x80 = mapX(80);
    ctx.fillRect(x10, pad.top, x80 - x10, plotH);
    ctx.restore();

    // Garis paruh maksimum 0.5
    ctx.save();
    ctx.strokeStyle = "#94a3b8";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(mapX(0), mapY(0.5));
    ctx.lineTo(mapX(fMax), mapY(0.5));
    ctx.stroke();
    ctx.restore();

    function drawFreqCurve(cVal, color, labelYShift) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      const nPts = 260;
      for (let i = 0; i <= nPts; i++) {
        const f = (i / nPts) * fMax;
        const omega = (2.0 * Math.PI * f) / cVal;
        const mag = Math.exp(-(omega * omega) / (4.0 * state.alpha));
        const px = mapX(f);
        const py = mapY(mag);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      const fHalf = (cVal * Math.sqrt(state.alpha * Math.LN2)) / Math.PI;
      if (fHalf <= fMax) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(mapX(fHalf), mapY(0.5), 4.0, 0, 2 * Math.PI);
        ctx.fill();
        ctx.font = "700 10.5px Inter, Segoe UI, sans-serif";
        ctx.textAlign = fHalf > 390 ? "right" : "left";
        const dxTxt = fHalf > 390 ? -7 : 7;
        ctx.fillText(`f₁/₂ = ${fmtID(fHalf, 1)} Hz`, mapX(fHalf) + dxTxt, mapY(0.5) + labelYShift);
      }
      ctx.restore();
    }

    if (state.lithoMode === "both" || state.lithoMode === "sandstone") {
      drawFreqCurve(C_SAND, COLOR_SAND, 11);
    }
    if (state.lithoMode === "both" || state.lithoMode === "limestone") {
      drawFreqCurve(C_LIME, COLOR_LIME, -10);
    }
  }

  // ============================================================================
  // 4. UPDATE TELEMETRI & LOOP ANIMASI
  // ============================================================================
  function updateSimulationView() {
    const sandData = solveWaveKreyszigFFT(state.alpha, C_SAND, state.t);
    const limeData = solveWaveKreyszigFFT(state.alpha, C_LIME, state.t);

    const waveCanvas = document.getElementById("canvas-wave");
    const specCanvas = document.getElementById("canvas-spec");
    const freqCanvas = document.getElementById("canvas-freq");

    if (waveCanvas) renderWaveCanvas(waveCanvas, sandData, limeData);
    if (specCanvas) renderSpectrumCanvas(specCanvas, sandData, limeData);
    if (freqCanvas) renderTemporalFreqCanvas(freqCanvas);

    // Update label kontrol
    const lblT = document.getElementById("lbl-time-val");
    const lblA = document.getElementById("lbl-alpha-val");
    const sliderT = document.getElementById("slider-time");
    const sliderA = document.getElementById("slider-alpha");
    if (lblT) lblT.textContent = `${fmtID(state.t, 3)} s`;
    if (lblA) lblA.textContent = `${fmtID(state.alpha, 3)} m⁻²`;
    if (sliderT) sliderT.value = String(state.t);
    if (sliderA) sliderA.value = String(state.alpha);

    // Update tombol snapshot aktif
    document.querySelectorAll("[data-snap-t]").forEach((btn) => {
      const snapVal = parseFloat(btn.getAttribute("data-snap-t"));
      btn.classList.toggle("active", Math.abs(state.t - snapVal) < 1e-4);
    });
    document.querySelectorAll("[data-preset-alpha]").forEach((btn) => {
      const preVal = parseFloat(btn.getAttribute("data-preset-alpha"));
      btn.classList.toggle("active", Math.abs(state.alpha - preVal) < 1e-5);
    });

    // Update kotak telemetri kuantitatif
    const sigmaX = 1.0 / Math.sqrt(2.0 * state.alpha);
    const sigmaW = Math.sqrt(2.0 * state.alpha);
    const fwhmX = 2.0 * Math.sqrt(Math.LN2 / state.alpha);
    const fwhmW = 4.0 * Math.sqrt(state.alpha * Math.LN2);
    const fHalfSand = (C_SAND * Math.sqrt(state.alpha * Math.LN2)) / Math.PI;
    const fHalfLime = (C_LIME * Math.sqrt(state.alpha * Math.LN2)) / Math.PI;
    const maxErr = Math.max(sandData.maxErr, limeData.maxErr);

    const setMetric = (id, text) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    };

    setMetric("met-peak-sand", `±${fmtID(C_SAND * state.t, 1)} m`);
    setMetric("met-peak-lime", `±${fmtID(C_LIME * state.t, 1)} m`);
    setMetric("met-sep-dx", `${fmtID((C_LIME - C_SAND) * state.t, 1)} m`);
    setMetric("met-fwhm-x", `${fmtID(fwhmX, 2)} m (σₓ=${fmtID(sigmaX, 2)} m)`);
    setMetric("met-fwhm-w", `${fmtID(fwhmW, 3)} rad/m (σ_ω=${fmtID(sigmaW, 3)})`);
    setMetric("met-uncert", `${fmtID(sigmaX * sigmaW, 4)} (Eksak = 1)`);
    setMetric("met-bw-hz", `${fmtID(fHalfSand, 1)} / ${fmtID(fHalfLime, 1)} Hz`);
    setMetric("met-fft-err", `${maxErr.toExponential(2)} m`);
  }

  function animationLoop(timestamp) {
    if (!state.playing) {
      state.lastTimestamp = null;
      return;
    }
    if (state.lastTimestamp !== null) {
      const dtReal = (timestamp - state.lastTimestamp) / 1000.0;
      // 1 detik layar penuh setara 0.08 s waktu gelombang seismik * faktor speed
      state.t += dtReal * 0.08 * state.speed;
      if (state.t > 0.18) {
        state.t = 0.0;
      }
      updateSimulationView();
    }
    state.lastTimestamp = timestamp;
    requestAnimationFrame(animationLoop);
  }

  // ============================================================================
  // 5. EVENT LISTENERS, TAB KODE, COPY CLIPBOARD, & LIGHTBOX GAMBAR
  // ============================================================================
  function initUI() {
    const btnPlay = document.getElementById("btn-play");
    const btnReset = document.getElementById("btn-reset");
    const sliderT = document.getElementById("slider-time");
    const sliderA = document.getElementById("slider-alpha");
    const selectLitho = document.getElementById("select-litho");
    const selectSpeed = document.getElementById("select-speed");
    const chkInit = document.getElementById("chk-init");
    const chkFFT = document.getElementById("chk-fft");
    const chkAnnot = document.getElementById("chk-annot");

    if (btnPlay) {
      btnPlay.addEventListener("click", () => {
        state.playing = !state.playing;
        btnPlay.textContent = state.playing ? "⏸ Jeda Animasi" : "▶ Putar Animasi";
        if (state.playing) {
          requestAnimationFrame(animationLoop);
        }
      });
    }

    if (btnReset) {
      btnReset.addEventListener("click", () => {
        state.playing = false;
        if (btnPlay) btnPlay.textContent = "▶ Putar Animasi";
        state.t = 0.15;
        state.alpha = 0.01;
        state.lithoMode = "both";
        if (selectLitho) selectLitho.value = "both";
        updateSimulationView();
      });
    }

    if (sliderT) {
      sliderT.addEventListener("input", (e) => {
        state.t = parseFloat(e.target.value);
        updateSimulationView();
      });
    }

    if (sliderA) {
      sliderA.addEventListener("input", (e) => {
        state.alpha = parseFloat(e.target.value);
        updateSimulationView();
      });
    }

    document.querySelectorAll("[data-snap-t]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.playing = false;
        if (btnPlay) btnPlay.textContent = "▶ Putar Animasi";
        state.t = parseFloat(btn.getAttribute("data-snap-t"));
        updateSimulationView();
      });
    });

    document.querySelectorAll("[data-preset-alpha]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.alpha = parseFloat(btn.getAttribute("data-preset-alpha"));
        updateSimulationView();
      });
    });

    if (selectLitho) {
      selectLitho.addEventListener("change", (e) => {
        state.lithoMode = e.target.value;
        updateSimulationView();
      });
    }

    if (selectSpeed) {
      selectSpeed.addEventListener("change", (e) => {
        state.speed = parseFloat(e.target.value);
      });
    }

    if (chkInit) {
      chkInit.addEventListener("change", (e) => {
        state.showInit = e.target.checked;
        updateSimulationView();
      });
    }
    if (chkFFT) {
      chkFFT.addEventListener("change", (e) => {
        state.showFFT = e.target.checked;
        updateSimulationView();
      });
    }
    if (chkAnnot) {
      chkAnnot.addEventListener("change", (e) => {
        state.showAnnotations = e.target.checked;
        updateSimulationView();
      });
    }

    window.addEventListener("resize", () => updateSimulationView());

    // Tab Kode Simulasi
    const codePanes = document.querySelectorAll("[data-code-pane]");
    document.querySelectorAll("[data-code-tab]").forEach((tabBtn) => {
      tabBtn.addEventListener("click", () => {
        const target = tabBtn.getAttribute("data-code-tab");
        document.querySelectorAll("[data-code-tab]").forEach((b) =>
          b.classList.toggle("active", b === tabBtn)
        );
        codePanes.forEach((pane) => {
          pane.style.display = pane.getAttribute("data-code-pane") === target ? "block" : "none";
        });
      });
    });

    // Tombol Salin Kode
    document.querySelectorAll("[data-copy-target]").forEach((copyBtn) => {
      copyBtn.addEventListener("click", () => {
        const targetId = copyBtn.getAttribute("data-copy-target");
        const codeEl = document.getElementById(targetId);
        if (!codeEl) return;
        navigator.clipboard.writeText(codeEl.textContent).then(() => {
          const orig = copyBtn.textContent;
          copyBtn.textContent = "✓ Tersalin!";
          setTimeout(() => { copyBtn.textContent = orig; }, 1600);
        });
      });
    });

    // Lightbox klik gambar
    const lightbox = document.getElementById("lightbox-modal");
    const lightboxImg = document.getElementById("lightbox-img");
    const lightboxClose = document.getElementById("lightbox-close");
    document.querySelectorAll(".zoomable-fig").forEach((img) => {
      img.addEventListener("click", () => {
        if (!lightbox || !lightboxImg) return;
        lightboxImg.src = img.getAttribute("data-highres") || img.src;
        lightbox.classList.add("open");
      });
    });
    if (lightboxClose && lightbox) {
      lightboxClose.addEventListener("click", () => lightbox.classList.remove("open"));
      lightbox.addEventListener("click", (e) => {
        if (e.target === lightbox) lightbox.classList.remove("open");
      });
    }

    // Render KaTeX jika sudah termuat
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    }

    updateSimulationView();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initUI);
  } else {
    initUI();
  }
})();
