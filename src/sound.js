// Synthesized Web Audio API chess sound effects with mute toggle (zero external audio files)

const STORAGE_KEY = 'chess_assistant_muted';

class SoundManager {
  constructor() {
    this.ctx = null;
    this.muted = false;
    try {
      this.muted = localStorage.getItem(STORAGE_KEY) === 'true';
    } catch {
      this.muted = false;
    }
  }

  _ensureContext() {
    if (this.muted) return null;
    if (typeof window === 'undefined') return null;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  isMuted() {
    return this.muted;
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    try {
      localStorage.setItem(STORAGE_KEY, String(this.muted));
    } catch {
      // ignore storage errors
    }
    return this.muted;
  }

  toggleMute() {
    return this.setMuted(!this.muted);
  }

  _playTone(ctx, { type = 'sine', freqStart, freqEnd, duration, gainPeak = 0.2, startOffset = 0 }) {
    const now = ctx.currentTime + startOffset;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freqStart, now);
    if (freqEnd && freqEnd !== freqStart) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), now + duration);
    }
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.01);
  }

  _playNoiseBurst(ctx, { duration = 0.045, filterFreq = 1200, gainPeak = 0.14, startOffset = 0 }) {
    const now = ctx.currentTime + startOffset;
    const sampleCount = Math.max(1, Math.floor(ctx.sampleRate * duration));
    const buffer = ctx.createBuffer(1, sampleCount, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < sampleCount; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (sampleCount * 0.35));
    }

    const src = ctx.createBufferSource();
    src.buffer = buffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(filterFreq, now);
    filter.Q.setValueAtTime(1.4, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(gainPeak, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    src.start(now);
  }

  playMove() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    this._playNoiseBurst(ctx, { duration: 0.038, filterFreq: 950, gainPeak: 0.16 });
    this._playTone(ctx, { type: 'triangle', freqStart: 220, freqEnd: 110, duration: 0.065, gainPeak: 0.14 });
  }

  playCapture() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    this._playNoiseBurst(ctx, { duration: 0.06, filterFreq: 1650, gainPeak: 0.22 });
    this._playTone(ctx, { type: 'sawtooth', freqStart: 300, freqEnd: 95, duration: 0.085, gainPeak: 0.14 });
    this._playTone(ctx, { type: 'triangle', freqStart: 150, freqEnd: 65, duration: 0.09, gainPeak: 0.16, startOffset: 0.015 });
  }

  playCheck() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    this._playTone(ctx, { type: 'triangle', freqStart: 660, freqEnd: 620, duration: 0.11, gainPeak: 0.16 });
    this._playTone(ctx, { type: 'sine', freqStart: 880, freqEnd: 840, duration: 0.16, gainPeak: 0.15, startOffset: 0.075 });
  }

  playCastle() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    this._playNoiseBurst(ctx, { duration: 0.035, filterFreq: 900, gainPeak: 0.14, startOffset: 0 });
    this._playTone(ctx, { type: 'triangle', freqStart: 210, freqEnd: 115, duration: 0.055, gainPeak: 0.12, startOffset: 0 });
    this._playNoiseBurst(ctx, { duration: 0.04, filterFreq: 1150, gainPeak: 0.16, startOffset: 0.085 });
    this._playTone(ctx, { type: 'triangle', freqStart: 260, freqEnd: 140, duration: 0.065, gainPeak: 0.13, startOffset: 0.085 });
  }

  playPromote() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    this._playTone(ctx, { type: 'sine', freqStart: 523.25, freqEnd: 523.25, duration: 0.09, gainPeak: 0.14, startOffset: 0 });
    this._playTone(ctx, { type: 'sine', freqStart: 659.25, freqEnd: 659.25, duration: 0.09, gainPeak: 0.14, startOffset: 0.07 });
    this._playTone(ctx, { type: 'sine', freqStart: 783.99, freqEnd: 783.99, duration: 0.18, gainPeak: 0.16, startOffset: 0.14 });
  }

  playGameOver() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    this._playTone(ctx, { type: 'triangle', freqStart: 440, freqEnd: 440, duration: 0.25, gainPeak: 0.13, startOffset: 0 });
    this._playTone(ctx, { type: 'triangle', freqStart: 554.37, freqEnd: 554.37, duration: 0.28, gainPeak: 0.12, startOffset: 0.11 });
    this._playTone(ctx, { type: 'sine', freqStart: 659.25, freqEnd: 659.25, duration: 0.42, gainPeak: 0.14, startOffset: 0.22 });
  }

  playForMove(move, status) {
    if (status?.isOver) {
      this.playGameOver();
      return;
    }
    if (status?.inCheck) {
      this.playCheck();
      return;
    }
    if (!move) {
      this.playMove();
      return;
    }
    const flags = String(move.flags || '');
    if (move.promotion || flags.includes('p')) {
      this.playPromote();
    } else if (flags.includes('k') || flags.includes('q') || move.san === 'O-O' || move.san === 'O-O-O') {
      this.playCastle();
    } else if (move.captured || flags.includes('c') || flags.includes('e')) {
      this.playCapture();
    } else {
      this.playMove();
    }
  }
}

export const sound = new SoundManager();
export { SoundManager };
