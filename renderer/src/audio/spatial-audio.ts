export interface SpatialSoundOptions {
  position?: readonly [number, number, number];
  volume?: number;
  playbackRate?: number;
  refDistance?: number;
  maxDistance?: number;
}

/**
 * Lightweight Web Audio API 3D HRTF spatial audio engine.
 * Game layers can load AudioBuffers or synthesize procedural test clicks/impacts without coupling game concepts into the engine.
 */
export class SpatialAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private readonly buffers = new Map<string, AudioBuffer>();

  private ensureContext(): AudioContext | null {
    if (typeof AudioContext === 'undefined') return null;
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.8;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  registerBuffer(id: string, buffer: AudioBuffer): void {
    this.buffers.set(id, buffer);
  }

  async decodeAndRegister(id: string, data: ArrayBuffer): Promise<AudioBuffer | null> {
    const ctx = this.ensureContext();
    if (!ctx) return null;
    const decoded = await ctx.decodeAudioData(data.slice(0));
    this.buffers.set(id, decoded);
    return decoded;
  }

  updateListener(
    posX: number,
    posY: number,
    posZ: number,
    forwardX: number,
    forwardY: number,
    forwardZ: number,
    upX = 0,
    upY = 1,
    upZ = 0,
  ): void {
    if (!this.ctx) return;
    const l = this.ctx.listener;
    l.positionX.value = posX;
    l.positionY.value = posY;
    l.positionZ.value = posZ;
    l.forwardX.value = forwardX;
    l.forwardY.value = forwardY;
    l.forwardZ.value = forwardZ;
    l.upX.value = upX;
    l.upY.value = upY;
    l.upZ.value = upZ;
  }

  playBuffer(id: string, options: SpatialSoundOptions = {}): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    const buf = this.buffers.get(id);
    if (!buf) return;

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = options.playbackRate ?? 1.0;

    const gain = ctx.createGain();
    gain.gain.value = options.volume ?? 1.0;

    if (options.position) {
      const panner = ctx.createPanner();
      panner.panningModel = 'HRTF';
      panner.distanceModel = 'inverse';
      panner.refDistance = options.refDistance ?? 1.5;
      panner.maxDistance = options.maxDistance ?? 80;
      panner.positionX.value = options.position[0];
      panner.positionY.value = options.position[1];
      panner.positionZ.value = options.position[2];

      src.connect(panner);
      panner.connect(gain);
    } else {
      src.connect(gain);
    }

    gain.connect(this.masterGain);
    src.start();
  }

  /** Plays a short synthesized transient impulse (ideal for sandbox timeline / impact verification without external audio files). */
  playProceduralTone(
    frequencyHz = 520,
    durationSec = 0.06,
    options: SpatialSoundOptions = {},
  ): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(frequencyHz, now);
    osc.frequency.exponentialRampToValueAtTime(Math.max(60, frequencyHz * 0.35), now + durationSec);

    const gain = ctx.createGain();
    const vol = options.volume ?? 0.25;
    gain.gain.setValueAtTime(vol, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + durationSec);

    if (options.position) {
      const panner = ctx.createPanner();
      panner.panningModel = 'HRTF';
      panner.refDistance = options.refDistance ?? 1.5;
      panner.positionX.value = options.position[0];
      panner.positionY.value = options.position[1];
      panner.positionZ.value = options.position[2];
      osc.connect(panner);
      panner.connect(gain);
    } else {
      osc.connect(gain);
    }

    gain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + durationSec);
  }

  dispose(): void {
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
      this.masterGain = null;
    }
  }
}
