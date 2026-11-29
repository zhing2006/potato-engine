import type { WebGPURenderer } from 'three/webgpu';

/** Smoothed GPU time of each labelled group of passes, in milliseconds. */
export type GpuPassTimings = Record<string, number>;

interface FrameSegment {
  label: string;
  /** Per-frame render and compute call counts when the segment began; its passes are numbered above these. */
  renderFrom: number;
  computeFrom: number;
}

interface TimestampPool {
  timestamps: Map<string, number>;
}

interface TimestampBackend {
  trackTimestamp?: boolean;
  timestampQueryPool?: Partial<Record<'render' | 'compute', TimestampPool>>;
}

const PASS_TYPES = ['render', 'compute'] as const;
/**
 * Frames timed before their timestamps are read back. The renderer's query pool is of a fixed size and a
 * readback takes a while, so timing every frame would overrun the pool at a high frame rate.
 */
const FRAMES_PER_BATCH = 16;
const SMOOTHING = 0.1;

/**
 * Attributes the per-pass GPU timestamps the renderer collects (WebGPU `timestamp-query`) to labelled groups of
 * passes. The renderer names each pass by its type, its call number within the frame and the frame number, so a
 * group is the range of call numbers issued between two `mark` calls. Frames are timed in batches: timestamps
 * are only written while a batch is open, then read back, and the next batch opens once they have arrived.
 */
export class GpuPassTimer {
  /** False when the renderer was created without `trackTimestamp` or the device lacks `timestamp-query`. */
  readonly supported: boolean;

  private readonly backend: TimestampBackend;
  private readonly batch = new Map<number, FrameSegment[]>();
  private currentSegments: FrameSegment[] | null = null;
  private readonly smoothed = new Map<string, number>();
  private resolving = false;

  constructor(private readonly renderer: WebGPURenderer) {
    this.backend = renderer.backend as unknown as TimestampBackend;
    this.supported = this.backend.trackTimestamp === true;
  }

  /** Starts a frame; passes issued before the first `mark` are not attributed. */
  beginFrame(): void {
    if (!this.supported || this.resolving) return;
    this.backend.trackTimestamp = true;
    this.currentSegments = [];
    this.batch.set(this.renderer.info.frame, this.currentSegments);
  }

  /** Passes issued from here to the next `mark` (or `endFrame`) count toward `label`. */
  mark(label: string): void {
    if (!this.currentSegments) return;
    this.currentSegments.push({
      label,
      renderFrom: this.renderer.info.render.frameCalls,
      computeFrom: this.renderer.info.compute.frameCalls,
    });
  }

  /** Ends the frame; once a batch of frames is complete, reads their timestamps back. */
  endFrame(): void {
    if (!this.currentSegments) return;
    this.mark('');
    this.currentSegments = null;
    if (this.batch.size < FRAMES_PER_BATCH) return;

    this.resolving = true;
    // The renderer only resolves while tracking is on; no timestamp is written until the next batch opens
    const pending = Promise.all(
      PASS_TYPES.map((type) => this.renderer.resolveTimestampsAsync(type)),
    );
    this.backend.trackTimestamp = false;
    pending
      .then(() => this.collect())
      .catch(() => {})
      .finally(() => {
        this.batch.clear();
        this.resolving = false;
      });
  }

  /** Smoothed milliseconds per label; empty until the first readback arrives. */
  get timings(): GpuPassTimings {
    return Object.fromEntries(this.smoothed);
  }

  private collect(): void {
    const pools = this.backend.timestampQueryPool;
    if (!pools) return;

    // frame -> label -> milliseconds, and how many passes of the frame were read back
    const perFrame = new Map<number, { labels: Map<string, number>; passes: number }>();
    for (const type of PASS_TYPES) {
      const pool = pools[type];
      if (!pool) continue;
      for (const [uid, durationMs] of pool.timestamps) {
        const match = /^[rc]:(\d+):.*:f(\d+)$/.exec(uid);
        if (!match) continue;
        const call = Number(match[1]);
        const frame = Number(match[2]);
        const segments = this.batch.get(frame);
        if (!segments) continue;
        let entry = perFrame.get(frame);
        if (!entry) {
          entry = { labels: new Map(), passes: 0 };
          perFrame.set(frame, entry);
        }
        entry.passes++;
        let label = '';
        for (const segment of segments) {
          const from = type === 'render' ? segment.renderFrom : segment.computeFrom;
          if (call <= from) break;
          label = segment.label;
        }
        if (label !== '') entry.labels.set(label, (entry.labels.get(label) ?? 0) + durationMs);
      }
    }

    for (const [frame, { labels, passes }] of perFrame) {
      const segments = this.batch.get(frame) ?? [];
      // The closing segment holds the frame's call counts; a frame with passes missing would read too low
      const end = segments[segments.length - 1];
      if (!end || passes !== end.renderFrom + end.computeFrom) continue;

      const known = new Set(this.smoothed.keys());
      for (const segment of segments) {
        if (segment.label !== '') known.add(segment.label);
      }
      // A label that ran no pass this frame, or was not marked at all, counts as zero
      for (const label of known) {
        const ms = labels.get(label) ?? 0;
        const previous = this.smoothed.get(label);
        this.smoothed.set(
          label,
          previous === undefined ? ms : previous + (ms - previous) * SMOOTHING,
        );
      }
    }
  }
}
