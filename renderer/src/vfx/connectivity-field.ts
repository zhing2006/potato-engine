import type { VoxelVolume } from '@potato-engine/core';
import {
  brickMinimumDistances,
  CONNECTIVITY_UNREACHED,
  type ConnectivityInput,
  computeConnectivity,
} from './connectivity.ts';
import type {
  ConnectivityWorkerRequest,
  ConnectivityWorkerResponse,
} from './connectivity-worker.ts';

/** Resolution of the time a cell became connected at, per second of the effect's age. */
export const CONNECTIVITY_TICKS_PER_SECOND = 60;

/** What the cells of a growing volume know about the air joining them to the point it grows from. */
export interface ConnectivityFieldData {
  /** Changes whenever `cells` does. */
  readonly version: number;
  /**
   * Per cell of the box, x fastest: its distance in the low 16 bits (see `computeConnectivity`); in the high
   * 16, 0 for a cell connected from the start, else the age at which it became connected in
   * `CONNECTIVITY_TICKS_PER_SECOND`ths of a second, plus one.
   */
  readonly cells: Uint32Array;
  /** Smallest distance of the cells of each 8x8x8 brick of the box, bricks x fastest. */
  readonly brickMin: Uint16Array;
}

/** The connectivity of one growing volume's box: filled in a Worker, refilled when the world in it changes. */
export class ConnectivityField {
  /** Null until the first fill comes back. */
  data: ConnectivityFieldData | null = null;
  disposed = false;
  /** The world changed in the box since the last fill was asked for. */
  dirty = true;
  /** Effect age at the earliest change not yet filled in; newly connected cells fade in from then. */
  changeAge = 0;
  /** Job of the fill on its way, or 0. */
  pendingJob = 0;

  /**
   * @param originVoxel Lowest corner of the box in voxels of the world.
   * @param dims Cells (voxels) of the box.
   * @param seed Cell of the box the volume grows from.
   * @param maxUnits Distance past which cells are left unreached.
   */
  constructor(
    readonly originVoxel: readonly [number, number, number],
    readonly dims: readonly [number, number, number],
    readonly seed: readonly [number, number, number],
    readonly maxUnits: number,
  ) {}

  /** Whether the box overlaps the inclusive brick bounds of a change to the world (bricks of 8 voxels). */
  overlapsBricks(bounds: readonly [number, number, number, number, number, number]): boolean {
    for (let a = 0; a < 3; a++) {
      const lo = Math.floor(this.originVoxel[a] / 8);
      const hi = Math.floor((this.originVoxel[a] + this.dims[a] - 1) / 8);
      if (hi < bounds[a] || lo > bounds[a + 3]) return false;
    }
    return true;
  }
}

/**
 * Fills connectivity fields in a Worker (synchronously where there is none). A field has at most one fill on
 * its way; the world changing meanwhile marks it dirty, and that fill's result, made from a world that no longer
 * is, gets dropped and asked for again.
 */
export class ConnectivityService {
  private worker: Worker | null | undefined;
  private nextJob = 1;
  private nextVersion = 1;
  private readonly jobs = new Map<number, { field: ConnectivityField; age: number }>();

  /** Starts a fill of the field's box from the world as it is now; `age` is the effect's age at the change. */
  request(field: ConnectivityField, volume: VoxelVolume): void {
    const input: ConnectivityInput = {
      solid: volume.readSolidMask(...field.originVoxel, ...field.dims),
      dims: field.dims,
      seed: field.seed,
      maxUnits: field.maxUnits,
    };
    const jobId = this.nextJob++;
    this.jobs.set(jobId, { field, age: field.changeAge });
    field.pendingJob = jobId;
    field.dirty = false;
    const worker = this.getWorker();
    if (worker) {
      const message: ConnectivityWorkerRequest = { jobId, input };
      worker.postMessage(message, [input.solid.buffer]);
    } else {
      const distances = computeConnectivity(input);
      this.finish(jobId, distances, brickMinimumDistances(distances, input.dims));
    }
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.jobs.clear();
  }

  private getWorker(): Worker | null {
    if (this.worker !== undefined) return this.worker;
    this.worker = null;
    if (typeof Worker === 'undefined') return null;
    try {
      const worker = new Worker(new URL('./connectivity-worker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (ev: MessageEvent<ConnectivityWorkerResponse>) =>
        this.finish(ev.data.jobId, ev.data.distances, ev.data.brickMin);
      this.worker = worker;
    } catch {
      // Filled on the main thread instead
    }
    return this.worker;
  }

  private finish(jobId: number, distances: Uint16Array, brickMin: Uint16Array): void {
    const job = this.jobs.get(jobId);
    this.jobs.delete(jobId);
    if (!job) return;
    const { field } = job;
    if (field.disposed || field.pendingJob !== jobId) return;
    field.pendingJob = 0;
    // The world changed since this fill was asked for: it is asked for again on the next update
    if (field.dirty) return;

    const prev = field.data?.cells ?? null;
    const tick =
      Math.min(0xfffe, Math.max(0, Math.round(job.age * CONNECTIVITY_TICKS_PER_SECOND))) + 1;
    const cells = new Uint32Array(distances.length);
    for (let i = 0; i < distances.length; i++) {
      const d = distances[i];
      if (d === CONNECTIVITY_UNREACHED || prev === null) {
        cells[i] = d;
        continue;
      }
      const before = prev[i];
      const connectedAt = (before & 0xffff) !== CONNECTIVITY_UNREACHED ? before >>> 16 : tick;
      cells[i] = (d | (connectedAt << 16)) >>> 0;
    }
    field.data = {
      version: this.nextVersion++,
      cells,
      brickMin,
    };
  }
}
