import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_SIZE,
  BRICK_U32_COUNT,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_MIXED,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  encodeMixedCell,
  encodeSolidCell,
  MACRO_BRICK_SIZE,
  MACRO_MASK,
  MACRO_SHIFT,
  MAX_GPU_BRICKS,
} from '../constants.ts';

export interface VoxelVolumeOptions {
  sizeX: number;
  sizeY: number;
  sizeZ: number;
  /** Meshing chunk size in voxels (16 or 32, default 32). */
  chunkSize?: 16 | 32;
  /** Initial allocated brick slots in pool (grows on demand up to maxBricks). */
  initialBrickCapacity?: number;
  /** Upper ceiling on allocated mixed bricks (defaults to MAX_GPU_BRICKS). */
  maxBricks?: number;
  /** Optional local voxel offset so detached islands preserve exact texture UV alignment! */
  uvOriginVoxel?: readonly [number, number, number];
}

export interface DirtyVolumeState {
  dirtyBrickIndices: number[];
  dirtyBrickSlots: number[];
  dirtyMacroIndices: number[];
  /** Inclusive brick bounds `[minBX, minBY, minBZ, maxBX, maxBY, maxBZ]` of all edited bricks, including in-place mixed-brick edits. */
  dirtyBoundsBrick: [number, number, number, number, number, number] | null;
  brickPoolResized: boolean;
}

/**
 * Collects where a `VoxelVolume` changed since it was last read (see `VoxelVolume.trackEdits`). Independent of
 * the dirty state the renderer's GPU sync consumes, so any number of readers can follow the same volume.
 */
export class VoxelEditTracker {
  private minBX = 0x7fffffff;
  private minBY = 0x7fffffff;
  private minBZ = 0x7fffffff;
  private maxBX = -1;
  private maxBY = -1;
  private maxBZ = -1;

  /** Inclusive brick bounds `[minBX, minBY, minBZ, maxBX, maxBY, maxBZ]` of the changes since the last call. */
  take(): [number, number, number, number, number, number] | null {
    if (this.maxBX < this.minBX) return null;
    const out: [number, number, number, number, number, number] = [
      this.minBX,
      this.minBY,
      this.minBZ,
      this.maxBX,
      this.maxBY,
      this.maxBZ,
    ];
    this.minBX = this.minBY = this.minBZ = 0x7fffffff;
    this.maxBX = this.maxBY = this.maxBZ = -1;
    return out;
  }

  /** @internal Called by the volume for each changed brick. */
  note(bx: number, by: number, bz: number): void {
    if (bx < this.minBX) this.minBX = bx;
    if (by < this.minBY) this.minBY = by;
    if (bz < this.minBZ) this.minBZ = bz;
    if (bx > this.maxBX) this.maxBX = bx;
    if (by > this.maxBY) this.maxBY = by;
    if (bz > this.maxBZ) this.maxBZ = bz;
  }
}

/** Brick-cached read-only cursor for local neighborhood traversals; valid until the volume is mutated. */
export interface VoxelReadCursor {
  get(x: number, y: number, z: number): number;
}

export class VoxelVolume {
  readonly sizeX: number;
  readonly sizeY: number;
  readonly sizeZ: number;

  readonly bricksX: number;
  readonly bricksY: number;
  readonly bricksZ: number;

  readonly macrosX: number;
  readonly macrosY: number;
  readonly macrosZ: number;

  readonly chunkSize: 16 | 32;
  readonly chunkShift: number;
  readonly chunksX: number;
  readonly chunksY: number;
  readonly chunksZ: number;

  readonly maxBricks: number;
  private _uvOriginVoxel: readonly [number, number, number];

  /** Top-level indirection grid: bricksX * bricksY * bricksZ uint32 entries. */
  readonly indirection: Uint32Array;
  /** Coarse 4x4x4-brick occupancy bitmask: 2 x uint32 [lo32, hi32] per macro cell. */
  readonly macroMask: Uint32Array;

  private poolBuffer: ArrayBuffer;
  brickPool16: Uint16Array;
  brickPool32: Uint32Array;

  private brickCapacity: number;
  private nextSlot = 0;
  private readonly freeSlots: number[] = [];
  private activeMixedBricks = 0;

  private readonly dirtyBricks = new Set<number>();
  private readonly dirtyBrickSlots = new Set<number>();
  private readonly dirtyMacros = new Set<number>();
  private dirtyMinBX = 0x7fffffff;
  private dirtyMinBY = 0x7fffffff;
  private dirtyMinBZ = 0x7fffffff;
  private dirtyMaxBX = -1;
  private dirtyMaxBY = -1;
  private dirtyMaxBZ = -1;
  private readonly dirtyChunkMask: Uint8Array;
  private readonly dirtyChunkList: number[] = [];
  private _editVersion = 0;
  private readonly editTrackers: VoxelEditTracker[] = [];
  private poolResizedSinceSync = false;
  private batchActive = false;
  private batchTouchedBits: Uint32Array | null = null;
  private batchTouchedList: Int32Array | null = null;
  private batchTouchedCount = 0;

  constructor(options: VoxelVolumeOptions) {
    this.chunkSize = options.chunkSize ?? 32;
    this.chunkShift = this.chunkSize === 16 ? 4 : 5;

    this.bricksX = Math.max(1, Math.ceil(options.sizeX / BRICK_SIZE));
    this.bricksY = Math.max(1, Math.ceil(options.sizeY / BRICK_SIZE));
    this.bricksZ = Math.max(1, Math.ceil(options.sizeZ / BRICK_SIZE));

    this.sizeX = this.bricksX * BRICK_SIZE;
    this.sizeY = this.bricksY * BRICK_SIZE;
    this.sizeZ = this.bricksZ * BRICK_SIZE;

    this.macrosX = Math.ceil(this.bricksX / MACRO_BRICK_SIZE);
    this.macrosY = Math.ceil(this.bricksY / MACRO_BRICK_SIZE);
    this.macrosZ = Math.ceil(this.bricksZ / MACRO_BRICK_SIZE);

    this.chunksX = Math.ceil(this.sizeX / this.chunkSize);
    this.chunksY = Math.ceil(this.sizeY / this.chunkSize);
    this.chunksZ = Math.ceil(this.sizeZ / this.chunkSize);

    this.maxBricks = options.maxBricks ?? MAX_GPU_BRICKS;
    this._uvOriginVoxel = options.uvOriginVoxel ?? [0, 0, 0];

    this.indirection = new Uint32Array(this.bricksX * this.bricksY * this.bricksZ);
    this.macroMask = new Uint32Array(this.macrosX * this.macrosY * this.macrosZ * 2);
    this.dirtyChunkMask = new Uint8Array(this.chunksX * this.chunksY * this.chunksZ);

    this.brickCapacity = Math.min(
      this.maxBricks,
      Math.max(16, options.initialBrickCapacity ?? 256),
    );
    this.poolBuffer = new ArrayBuffer(this.brickCapacity * BRICK_VOXEL_COUNT * 2);
    this.brickPool16 = new Uint16Array(this.poolBuffer);
    this.brickPool32 = new Uint32Array(this.poolBuffer);
  }

  /** Goes up by one with every change to a voxel, so a reader can tell whether the volume changed. */
  get editVersion(): number {
    return this._editVersion;
  }

  /** Starts collecting where the volume changes, for a reader that looks every so often. */
  trackEdits(): VoxelEditTracker {
    const tracker = new VoxelEditTracker();
    this.editTrackers.push(tracker);
    return tracker;
  }

  untrackEdits(tracker: VoxelEditTracker): void {
    const i = this.editTrackers.indexOf(tracker);
    if (i >= 0) this.editTrackers.splice(i, 1);
  }

  get allocatedBrickSlots(): number {
    return this.activeMixedBricks;
  }

  get currentBrickCapacity(): number {
    return this.brickCapacity;
  }

  /** Voxel offset added to local coordinates when computing tiled texture UVs. */
  get uvOriginVoxel(): readonly [number, number, number] {
    return this._uvOriginVoxel;
  }

  inBounds(x: number, y: number, z: number): boolean {
    return x >= 0 && y >= 0 && z >= 0 && x < this.sizeX && y < this.sizeY && z < this.sizeZ;
  }

  brickIndex(bx: number, by: number, bz: number): number {
    return bx + this.bricksX * (by + this.bricksY * bz);
  }

  macroIndex(mx: number, my: number, mz: number): number {
    return mx + this.macrosX * (my + this.macrosY * mz);
  }

  chunkIndex(cx: number, cy: number, cz: number): number {
    return cx + this.chunksX * (cy + this.chunksY * cz);
  }

  decodeChunkIndex(index: number): [number, number, number] {
    const cx = index % this.chunksX;
    const rem = (index - cx) / this.chunksX;
    const cy = rem % this.chunksY;
    const cz = (rem - cy) / this.chunksY;
    return [cx, cy, cz];
  }

  getVoxel(x: number, y: number, z: number): number {
    if (x < 0 || y < 0 || z < 0 || x >= this.sizeX || y >= this.sizeY || z >= this.sizeZ) {
      return AIR_MATERIAL_ID;
    }
    const bx = x >>> BRICK_SHIFT;
    const by = y >>> BRICK_SHIFT;
    const bz = z >>> BRICK_SHIFT;
    const entry = this.indirection[this.brickIndex(bx, by, bz)];
    if (entry === 0) return AIR_MATERIAL_ID;

    const kind = decodeCellKind(entry);
    if (kind === CELL_SOLID) {
      return decodeCellValue(entry);
    }
    const slot = decodeCellValue(entry);
    const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
    return this.brickPool16[slot * BRICK_VOXEL_COUNT + localIdx];
  }

  /**
   * 1 for each voxel that is not air in the box of `nx * ny * nz` voxels from (`minX`, `minY`, `minZ`), x fastest;
   * outside the volume counts as air. Goes brick by brick, so an empty brick costs nothing and a uniform one a
   * fill per row: a large box of mostly air or solid ground reads in a fraction of the time per-voxel reads take.
   */
  readSolidMask(
    minX: number,
    minY: number,
    minZ: number,
    nx: number,
    ny: number,
    nz: number,
  ): Uint8Array {
    const out = new Uint8Array(nx * ny * nz);
    const x0 = Math.max(0, minX);
    const y0 = Math.max(0, minY);
    const z0 = Math.max(0, minZ);
    const x1 = Math.min(this.sizeX, minX + nx);
    const y1 = Math.min(this.sizeY, minY + ny);
    const z1 = Math.min(this.sizeZ, minZ + nz);
    if (x0 >= x1 || y0 >= y1 || z0 >= z1) return out;
    const pool = this.brickPool16;
    for (let bz = z0 >>> BRICK_SHIFT; bz <= (z1 - 1) >>> BRICK_SHIFT; bz++) {
      const zs = Math.max(z0, bz << BRICK_SHIFT);
      const ze = Math.min(z1, (bz + 1) << BRICK_SHIFT);
      for (let by = y0 >>> BRICK_SHIFT; by <= (y1 - 1) >>> BRICK_SHIFT; by++) {
        const ys = Math.max(y0, by << BRICK_SHIFT);
        const ye = Math.min(y1, (by + 1) << BRICK_SHIFT);
        for (let bx = x0 >>> BRICK_SHIFT; bx <= (x1 - 1) >>> BRICK_SHIFT; bx++) {
          const entry = this.indirection[this.brickIndex(bx, by, bz)];
          if (entry === CELL_EMPTY) continue;
          const xs = Math.max(x0, bx << BRICK_SHIFT);
          const xe = Math.min(x1, (bx + 1) << BRICK_SHIFT);
          const uniform = decodeCellKind(entry) === CELL_SOLID;
          if (uniform && decodeCellValue(entry) === AIR_MATERIAL_ID) continue;
          const base = uniform ? 0 : decodeCellValue(entry) * BRICK_VOXEL_COUNT;
          for (let z = zs; z < ze; z++) {
            for (let y = ys; y < ye; y++) {
              const row = xs - minX + nx * (y - minY + ny * (z - minZ));
              if (uniform) {
                out.fill(1, row, row + (xe - xs));
                continue;
              }
              const local = base + (((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6));
              for (let x = xs; x < xe; x++) {
                if (pool[local + (x & BRICK_MASK)] !== AIR_MATERIAL_ID) out[row + (x - xs)] = 1;
              }
            }
          }
        }
      }
    }
    return out;
  }

  /**
   * Creates a brick-cached read cursor for high-frequency local scans (e.g. connectivity DFS).
   * Valid while the volume is not mutated.
   */
  createReadCursor(): VoxelReadCursor {
    const sx = this.sizeX;
    const sy = this.sizeY;
    const sz = this.sizeZ;
    const bricksX = this.bricksX;
    const bricksY = this.bricksY;
    const indirection = this.indirection;
    const brickPool16 = this.brickPool16;
    let lastBIdx = -1;
    let lastKind = CELL_EMPTY;
    let lastValue = AIR_MATERIAL_ID;

    return {
      get(x: number, y: number, z: number): number {
        if (x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz) {
          return AIR_MATERIAL_ID;
        }
        const bIdx =
          (x >>> BRICK_SHIFT) + bricksX * ((y >>> BRICK_SHIFT) + bricksY * (z >>> BRICK_SHIFT));
        if (bIdx !== lastBIdx) {
          lastBIdx = bIdx;
          const entry = indirection[bIdx];
          if (entry === CELL_EMPTY) {
            lastKind = CELL_EMPTY;
            lastValue = AIR_MATERIAL_ID;
          } else {
            lastKind = entry >>> 30;
            lastValue =
              lastKind === CELL_SOLID
                ? entry & 0x3fffffff
                : (entry & 0x3fffffff) * BRICK_VOXEL_COUNT;
          }
        }
        if (lastKind === CELL_EMPTY) return AIR_MATERIAL_ID;
        if (lastKind === CELL_SOLID) return lastValue;
        const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
        return brickPool16[lastValue + localIdx];
      },
    };
  }

  setVoxel(x: number, y: number, z: number, materialId: number): boolean {
    if (x < 0 || y < 0 || z < 0 || x >= this.sizeX || y >= this.sizeY || z >= this.sizeZ) {
      return false;
    }
    const mat = materialId & 0xffff;
    const bx = x >>> BRICK_SHIFT;
    const by = y >>> BRICK_SHIFT;
    const bz = z >>> BRICK_SHIFT;
    const bIdx = this.brickIndex(bx, by, bz);
    const entry = this.indirection[bIdx];
    const kind = decodeCellKind(entry);

    if (kind === CELL_EMPTY) {
      if (mat === AIR_MATERIAL_ID) return false;
      const slot = this.allocSlot();
      const base = slot * BRICK_VOXEL_COUNT;
      this.brickPool32.fill(0, slot * BRICK_U32_COUNT, (slot + 1) * BRICK_U32_COUNT);
      const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
      this.brickPool16[base + localIdx] = mat;
      this.indirection[bIdx] = encodeMixedCell(slot);
      this.setMacroBit(bx, by, bz, true);
      this.dirtyBricks.add(bIdx);
      this.dirtyBrickSlots.add(slot);
      this.markDirtyBrickBounds(bx, by, bz);
      this.markChunksForVoxel(x, y, z);
      return true;
    }

    if (kind === CELL_SOLID) {
      const prevMat = decodeCellValue(entry);
      if (prevMat === mat) return false;
      const slot = this.allocSlot();
      const base = slot * BRICK_VOXEL_COUNT;
      this.brickPool16.fill(prevMat, base, base + BRICK_VOXEL_COUNT);
      const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
      this.brickPool16[base + localIdx] = mat;
      this.indirection[bIdx] = encodeMixedCell(slot);
      this.dirtyBricks.add(bIdx);
      this.dirtyBrickSlots.add(slot);
      this.markDirtyBrickBounds(bx, by, bz);
      this.markChunksForVoxel(x, y, z);
      return true;
    }

    // CELL_MIXED
    const slot = decodeCellValue(entry);
    const base = slot * BRICK_VOXEL_COUNT;
    const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
    const prevMat = this.brickPool16[base + localIdx];
    if (prevMat === mat) return false;
    this.brickPool16[base + localIdx] = mat;
    this.dirtyBrickSlots.add(slot);
    this.markDirtyBrickBounds(bx, by, bz);
    this.markChunksForVoxel(x, y, z);

    // Opportunistic collapse when clearing or potentially homogenizing
    if (this.batchActive) {
      this.touchBatchBrick(bIdx);
    } else {
      this.tryCollapseMixedBrick(bx, by, bz, bIdx, slot);
    }
    return true;
  }

  private markDirtyBrickBounds(bx: number, by: number, bz: number): void {
    this._editVersion++;
    for (const tracker of this.editTrackers) tracker.note(bx, by, bz);
    if (bx < this.dirtyMinBX) this.dirtyMinBX = bx;
    if (by < this.dirtyMinBY) this.dirtyMinBY = by;
    if (bz < this.dirtyMinBZ) this.dirtyMinBZ = bz;
    if (bx > this.dirtyMaxBX) this.dirtyMaxBX = bx;
    if (by > this.dirtyMaxBY) this.dirtyMaxBY = by;
    if (bz > this.dirtyMaxBZ) this.dirtyMaxBZ = bz;
  }

  private ensureBatchTouched(): Uint32Array {
    if (!this.batchTouchedBits) {
      this.batchTouchedBits = new Uint32Array((this.indirection.length + 31) >>> 5);
      this.batchTouchedList = new Int32Array(256);
    }
    return this.batchTouchedBits;
  }

  private pushBatchTouched(bIdx: number): void {
    let list = this.batchTouchedList!;
    if (this.batchTouchedCount === list.length) {
      const next = new Int32Array(list.length * 2);
      next.set(list);
      this.batchTouchedList = next;
      list = next;
    }
    list[this.batchTouchedCount++] = bIdx;
  }

  private touchBatchBrick(bIdx: number): void {
    const bits = this.ensureBatchTouched();
    const word = bIdx >>> 5;
    const bit = (1 << (bIdx & 31)) >>> 0;
    if ((bits[word] & bit) === 0) {
      bits[word] |= bit;
      this.pushBatchTouched(bIdx);
    }
  }

  private markChunkDirty(cIdx: number): void {
    if (this.dirtyChunkMask[cIdx] === 0) {
      this.dirtyChunkMask[cIdx] = 1;
      this.dirtyChunkList.push(cIdx);
    }
  }

  /**
   * Runs many `setVoxel` calls as one batch: the "did this mixed brick become uniform?" scan (512 reads)
   * runs once per touched brick afterwards instead of once per voxel. Final contents are identical.
   */
  batchEdit<T>(edit: () => T): T {
    if (this.batchActive) return edit();
    this.batchActive = true;
    try {
      return edit();
    } finally {
      this.collapseBatchTouchedBricks();
      this.batchActive = false;
    }
  }

  private collapseBatchTouchedBricks(): void {
    const count = this.batchTouchedCount;
    if (count === 0) return;
    const bits = this.batchTouchedBits!;
    const list = this.batchTouchedList!;
    const bricksX = this.bricksX;
    const bricksY = this.bricksY;
    for (let i = 0; i < count; i++) {
      const bIdx = list[i];
      bits[bIdx >>> 5] &= ~(1 << (bIdx & 31));
      const bx = bIdx % bricksX;
      const rem = (bIdx - bx) / bricksX;
      const by = rem % bricksY;
      this.tryCollapseMixedBrick(bx, by, (rem - by) / bricksY, bIdx);
    }
    this.batchTouchedCount = 0;
  }

  private isBrickOnChunkBoundary(bx: number, by: number, bz: number): boolean {
    const chunkMask = this.chunkSize - 1;
    const minX = bx << BRICK_SHIFT;
    const minY = by << BRICK_SHIFT;
    const minZ = bz << BRICK_SHIFT;
    return (
      ((minX & chunkMask) === 0 && minX > 0) ||
      (((minX + BRICK_MASK) & chunkMask) === chunkMask && minX + BRICK_SIZE < this.sizeX) ||
      ((minY & chunkMask) === 0 && minY > 0) ||
      (((minY + BRICK_MASK) & chunkMask) === chunkMask && minY + BRICK_SIZE < this.sizeY) ||
      ((minZ & chunkMask) === 0 && minZ > 0) ||
      (((minZ + BRICK_MASK) & chunkMask) === chunkMask && minZ + BRICK_SIZE < this.sizeZ)
    );
  }

  /**
   * Batch-clears a list of voxels to air while preserving all VoxelVolume invariants
   * (indirection, macroMask, dirty sets, chunk neighbor boundaries, and mixed brick collapse).
   */
  clearVoxelsBatch(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    zs: ArrayLike<number>,
    length: number,
  ): void {
    if (length <= 0) return;

    const sx = this.sizeX;
    const sy = this.sizeY;
    const sz = this.sizeZ;
    const bricksX = this.bricksX;
    const bricksY = this.bricksY;
    const chunkShift = this.chunkShift;
    const chunkMask = this.chunkSize - 1;
    const indirection = this.indirection;
    let pool16 = this.brickPool16;

    const ownBatch = !this.batchActive;
    if (ownBatch) this.batchActive = true;
    const bits = this.ensureBatchTouched();

    let lastBIdx = -1;
    let lastKind = CELL_EMPTY;
    let lastSlot = 0;
    let lastBase = 0;
    let lastOnChunkEdge = false;
    let lastTouched = false;
    let lastBoundsDirty = false;

    try {
      for (let i = 0; i < length; i++) {
        const x = xs[i];
        const y = ys[i];
        const z = zs[i];
        if (x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz) continue;

        const bx = x >>> BRICK_SHIFT;
        const by = y >>> BRICK_SHIFT;
        const bz = z >>> BRICK_SHIFT;
        const bIdx = bx + bricksX * (by + bricksY * bz);

        if (bIdx !== lastBIdx) {
          lastBIdx = bIdx;
          lastBoundsDirty = false;
          const entry = indirection[bIdx];
          lastKind = entry >>> 30;
          if (lastKind === CELL_MIXED) {
            lastSlot = entry & 0x3fffffff;
            lastBase = lastSlot * BRICK_VOXEL_COUNT;
            lastOnChunkEdge = this.isBrickOnChunkBoundary(bx, by, bz);
            lastTouched = (bits[bIdx >>> 5] & (1 << (bIdx & 31))) !== 0;
          } else if (lastKind === CELL_SOLID) {
            lastOnChunkEdge = this.isBrickOnChunkBoundary(bx, by, bz);
            lastTouched = false;
          }
        }

        if (lastKind === CELL_EMPTY) continue;

        if (lastKind === CELL_SOLID) {
          const prevMat = indirection[bIdx] & 0x3fffffff;
          const slot = this.allocSlot();
          pool16 = this.brickPool16;
          const base = slot * BRICK_VOXEL_COUNT;
          pool16.fill(prevMat, base, base + BRICK_VOXEL_COUNT);
          indirection[bIdx] = encodeMixedCell(slot);
          this.dirtyBricks.add(bIdx);
          this.dirtyBrickSlots.add(slot);
          this.markDirtyBrickBounds(bx, by, bz);
          lastBoundsDirty = true;
          this.markChunkDirty(
            this.chunkIndex(x >>> chunkShift, y >>> chunkShift, z >>> chunkShift),
          );
          this.touchBatchBrick(bIdx);
          lastKind = CELL_MIXED;
          lastSlot = slot;
          lastBase = base;
          lastTouched = true;
        }

        const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
        if (pool16[lastBase + localIdx] === AIR_MATERIAL_ID) continue;
        pool16[lastBase + localIdx] = AIR_MATERIAL_ID;

        if (!lastBoundsDirty) {
          this.markDirtyBrickBounds(bx, by, bz);
          lastBoundsDirty = true;
        }
        if (!lastTouched) {
          this.touchBatchBrick(bIdx);
          lastTouched = true;
          this.dirtyBrickSlots.add(lastSlot);
          this.markChunkDirty(
            this.chunkIndex(x >>> chunkShift, y >>> chunkShift, z >>> chunkShift),
          );
        }

        if (
          lastOnChunkEdge &&
          ((x & chunkMask) === 0 ||
            (x & chunkMask) === chunkMask ||
            (y & chunkMask) === 0 ||
            (y & chunkMask) === chunkMask ||
            (z & chunkMask) === 0 ||
            (z & chunkMask) === chunkMask)
        ) {
          this.markChunksForVoxel(x, y, z);
        }
      }
    } finally {
      if (ownBatch) {
        this.collapseBatchTouchedBricks();
        this.batchActive = false;
      }
    }
  }

  /**
   * Batch-writes sparse voxels at `(xs[i] + offsetX, ys[i] + offsetY, zs[i] + offsetZ)` with `mats[i]`
   * while maintaining all VoxelVolume invariants (indirection, macroMask, dirty sets, chunk boundaries, and collapse).
   */
  populateVoxelsBatch(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    zs: ArrayLike<number>,
    mats: ArrayLike<number>,
    length: number,
    offsetX = 0,
    offsetY = 0,
    offsetZ = 0,
  ): void {
    if (length <= 0) return;

    const sx = this.sizeX;
    const sy = this.sizeY;
    const sz = this.sizeZ;
    const bricksX = this.bricksX;
    const bricksY = this.bricksY;
    const chunkShift = this.chunkShift;
    const chunkMask = this.chunkSize - 1;
    const indirection = this.indirection;
    let pool16 = this.brickPool16;
    let pool32 = this.brickPool32;

    const ownBatch = !this.batchActive;
    if (ownBatch) this.batchActive = true;
    const bits = this.ensureBatchTouched();

    let lastBIdx = -1;
    let lastKind = CELL_EMPTY;
    let lastSlot = 0;
    let lastBase = 0;
    let lastOnChunkEdge = false;
    let lastTouched = false;
    let lastBoundsDirty = false;

    try {
      for (let i = 0; i < length; i++) {
        const x = xs[i] + offsetX;
        const y = ys[i] + offsetY;
        const z = zs[i] + offsetZ;
        if (x < 0 || y < 0 || z < 0 || x >= sx || y >= sy || z >= sz) continue;

        const mat = mats[i] & 0xffff;
        const bx = x >>> BRICK_SHIFT;
        const by = y >>> BRICK_SHIFT;
        const bz = z >>> BRICK_SHIFT;
        const bIdx = bx + bricksX * (by + bricksY * bz);

        if (bIdx !== lastBIdx) {
          lastBIdx = bIdx;
          lastBoundsDirty = false;
          const entry = indirection[bIdx];
          lastKind = entry >>> 30;
          lastOnChunkEdge = this.isBrickOnChunkBoundary(bx, by, bz);
          if (lastKind === CELL_MIXED) {
            lastSlot = entry & 0x3fffffff;
            lastBase = lastSlot * BRICK_VOXEL_COUNT;
            lastTouched = (bits[bIdx >>> 5] & (1 << (bIdx & 31))) !== 0;
          } else {
            lastTouched = false;
          }
        }

        if (lastKind === CELL_EMPTY) {
          if (mat === AIR_MATERIAL_ID) continue;
          const slot = this.allocSlot();
          pool16 = this.brickPool16;
          pool32 = this.brickPool32;
          const base = slot * BRICK_VOXEL_COUNT;
          pool32.fill(0, slot * BRICK_U32_COUNT, (slot + 1) * BRICK_U32_COUNT);
          const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
          pool16[base + localIdx] = mat;
          indirection[bIdx] = encodeMixedCell(slot);
          this.setMacroBit(bx, by, bz, true);
          this.dirtyBricks.add(bIdx);
          this.dirtyBrickSlots.add(slot);
          this.markDirtyBrickBounds(bx, by, bz);
          lastBoundsDirty = true;
          this.markChunkDirty(
            this.chunkIndex(x >>> chunkShift, y >>> chunkShift, z >>> chunkShift),
          );
          if (
            lastOnChunkEdge &&
            ((x & chunkMask) === 0 ||
              (x & chunkMask) === chunkMask ||
              (y & chunkMask) === 0 ||
              (y & chunkMask) === chunkMask ||
              (z & chunkMask) === 0 ||
              (z & chunkMask) === chunkMask)
          ) {
            this.markChunksForVoxel(x, y, z);
          }
          this.touchBatchBrick(bIdx);
          lastKind = CELL_MIXED;
          lastSlot = slot;
          lastBase = base;
          lastTouched = true;
          continue;
        }

        if (lastKind === CELL_SOLID) {
          const prevMat = indirection[bIdx] & 0x3fffffff;
          if (prevMat === mat) continue;
          const slot = this.allocSlot();
          pool16 = this.brickPool16;
          pool32 = this.brickPool32;
          const base = slot * BRICK_VOXEL_COUNT;
          pool16.fill(prevMat, base, base + BRICK_VOXEL_COUNT);
          const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
          pool16[base + localIdx] = mat;
          indirection[bIdx] = encodeMixedCell(slot);
          this.dirtyBricks.add(bIdx);
          this.dirtyBrickSlots.add(slot);
          this.markDirtyBrickBounds(bx, by, bz);
          lastBoundsDirty = true;
          this.markChunkDirty(
            this.chunkIndex(x >>> chunkShift, y >>> chunkShift, z >>> chunkShift),
          );
          if (
            lastOnChunkEdge &&
            ((x & chunkMask) === 0 ||
              (x & chunkMask) === chunkMask ||
              (y & chunkMask) === 0 ||
              (y & chunkMask) === chunkMask ||
              (z & chunkMask) === 0 ||
              (z & chunkMask) === chunkMask)
          ) {
            this.markChunksForVoxel(x, y, z);
          }
          this.touchBatchBrick(bIdx);
          lastKind = CELL_MIXED;
          lastSlot = slot;
          lastBase = base;
          lastTouched = true;
          continue;
        }

        // CELL_MIXED
        const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
        if (pool16[lastBase + localIdx] === mat) continue;
        pool16[lastBase + localIdx] = mat;

        if (!lastBoundsDirty) {
          this.markDirtyBrickBounds(bx, by, bz);
          lastBoundsDirty = true;
        }
        if (!lastTouched) {
          this.touchBatchBrick(bIdx);
          lastTouched = true;
          this.dirtyBrickSlots.add(lastSlot);
          this.markChunkDirty(
            this.chunkIndex(x >>> chunkShift, y >>> chunkShift, z >>> chunkShift),
          );
        }

        if (
          lastOnChunkEdge &&
          ((x & chunkMask) === 0 ||
            (x & chunkMask) === chunkMask ||
            (y & chunkMask) === 0 ||
            (y & chunkMask) === chunkMask ||
            (z & chunkMask) === 0 ||
            (z & chunkMask) === chunkMask)
        ) {
          this.markChunksForVoxel(x, y, z);
        }
      }
    } finally {
      if (ownBatch) {
        this.collapseBatchTouchedBricks();
        this.batchActive = false;
      }
    }
  }

  /** Fast O(1) whole-brick fill used by CSG brushes. */
  fillBrickUniform(bx: number, by: number, bz: number, materialId: number): void {
    if (
      bx < 0 ||
      by < 0 ||
      bz < 0 ||
      bx >= this.bricksX ||
      by >= this.bricksY ||
      bz >= this.bricksZ
    ) {
      return;
    }
    const mat = materialId & 0xffff;
    const bIdx = this.brickIndex(bx, by, bz);
    const entry = this.indirection[bIdx];
    const kind = decodeCellKind(entry);

    if (mat === AIR_MATERIAL_ID) {
      if (kind === CELL_EMPTY) return;
      if (kind === CELL_MIXED) {
        this.freeSlot(decodeCellValue(entry));
      }
      this.indirection[bIdx] = CELL_EMPTY;
      this.setMacroBit(bx, by, bz, false);
    } else {
      if (kind === CELL_SOLID && decodeCellValue(entry) === mat) return;
      if (kind === CELL_MIXED) {
        this.freeSlot(decodeCellValue(entry));
      }
      this.indirection[bIdx] = encodeSolidCell(mat);
      this.setMacroBit(bx, by, bz, true);
    }

    this.dirtyBricks.add(bIdx);
    this.markDirtyBrickBounds(bx, by, bz);
    this.markChunksForBrick(bx, by, bz);
  }

  /**
   * Fast sub-brick box fill (`0 <= lx0 <= lx1 <= 7`, etc.) for CSG brushes: resolves `indirection[bIdx]`
   * once, fills contiguous X spans via `TypedArray.fill`, updates dirty sets once, and collapses if uniform.
   */
  fillBrickSubBox(
    bx: number,
    by: number,
    bz: number,
    lx0: number,
    ly0: number,
    lz0: number,
    lx1: number,
    ly1: number,
    lz1: number,
    materialId: number,
  ): void {
    const mat = materialId & 0xffff;
    const bIdx = this.brickIndex(bx, by, bz);
    const entry = this.indirection[bIdx];
    const kind = decodeCellKind(entry);

    if (kind === CELL_EMPTY && mat === AIR_MATERIAL_ID) return;
    if (kind === CELL_SOLID && decodeCellValue(entry) === mat) return;

    let slot: number;
    if (kind === CELL_EMPTY) {
      slot = this.allocSlot();
      this.brickPool32.fill(0, slot * BRICK_U32_COUNT, (slot + 1) * BRICK_U32_COUNT);
      this.indirection[bIdx] = encodeMixedCell(slot);
      this.setMacroBit(bx, by, bz, true);
      this.dirtyBricks.add(bIdx);
    } else if (kind === CELL_SOLID) {
      const prevMat = decodeCellValue(entry);
      slot = this.allocSlot();
      const base = slot * BRICK_VOXEL_COUNT;
      this.brickPool16.fill(prevMat, base, base + BRICK_VOXEL_COUNT);
      this.indirection[bIdx] = encodeMixedCell(slot);
      this.dirtyBricks.add(bIdx);
    } else {
      slot = decodeCellValue(entry);
    }

    const pool16 = this.brickPool16;
    const base = slot * BRICK_VOXEL_COUNT;
    let anyChanged = kind !== CELL_MIXED;
    for (let lz = lz0; lz <= lz1; lz++) {
      const zOff = base + (lz << 6);
      for (let ly = ly0; ly <= ly1; ly++) {
        const rowStart = zOff + (ly << 3) + lx0;
        const rowEnd = zOff + (ly << 3) + lx1 + 1;
        if (!anyChanged) {
          for (let p = rowStart; p < rowEnd; p++) {
            if (pool16[p] !== mat) {
              anyChanged = true;
              break;
            }
          }
        }
        if (anyChanged) {
          pool16.fill(mat, rowStart, rowEnd);
        }
      }
    }

    if (!anyChanged) return;

    this.dirtyBrickSlots.add(slot);
    this.markDirtyBrickBounds(bx, by, bz);
    this.markChunksForSubBrick(
      (bx << BRICK_SHIFT) + lx0,
      (by << BRICK_SHIFT) + ly0,
      (bz << BRICK_SHIFT) + lz0,
      (bx << BRICK_SHIFT) + lx1,
      (by << BRICK_SHIFT) + ly1,
      (bz << BRICK_SHIFT) + lz1,
    );

    if (this.batchActive) {
      this.touchBatchBrick(bIdx);
    } else {
      this.tryCollapseMixedBrick(bx, by, bz, bIdx, slot);
    }
  }

  /**
   * Copies a 256-word (`8^3` x uint16) mixed brick payload directly into a brick cell, maintaining all
   * `macroMask`, dirty flags, and uniform-collapse invariants in one shot (used by binary deserialization).
   */
  loadBrickMixedWords(
    bx: number,
    by: number,
    bz: number,
    words32: Uint32Array,
    wordOffset: number,
  ): void {
    const bIdx = this.brickIndex(bx, by, bz);
    const prev = this.indirection[bIdx];
    const prevKind = decodeCellKind(prev);
    const slot = prevKind === CELL_MIXED ? decodeCellValue(prev) : this.allocSlot();
    this.brickPool32.set(
      words32.subarray(wordOffset, wordOffset + BRICK_U32_COUNT),
      slot * BRICK_U32_COUNT,
    );
    this.indirection[bIdx] = encodeMixedCell(slot);
    this.setMacroBit(bx, by, bz, true);
    this.dirtyBricks.add(bIdx);
    this.dirtyBrickSlots.add(slot);
    this.markDirtyBrickBounds(bx, by, bz);
    this.markChunksForBrick(bx, by, bz);
    this.tryCollapseMixedBrick(bx, by, bz, bIdx, slot);
  }

  /**
   * Creates an exact, independent deep clone of this `VoxelVolume` via bulk `TypedArray` copies (~0.3ms).
   */
  clone(): VoxelVolume {
    const copy = new VoxelVolume({
      sizeX: this.sizeX,
      sizeY: this.sizeY,
      sizeZ: this.sizeZ,
      chunkSize: this.chunkSize,
      initialBrickCapacity: this.brickCapacity,
      maxBricks: this.maxBricks,
      uvOriginVoxel: [this._uvOriginVoxel[0], this._uvOriginVoxel[1], this._uvOriginVoxel[2]],
    });
    copy.indirection.set(this.indirection);
    copy.macroMask.set(this.macroMask);
    const usedWords = this.nextSlot * BRICK_U32_COUNT;
    if (usedWords > 0) {
      copy.brickPool32.set(this.brickPool32.subarray(0, usedWords));
    }
    copy.nextSlot = this.nextSlot;
    copy.activeMixedBricks = this.activeMixedBricks;
    for (let i = 0; i < this.freeSlots.length; i++) {
      copy.freeSlots.push(this.freeSlots[i]);
    }
    copy.markAllNonEmptyChunksDirty();
    return copy;
  }

  /** Checks if a mixed brick has become all-equal (air or solid) and reclaims its pool slot. */
  tryCollapseMixedBrick(bx: number, by: number, bz: number, bIdx?: number, slot?: number): boolean {
    const resolvedIdx = bIdx ?? this.brickIndex(bx, by, bz);
    const entry = this.indirection[resolvedIdx];
    if (decodeCellKind(entry) !== CELL_MIXED) return false;

    const resolvedSlot = slot ?? decodeCellValue(entry);
    const base = resolvedSlot * BRICK_VOXEL_COUNT;
    const first = this.brickPool16[base];
    for (let i = 1; i < BRICK_VOXEL_COUNT; i++) {
      if (this.brickPool16[base + i] !== first) {
        return false;
      }
    }

    this.freeSlot(resolvedSlot);
    this.dirtyBrickSlots.delete(resolvedSlot);
    if (first === AIR_MATERIAL_ID) {
      this.indirection[resolvedIdx] = CELL_EMPTY;
      this.setMacroBit(bx, by, bz, false);
    } else {
      this.indirection[resolvedIdx] = encodeSolidCell(first);
      this.setMacroBit(bx, by, bz, true);
    }
    this.dirtyBricks.add(resolvedIdx);
    this.markDirtyBrickBounds(bx, by, bz);
    return true;
  }

  isMacroNonEmpty(mx: number, my: number, mz: number): boolean {
    if (
      mx < 0 ||
      my < 0 ||
      mz < 0 ||
      mx >= this.macrosX ||
      my >= this.macrosY ||
      mz >= this.macrosZ
    ) {
      return false;
    }
    const idx2 = this.macroIndex(mx, my, mz) * 2;
    return (this.macroMask[idx2] | this.macroMask[idx2 + 1]) !== 0;
  }

  isBrickNonEmpty(bx: number, by: number, bz: number): boolean {
    if (
      bx < 0 ||
      by < 0 ||
      bz < 0 ||
      bx >= this.bricksX ||
      by >= this.bricksY ||
      bz >= this.bricksZ
    ) {
      return false;
    }
    return this.indirection[this.brickIndex(bx, by, bz)] !== CELL_EMPTY;
  }

  /** Marks every non-empty chunk dirty (e.g., on initial scene load or chunkSize switch). */
  markAllNonEmptyChunksDirty(): void {
    for (let bz = 0; bz < this.bricksZ; bz++) {
      for (let by = 0; by < this.bricksY; by++) {
        for (let bx = 0; bx < this.bricksX; bx++) {
          if (this.indirection[this.brickIndex(bx, by, bz)] !== CELL_EMPTY) {
            this.markChunksForBrick(bx, by, bz);
          }
        }
      }
    }
  }

  consumeDirtyChunks(): number[] {
    const len = this.dirtyChunkList.length;
    if (len === 0) return [];
    const out = this.dirtyChunkList.slice();
    const mask = this.dirtyChunkMask;
    for (let i = 0; i < len; i++) {
      mask[out[i]] = 0;
    }
    this.dirtyChunkList.length = 0;
    return out;
  }

  consumeGpuSyncDirty(): DirtyVolumeState {
    const dirtyBoundsBrick: [number, number, number, number, number, number] | null =
      this.dirtyMaxBX >= this.dirtyMinBX
        ? [
            this.dirtyMinBX,
            this.dirtyMinBY,
            this.dirtyMinBZ,
            this.dirtyMaxBX,
            this.dirtyMaxBY,
            this.dirtyMaxBZ,
          ]
        : null;
    const out: DirtyVolumeState = {
      dirtyBrickIndices: Array.from(this.dirtyBricks),
      dirtyBrickSlots: Array.from(this.dirtyBrickSlots),
      dirtyMacroIndices: Array.from(this.dirtyMacros),
      dirtyBoundsBrick,
      brickPoolResized: this.poolResizedSinceSync,
    };
    this.dirtyBricks.clear();
    this.dirtyBrickSlots.clear();
    this.dirtyMacros.clear();
    this.dirtyMinBX = 0x7fffffff;
    this.dirtyMinBY = 0x7fffffff;
    this.dirtyMinBZ = 0x7fffffff;
    this.dirtyMaxBX = -1;
    this.dirtyMaxBY = -1;
    this.dirtyMaxBZ = -1;
    this.poolResizedSinceSync = false;
    return out;
  }

  /** Estimates current memory footprint in bytes (indirection + macroMask + allocated pool buffer). */
  estimateMemoryBytes(): number {
    return this.indirection.byteLength + this.macroMask.byteLength + this.poolBuffer.byteLength;
  }

  private allocSlot(): number {
    if (
      this.freeSlots.length === 0 &&
      this.nextSlot >= this.brickCapacity &&
      this.brickCapacity >= this.maxBricks
    ) {
      // Pool exhausted mid-batch: reclaim bricks this batch already made uniform, as per-voxel edits would have
      this.collapseBatchTouchedBricks();
    }
    const recycled = this.freeSlots.pop();
    if (recycled !== undefined) {
      this.activeMixedBricks++;
      return recycled;
    }
    if (this.nextSlot >= this.brickCapacity) {
      this.growPool();
    }
    const slot = this.nextSlot++;
    this.activeMixedBricks++;
    return slot;
  }

  private freeSlot(slot: number): void {
    this.freeSlots.push(slot);
    this.activeMixedBricks--;
  }

  private growPool(): void {
    if (this.brickCapacity >= this.maxBricks) {
      throw new Error(`BrickPool capacity limit reached (${this.maxBricks} bricks)`);
    }
    const nextCap = Math.min(this.maxBricks, this.brickCapacity * 2);
    const nextBuf = new ArrayBuffer(nextCap * BRICK_VOXEL_COUNT * 2);
    const next32 = new Uint32Array(nextBuf);
    next32.set(this.brickPool32);
    this.poolBuffer = nextBuf;
    this.brickPool16 = new Uint16Array(nextBuf);
    this.brickPool32 = next32;
    this.brickCapacity = nextCap;
    this.poolResizedSinceSync = true;
  }

  private setMacroBit(bx: number, by: number, bz: number, occupied: boolean): void {
    const mx = bx >>> MACRO_SHIFT;
    const my = by >>> MACRO_SHIFT;
    const mz = bz >>> MACRO_SHIFT;
    const mIdx = this.macroIndex(mx, my, mz);
    const bitIndex = (bx & MACRO_MASK) | ((by & MACRO_MASK) << 2) | ((bz & MACRO_MASK) << 4);
    const wordOffset = mIdx * 2 + (bitIndex >>> 5);
    const mask = (1 << (bitIndex & 31)) >>> 0;
    const prev = this.macroMask[wordOffset];
    const next = occupied ? (prev | mask) >>> 0 : (prev & ~mask) >>> 0;
    if (prev !== next) {
      this.macroMask[wordOffset] = next;
      this.dirtyMacros.add(mIdx);
    }
  }

  private markChunksForVoxel(x: number, y: number, z: number): void {
    const cx = x >>> this.chunkShift;
    const cy = y >>> this.chunkShift;
    const cz = z >>> this.chunkShift;

    const chunkMask = this.chunkSize - 1;
    const lx = x & chunkMask;
    const ly = y & chunkMask;
    const lz = z & chunkMask;

    // Boundary edits invalidate face culling & vertex AO across all 1-voxel neighbors (faces, edges, corners)
    const minCx = lx === 0 && cx > 0 ? cx - 1 : cx;
    const maxCx = lx === chunkMask && cx + 1 < this.chunksX ? cx + 1 : cx;
    const minCy = ly === 0 && cy > 0 ? cy - 1 : cy;
    const maxCy = ly === chunkMask && cy + 1 < this.chunksY ? cy + 1 : cy;
    const minCz = lz === 0 && cz > 0 ? cz - 1 : cz;
    const maxCz = lz === chunkMask && cz + 1 < this.chunksZ ? cz + 1 : cz;

    for (let ncz = minCz; ncz <= maxCz; ncz++) {
      for (let ncy = minCy; ncy <= maxCy; ncy++) {
        for (let ncx = minCx; ncx <= maxCx; ncx++) {
          this.markChunkDirty(this.chunkIndex(ncx, ncy, ncz));
        }
      }
    }
  }

  /**
   * Replaces all voxel contents in-place from another same-sized VoxelVolume while marking all dirty regions
   * so existing renderer / GPU / meshing references stay valid (used by snapshot restoration).
   */
  replaceContentsFrom(source: VoxelVolume): void {
    if (
      source.bricksX !== this.bricksX ||
      source.bricksY !== this.bricksY ||
      source.bricksZ !== this.bricksZ
    ) {
      throw new Error(
        `Cannot replace VoxelVolume contents: dimension mismatch (${source.sizeX}x${source.sizeY}x${source.sizeZ} vs ${this.sizeX}x${this.sizeY}x${this.sizeZ})`,
      );
    }

    // A different texture origin shifts the UVs of every face, including bricks whose voxels are unchanged
    const uvOriginChanged =
      source.uvOriginVoxel[0] !== this._uvOriginVoxel[0] ||
      source.uvOriginVoxel[1] !== this._uvOriginVoxel[1] ||
      source.uvOriginVoxel[2] !== this._uvOriginVoxel[2];
    this._uvOriginVoxel = [
      source.uvOriginVoxel[0],
      source.uvOriginVoxel[1],
      source.uvOriginVoxel[2],
    ];

    // Clear all currently occupied bricks first
    for (let bz = 0; bz < this.bricksZ; bz++) {
      for (let by = 0; by < this.bricksY; by++) {
        for (let bx = 0; bx < this.bricksX; bx++) {
          const bIdx = this.brickIndex(bx, by, bz);
          if (this.indirection[bIdx] !== CELL_EMPTY) {
            this.fillBrickUniform(bx, by, bz, AIR_MATERIAL_ID);
          }
        }
      }
    }

    // Copy non-empty bricks from source
    for (let bz = 0; bz < source.bricksZ; bz++) {
      for (let by = 0; by < source.bricksY; by++) {
        for (let bx = 0; bx < source.bricksX; bx++) {
          const bIdx = source.brickIndex(bx, by, bz);
          const entry = source.indirection[bIdx];
          if (entry === CELL_EMPTY) continue;
          const kind = decodeCellKind(entry);
          if (kind === CELL_SOLID) {
            this.fillBrickUniform(bx, by, bz, decodeCellValue(entry));
            if (uvOriginChanged) this.markChunksForBrick(bx, by, bz);
          } else if (kind === CELL_MIXED) {
            const srcSlot = decodeCellValue(entry);
            const dstSlot = this.allocSlot();
            this.brickPool32.set(
              source.brickPool32.subarray(
                srcSlot * BRICK_U32_COUNT,
                (srcSlot + 1) * BRICK_U32_COUNT,
              ),
              dstSlot * BRICK_U32_COUNT,
            );
            this.indirection[bIdx] = encodeMixedCell(dstSlot);
            this.setMacroBit(bx, by, bz, true);
            this.dirtyBricks.add(bIdx);
            this.dirtyBrickSlots.add(dstSlot);
            this.markDirtyBrickBounds(bx, by, bz);
            this.markChunksForBrick(bx, by, bz);
          }
        }
      }
    }
  }

  private markChunksForSubBrick(
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ): void {
    const minCx = Math.max(0, minX - 1) >>> this.chunkShift;
    const maxCx = Math.min(this.sizeX - 1, maxX + 1) >>> this.chunkShift;
    const minCy = Math.max(0, minY - 1) >>> this.chunkShift;
    const maxCy = Math.min(this.sizeY - 1, maxY + 1) >>> this.chunkShift;
    const minCz = Math.max(0, minZ - 1) >>> this.chunkShift;
    const maxCz = Math.min(this.sizeZ - 1, maxZ + 1) >>> this.chunkShift;

    for (let cz = minCz; cz <= maxCz; cz++) {
      for (let cy = minCy; cy <= maxCy; cy++) {
        for (let cx = minCx; cx <= maxCx; cx++) {
          this.markChunkDirty(this.chunkIndex(cx, cy, cz));
        }
      }
    }
  }

  private markChunksForBrick(bx: number, by: number, bz: number): void {
    const minX = bx * BRICK_SIZE;
    const minY = by * BRICK_SIZE;
    const minZ = bz * BRICK_SIZE;
    this.markChunksForSubBrick(
      minX,
      minY,
      minZ,
      minX + BRICK_MASK,
      minY + BRICK_MASK,
      minZ + BRICK_MASK,
    );
  }
}
