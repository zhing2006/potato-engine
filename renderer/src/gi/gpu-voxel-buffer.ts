import {
  BRICK_SIZE,
  BRICK_U32_COUNT,
  BRICK_VOXEL_COUNT,
  CELL_MIXED,
  type DynamicVoxelBody,
  decodeCellKind,
  decodeCellValue,
  encodeMixedCell,
  MATERIAL_GPU_LUT_VEC4_STRIDE,
  MATERIAL_TRANSMISSION_LUT_STRIDE,
  type MaterialRegistry,
  type SimulationWorld,
  VOXEL_SIZE_METERS,
  type VoxelVolume,
} from '@potato-engine/core';
import { storage } from 'three/tsl';
import {
  type BufferAttribute,
  DataTexture,
  FloatType,
  NearestFilter,
  Quaternion,
  RGBAFormat,
  StorageBufferAttribute,
  type StorageBufferNode,
  Vector3,
} from 'three/webgpu';

export const MAX_DYNAMIC_GI_OBBS = 16;
export const DYNAMIC_GI_OBB_VEC4_COUNT = 6;
export const DYNAMIC_GI_OBB_STRIDE_FLOATS = DYNAMIC_GI_OBB_VEC4_COUNT * 4;
/**
 * 1,048,576 u32 words (4 MiB) holding sparse [indirection + active 8^3 mixed bricks] for DynamicVoxelBodies:
 * room for about 4,000 partly filled bricks, enough for a whole building shell at the default island size limit.
 */
export const DYNAMIC_VOXEL_POOL_WORDS = 1_048_576;

export type WorldAabb6 = [number, number, number, number, number, number];

interface CachedDynamicSparse {
  entityId: number;
  revision: number;
  volume: VoxelVolume;
  versionId: number;
  indirectionWords: Uint32Array;
  poolWords: Uint32Array;
  minVox: [number, number, number];
  maxVox: [number, number, number];
  arenaOffset: number;
  arenaLength: number;
  lastUsedFrame: number;
}

interface FreeSpan {
  offset: number;
  length: number;
}

/**
 * Coalesces sorted element indices into bounded update ranges so Three.js issues a handful of
 * `device.queue.writeBuffer` calls instead of thousands during heavy explosions or scan-wave resets,
 * while capping upload amplification when dirty entries are sparsely scattered across a large buffer.
 */
function addCoalescedUpdateRanges(
  attr: BufferAttribute,
  sortedIndices: readonly number[],
  elemStride: number,
  maxGapWords: number,
  maxRanges = 20,
): void {
  const n = sortedIndices.length;
  if (n === 0) return;

  const firstStart = sortedIndices[0] * elemStride;
  const lastEnd = (sortedIndices[n - 1] + 1) * elemStride;

  const starts: number[] = [];
  const counts: number[] = [];
  let curStart = firstStart;
  let curEnd = firstStart + elemStride;

  for (let i = 1; i < n; i++) {
    const nextStart = sortedIndices[i] * elemStride;
    const nextEnd = nextStart + elemStride;
    if (nextStart - curEnd <= maxGapWords) {
      if (nextEnd > curEnd) curEnd = nextEnd;
    } else {
      starts.push(curStart);
      counts.push(curEnd - curStart);
      curStart = nextStart;
      curEnd = nextEnd;
    }
  }
  starts.push(curStart);
  counts.push(curEnd - curStart);

  const actualDirtyWords = n * elemStride;
  const fullSpan = lastEnd - firstStart;
  if (starts.length > maxRanges && fullSpan <= Math.max(actualDirtyWords * 4, 65536)) {
    attr.addUpdateRange(firstStart, fullSpan);
    return;
  }
  for (let i = 0; i < starts.length; i++) {
    attr.addUpdateRange(starts[i], counts[i]);
  }
}

/**
 * Maintains GPU StorageBufferAttributes synchronized incrementally with static & dynamic `VoxelVolume`s.
 */
export class GpuVoxelBufferSync {
  indirectionAttr: StorageBufferAttribute;
  macroMaskAttr: StorageBufferAttribute;
  brickPoolAttr: StorageBufferAttribute;
  dynamicObbsAttr: StorageBufferAttribute;
  dynamicVoxelsAttr: StorageBufferAttribute;

  indirectionNode: StorageBufferNode<'uint'>;
  macroMaskNode: StorageBufferNode<'uvec2'>;
  brickPoolNode: StorageBufferNode<'uint'>;
  /**
   * Material lookup table as a float texture, `MATERIAL_GPU_LUT_VEC4_STRIDE` texels wide and one row per material
   * id (layout in `MaterialRegistry.packGpuLut`). A texture rather than a storage buffer, so the ray-marching
   * shaders that read it stay within the 8 storage buffers per stage every WebGPU device guarantees.
   */
  materialLutTexture: DataTexture;
  /**
   * Compile-time 32-bit bitmask words marking see-through (glass) material IDs.
   * Built once from `MaterialRegistry` so GPU shaders emit direct constant bit-checks with zero uniform buffer loads.
   */
  readonly transmissiveMaskWords: readonly number[];
  /** Number of material ids `transmissiveMaskWords` covers; ids beyond it are opaque. */
  readonly transmissiveMaskBits: number;
  dynamicObbsNode: StorageBufferNode<'vec4'>;
  dynamicVoxelsNode: StorageBufferNode<'uint'>;

  private readonly gpuBrickCapacity: number;
  private readonly gpuBrickPool: Uint32Array;
  private trackedPoolBuffer: ArrayBuffer;

  private readonly cachedDynBodies = new Map<number, CachedDynamicSparse>();
  private readonly arenaFree: FreeSpan[] = [{ offset: 0, length: DYNAMIC_VOXEL_POOL_WORDS }];
  private readonly aliveIdsScratch = new Set<number>();
  private nextPackVersion = 1;
  private syncFrameCounter = 0;
  private prevSelectedSignature = '';
  private prevDynamicCount = 0;

  constructor(volume: VoxelVolume, registry: MaterialRegistry) {
    this.indirectionAttr = new StorageBufferAttribute(volume.indirection, 1);
    this.macroMaskAttr = new StorageBufferAttribute(volume.macroMask, 2);

    this.gpuBrickCapacity = Math.min(volume.maxBricks, volume.indirection.length);
    this.gpuBrickPool = new Uint32Array(this.gpuBrickCapacity * BRICK_U32_COUNT);
    const initWords = Math.min(volume.brickPool32.length, this.gpuBrickPool.length);
    this.gpuBrickPool.set(volume.brickPool32.subarray(0, initWords), 0);
    this.trackedPoolBuffer = volume.brickPool32.buffer as ArrayBuffer;
    this.brickPoolAttr = new StorageBufferAttribute(this.gpuBrickPool, 1);

    const lutData = registry.packGpuLut(256);
    this.materialLutTexture = new DataTexture(
      lutData,
      MATERIAL_GPU_LUT_VEC4_STRIDE,
      lutData.length / (MATERIAL_GPU_LUT_VEC4_STRIDE * 4),
      RGBAFormat,
      FloatType,
    );
    this.materialLutTexture.minFilter = NearestFilter;
    this.materialLutTexture.magFilter = NearestFilter;
    this.materialLutTexture.generateMipmaps = false;
    this.materialLutTexture.needsUpdate = true;

    const transmission = registry.getTransmissionLut();
    const materialSlots = transmission.length / MATERIAL_TRANSMISSION_LUT_STRIDE;
    const maskWords = new Array<number>(Math.ceil(materialSlots / 32)).fill(0);
    for (let id = 0; id < materialSlots; id++) {
      if (transmission[id * MATERIAL_TRANSMISSION_LUT_STRIDE + 3] > 0) {
        maskWords[id >>> 5] = (maskWords[id >>> 5] | (1 << (id & 31))) >>> 0;
      }
    }
    this.transmissiveMaskWords = maskWords;
    this.transmissiveMaskBits = maskWords.length * 32;

    // 6 vec4s per DynamicVoxelBody:
    // [0]: (posX, posY, posZ, indirectionWordOffset)
    // [1]: (-qx, -qy, -qz, qw) inverse rotation
    // [2]: (bricksX, bricksY, bricksZ, poolWordOffset)
    // [3]: (sphereCenterX, sphereCenterY, sphereCenterZ, sphereRadius) tight world-space bounding sphere
    // [4]: (minVx, minVy, minVz, 0) tight occupied local voxel min
    // [5]: (maxVx, maxVy, maxVz, 0) tight occupied local voxel max (exclusive)
    const obbData = new Float32Array(MAX_DYNAMIC_GI_OBBS * DYNAMIC_GI_OBB_STRIDE_FLOATS);
    this.dynamicObbsAttr = new StorageBufferAttribute(obbData, 4);

    const dynVoxWords = new Uint32Array(DYNAMIC_VOXEL_POOL_WORDS);
    this.dynamicVoxelsAttr = new StorageBufferAttribute(dynVoxWords, 1);

    this.indirectionNode = storage(
      this.indirectionAttr,
      'uint',
      volume.indirection.length,
    ).toReadOnly();
    this.macroMaskNode = storage(
      this.macroMaskAttr,
      'uvec2',
      volume.macroMask.length / 2,
    ).toReadOnly();
    this.brickPoolNode = storage(this.brickPoolAttr, 'uint', this.gpuBrickPool.length).toReadOnly();
    this.dynamicObbsNode = storage(
      this.dynamicObbsAttr,
      'vec4',
      MAX_DYNAMIC_GI_OBBS * DYNAMIC_GI_OBB_VEC4_COUNT,
    ).toReadOnly();
    this.dynamicVoxelsNode = storage(
      this.dynamicVoxelsAttr,
      'uint',
      DYNAMIC_VOXEL_POOL_WORDS,
    ).toReadOnly();

    volume.consumeGpuSyncDirty();
  }

  sync(
    simWorld: SimulationWorld,
    focusWorldPos?: readonly [number, number, number],
    bodiesOverride?: readonly DynamicVoxelBody[],
  ): {
    uploadedBrickCount: number;
    activeDynamicCount: number;
    anyDynamicAwake: boolean;
    dynamicLayoutChanged: boolean;
    dirtyStaticAabb: WorldAabb6 | null;
    dynUnionAabb: WorldAabb6 | null;
  } {
    this.syncFrameCounter++;
    const volume = simWorld.staticVolume;
    const dirty = volume.consumeGpuSyncDirty();

    let dirtyStaticAabb: WorldAabb6 | null = null;
    const brickMeters = BRICK_SIZE * VOXEL_SIZE_METERS;

    if (
      dirty.brickPoolResized ||
      (volume.brickPool32.buffer as ArrayBuffer) !== this.trackedPoolBuffer
    ) {
      this.trackedPoolBuffer = volume.brickPool32.buffer as ArrayBuffer;
      const copyWords = Math.min(volume.brickPool32.length, this.gpuBrickPool.length);
      this.gpuBrickPool.set(volume.brickPool32.subarray(0, copyWords), 0);
      this.brickPoolAttr.addUpdateRange(0, copyWords);
      this.brickPoolAttr.needsUpdate = true;
    } else if (dirty.dirtyBrickSlots.length > 0) {
      const sortedSlots = dirty.dirtyBrickSlots.sort((a, b) => a - b);
      for (let i = 0; i < sortedSlots.length; i++) {
        const wordOff = sortedSlots[i] * BRICK_U32_COUNT;
        if (wordOff + BRICK_U32_COUNT > this.gpuBrickPool.length) break;
        this.gpuBrickPool.set(
          volume.brickPool32.subarray(wordOff, wordOff + BRICK_U32_COUNT),
          wordOff,
        );
      }
      addCoalescedUpdateRanges(
        this.brickPoolAttr,
        sortedSlots,
        BRICK_U32_COUNT,
        BRICK_U32_COUNT * 4,
      );
      this.brickPoolAttr.needsUpdate = true;
    }

    if (dirty.dirtyBrickIndices.length > 0) {
      const sortedIdx = dirty.dirtyBrickIndices.sort((a, b) => a - b);
      addCoalescedUpdateRanges(this.indirectionAttr, sortedIdx, 1, 64);
      this.indirectionAttr.needsUpdate = true;
    }

    if (dirty.dirtyBoundsBrick !== null) {
      const [minBX, minBY, minBZ, maxBX, maxBY, maxBZ] = dirty.dirtyBoundsBrick;
      dirtyStaticAabb = [
        minBX * brickMeters,
        minBY * brickMeters,
        minBZ * brickMeters,
        (maxBX + 1) * brickMeters,
        (maxBY + 1) * brickMeters,
        (maxBZ + 1) * brickMeters,
      ];
    }

    if (dirty.dirtyMacroIndices.length > 0) {
      const sortedMacros = dirty.dirtyMacroIndices.sort((a, b) => a - b);
      addCoalescedUpdateRanges(this.macroMaskAttr, sortedMacros, 2, 64);
      this.macroMaskAttr.needsUpdate = true;
    }

    const dynSync = this.syncDynamicBodyVoxels(
      bodiesOverride ?? simWorld.getDynamicBodies(),
      simWorld.alpha,
      focusWorldPos,
    );

    return {
      uploadedBrickCount: dirty.dirtyBrickSlots.length + dirty.dirtyBrickIndices.length,
      activeDynamicCount: dynSync.count,
      anyDynamicAwake: dynSync.anyAwake,
      dynamicLayoutChanged: dynSync.layoutChanged,
      dirtyStaticAabb,
      dynUnionAabb: dynSync.unionAabb,
    };
  }

  /** Frees the material table texture; the storage buffers go with the compute passes that use them. */
  dispose(): void {
    this.materialLutTexture.dispose();
  }

  estimateGpuBufferBytes(): number {
    return (
      this.indirectionAttr.array.byteLength +
      this.macroMaskAttr.array.byteLength +
      this.brickPoolAttr.array.byteLength +
      (this.materialLutTexture.image.data as Float32Array).byteLength +
      this.dynamicVoxelsAttr.array.byteLength
    );
  }

  private allocArena(words: number): number {
    if (words <= 0) return 0;
    for (let i = 0; i < this.arenaFree.length; i++) {
      const span = this.arenaFree[i];
      if (span.length >= words) {
        const off = span.offset;
        if (span.length === words) {
          this.arenaFree.splice(i, 1);
        } else {
          span.offset += words;
          span.length -= words;
        }
        return off;
      }
    }
    return -1;
  }

  private freeArena(offset: number, length: number): void {
    if (offset < 0 || length <= 0) return;
    let insertAt = 0;
    while (insertAt < this.arenaFree.length && this.arenaFree[insertAt].offset < offset) {
      insertAt++;
    }
    this.arenaFree.splice(insertAt, 0, { offset, length });
    // Merge adjacent spans
    if (insertAt + 1 < this.arenaFree.length) {
      const cur = this.arenaFree[insertAt];
      const next = this.arenaFree[insertAt + 1];
      if (cur.offset + cur.length === next.offset) {
        cur.length += next.length;
        this.arenaFree.splice(insertAt + 1, 1);
      }
    }
    if (insertAt > 0) {
      const prev = this.arenaFree[insertAt - 1];
      const cur = this.arenaFree[insertAt];
      if (prev.offset + prev.length === cur.offset) {
        prev.length += cur.length;
        this.arenaFree.splice(insertAt, 1);
      }
    }
  }

  private ensureArenaResident(
    cached: CachedDynamicSparse,
    protectedIds: ReadonlySet<number>,
    uploadRanges: Array<[number, number]>,
  ): boolean {
    if (cached.arenaOffset >= 0) {
      cached.lastUsedFrame = this.syncFrameCounter;
      return true;
    }
    const totalWords = cached.indirectionWords.length + cached.poolWords.length;
    if (totalWords > DYNAMIC_VOXEL_POOL_WORDS) return false;

    let off = this.allocArena(totalWords);
    while (off < 0) {
      // Evict the least-recently-used non-protected cached body holding arena space
      let victim: CachedDynamicSparse | null = null;
      for (const entry of this.cachedDynBodies.values()) {
        if (entry.arenaOffset < 0 || protectedIds.has(entry.entityId)) continue;
        if (!victim || entry.lastUsedFrame < victim.lastUsedFrame) {
          victim = entry;
        }
      }
      if (!victim) break;
      this.freeArena(victim.arenaOffset, victim.arenaLength);
      victim.arenaOffset = -1;
      victim.arenaLength = 0;
      off = this.allocArena(totalWords);
    }

    if (off < 0) return false;
    cached.arenaOffset = off;
    cached.arenaLength = totalWords;
    cached.lastUsedFrame = this.syncFrameCounter;

    const gpuWords = this.dynamicVoxelsAttr.array as Uint32Array;
    gpuWords.set(cached.indirectionWords, off);
    gpuWords.set(cached.poolWords, off + cached.indirectionWords.length);
    uploadRanges.push([off, totalWords]);
    return true;
  }

  private syncDynamicBodyVoxels(
    bodies: readonly DynamicVoxelBody[],
    alpha: number,
    focusWorldPos?: readonly [number, number, number],
  ): {
    count: number;
    anyAwake: boolean;
    layoutChanged: boolean;
    unionAabb: WorldAabb6 | null;
  } {
    const aliveIds = this.aliveIdsScratch;
    aliveIds.clear();

    if (bodies.length === 0) {
      for (const [oldId, entry] of this.cachedDynBodies) {
        this.freeArena(entry.arenaOffset, entry.arenaLength);
        this.cachedDynBodies.delete(oldId);
      }
      const layoutChanged = this.prevSelectedSignature !== '';
      this.prevSelectedSignature = '';
      this.prevDynamicCount = 0;
      return { count: 0, anyAwake: false, layoutChanged, unionAabb: null };
    }

    const headerArr = this.dynamicObbsAttr.array as Float32Array;
    const candidates: Array<{
      body: DynamicVoxelBody;
      estimatedWords: number;
    }> = [];
    let totalRequiredWords = 0;

    for (let i = 0; i < bodies.length; i++) {
      const body = bodies[i];
      aliveIds.add(body.entityId);
      const estimatedWords =
        body.volume.indirection.length + body.volume.allocatedBrickSlots * BRICK_U32_COUNT;
      totalRequiredWords += estimatedWords;
      candidates.push({ body, estimatedWords });
    }

    // Release arena blocks for destroyed bodies immediately before allocating new ones
    for (const [oldId, entry] of this.cachedDynBodies) {
      if (!aliveIds.has(oldId)) {
        this.freeArena(entry.arenaOffset, entry.arenaLength);
        this.cachedDynBodies.delete(oldId);
      }
    }

    const exceedsBudget =
      candidates.length > MAX_DYNAMIC_GI_OBBS || totalRequiredWords > DYNAMIC_VOXEL_POOL_WORDS;
    if (focusWorldPos && exceedsBudget) {
      const [fx, fy, fz] = focusWorldPos;
      const distSqToAabb = (b: DynamicVoxelBody): number => {
        const [minX, minY, minZ, maxX, maxY, maxZ] = b.worldAabb;
        const dx = fx < minX ? minX - fx : fx > maxX ? fx - maxX : 0;
        const dy = fy < minY ? minY - fy : fy > maxY ? fy - maxY : 0;
        const dz = fz < minZ ? minZ - fz : fz > maxZ ? fz - maxZ : 0;
        return dx * dx + dy * dy + dz * dz;
      };
      candidates.sort((a, b) => distSqToAabb(a.body) - distSqToAabb(b.body));
    }

    const picked: Array<{ body: DynamicVoxelBody; cached: CachedDynamicSparse }> = [];
    const protectedIds = new Set<number>();
    const uploadRanges: Array<[number, number]> = [];
    let wordSum = 0;

    for (let i = 0; i < candidates.length; i++) {
      if (picked.length >= MAX_DYNAMIC_GI_OBBS) break;
      const { body, estimatedWords } = candidates[i];
      if (wordSum + estimatedWords > DYNAMIC_VOXEL_POOL_WORDS) continue;
      const cached = this.getOrPackSparseBody(body);
      const totalWords = cached.indirectionWords.length + cached.poolWords.length;
      if (totalWords === 0 || wordSum + totalWords > DYNAMIC_VOXEL_POOL_WORDS) continue;
      if (!this.ensureArenaResident(cached, protectedIds, uploadRanges)) {
        // Fragmentation fallback: compact arena once so contiguous space is guaranteed
        this.compactArena(picked, uploadRanges);
        if (!this.ensureArenaResident(cached, protectedIds, uploadRanges)) continue;
      }
      protectedIds.add(body.entityId);
      picked.push({ body, cached });
      wordSum += totalWords;
    }

    if (focusWorldPos && exceedsBudget) {
      picked.sort((a, b) => a.body.entityId - b.body.entityId);
    }

    if (uploadRanges.length > 0) {
      uploadRanges.sort((a, b) => a[0] - b[0]);
      if (uploadRanges.length > 16) {
        const start = uploadRanges[0][0];
        const last = uploadRanges[uploadRanges.length - 1];
        this.dynamicVoxelsAttr.addUpdateRange(start, last[0] + last[1] - start);
      } else {
        for (const [off, len] of uploadRanges) {
          this.dynamicVoxelsAttr.addUpdateRange(off, len);
        }
      }
      this.dynamicVoxelsAttr.needsUpdate = true;
    }

    let count = 0;
    let anyAwake = false;
    let obbChanged = picked.length !== this.prevDynamicCount;
    let sig = '';

    let uMinX = Infinity;
    let uMinY = Infinity;
    let uMinZ = Infinity;
    let uMaxX = -Infinity;
    let uMaxY = -Infinity;
    let uMaxZ = -Infinity;

    const writeHeaderFloat = (idx: number, val: number) => {
      const f32 = Math.fround(val);
      if (headerArr[idx] !== f32) {
        headerArr[idx] = f32;
        obbChanged = true;
      }
    };

    for (let i = 0; i < picked.length; i++) {
      const { body, cached } = picked[i];
      if (!body.sleeping) anyAwake = true;
      const indOff = cached.arenaOffset;
      const poolOff = indOff + cached.indirectionWords.length;
      sig += `${body.entityId}:${cached.versionId}@${indOff};`;

      const p0 = body.prevPosition;
      const p1 = body.position;
      const px = p0[0] + (p1[0] - p0[0]) * alpha;
      const py = p0[1] + (p1[1] - p0[1]) * alpha;
      const pz = p0[2] + (p1[2] - p0[2]) * alpha;

      _q0.set(
        body.prevRotation[0],
        body.prevRotation[1],
        body.prevRotation[2],
        body.prevRotation[3],
      );
      _q1.set(body.rotation[0], body.rotation[1], body.rotation[2], body.rotation[3]);
      _qInterp.slerpQuaternions(_q0, _q1, alpha);

      const [minVx, minVy, minVz] = cached.minVox;
      const [maxVx, maxVy, maxVz] = cached.maxVox;
      const cxLocal = (minVx + maxVx) * 0.5 * VOXEL_SIZE_METERS;
      const cyLocal = (minVy + maxVy) * 0.5 * VOXEL_SIZE_METERS;
      const czLocal = (minVz + maxVz) * 0.5 * VOXEL_SIZE_METERS;
      const hx = (maxVx - minVx) * 0.5 * VOXEL_SIZE_METERS;
      const hy = (maxVy - minVy) * 0.5 * VOXEL_SIZE_METERS;
      const hz = (maxVz - minVz) * 0.5 * VOXEL_SIZE_METERS;

      _vCenter.set(cxLocal, cyLocal, czLocal).applyQuaternion(_qInterp);
      const scx = px + _vCenter.x;
      const scy = py + _vCenter.y;
      const scz = pz + _vCenter.z;
      const sphereRadius = Math.hypot(hx, hy, hz) + 0.02;

      // Exact rotated OBB world AABB from local center + |R| * halfExtents for tight global union AABB
      const qx = _qInterp.x;
      const qy = _qInterp.y;
      const qz = _qInterp.z;
      const qw = _qInterp.w;
      const x2 = qx + qx;
      const y2 = qy + qy;
      const z2 = qz + qz;
      const xx = qx * x2;
      const xy = qx * y2;
      const xz = qx * z2;
      const yy = qy * y2;
      const yz = qy * z2;
      const zz = qz * z2;
      const wx = qw * x2;
      const wy = qw * y2;
      const wz = qw * z2;
      const ex =
        Math.abs(1 - (yy + zz)) * hx + Math.abs(xy - wz) * hy + Math.abs(xz + wy) * hz + 0.02;
      const ey =
        Math.abs(xy + wz) * hx + Math.abs(1 - (xx + zz)) * hy + Math.abs(yz - wx) * hz + 0.02;
      const ez =
        Math.abs(xz - wy) * hx + Math.abs(yz + wx) * hy + Math.abs(1 - (xx + yy)) * hz + 0.02;

      if (scx - ex < uMinX) uMinX = scx - ex;
      if (scy - ey < uMinY) uMinY = scy - ey;
      if (scz - ez < uMinZ) uMinZ = scz - ez;
      if (scx + ex > uMaxX) uMaxX = scx + ex;
      if (scy + ey > uMaxY) uMaxY = scy + ey;
      if (scz + ez > uMaxZ) uMaxZ = scz + ez;

      const hBase = count * DYNAMIC_GI_OBB_STRIDE_FLOATS;
      writeHeaderFloat(hBase + 0, px);
      writeHeaderFloat(hBase + 1, py);
      writeHeaderFloat(hBase + 2, pz);
      writeHeaderFloat(hBase + 3, indOff);

      writeHeaderFloat(hBase + 4, -qx);
      writeHeaderFloat(hBase + 5, -qy);
      writeHeaderFloat(hBase + 6, -qz);
      writeHeaderFloat(hBase + 7, qw);

      writeHeaderFloat(hBase + 8, body.volume.bricksX);
      writeHeaderFloat(hBase + 9, body.volume.bricksY);
      writeHeaderFloat(hBase + 10, body.volume.bricksZ);
      writeHeaderFloat(hBase + 11, poolOff);

      writeHeaderFloat(hBase + 12, scx);
      writeHeaderFloat(hBase + 13, scy);
      writeHeaderFloat(hBase + 14, scz);
      writeHeaderFloat(hBase + 15, sphereRadius);

      writeHeaderFloat(hBase + 16, minVx);
      writeHeaderFloat(hBase + 17, minVy);
      writeHeaderFloat(hBase + 18, minVz);
      writeHeaderFloat(hBase + 19, 0);

      writeHeaderFloat(hBase + 20, maxVx);
      writeHeaderFloat(hBase + 21, maxVy);
      writeHeaderFloat(hBase + 22, maxVz);
      writeHeaderFloat(hBase + 23, 0);

      count++;
    }

    const layoutChanged = sig !== this.prevSelectedSignature;
    this.prevSelectedSignature = sig;
    this.prevDynamicCount = count;

    if (obbChanged && count > 0) {
      this.dynamicObbsAttr.addUpdateRange(0, count * DYNAMIC_GI_OBB_STRIDE_FLOATS);
      this.dynamicObbsAttr.needsUpdate = true;
    }

    const unionAabb: WorldAabb6 | null =
      count > 0 ? [uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ] : null;
    return { count, anyAwake, layoutChanged, unionAabb };
  }

  private compactArena(
    activePicked: ReadonlyArray<{ body: DynamicVoxelBody; cached: CachedDynamicSparse }>,
    uploadRanges: Array<[number, number]>,
  ): void {
    for (const entry of this.cachedDynBodies.values()) {
      entry.arenaOffset = -1;
      entry.arenaLength = 0;
    }
    this.arenaFree.length = 0;
    this.arenaFree.push({ offset: 0, length: DYNAMIC_VOXEL_POOL_WORDS });
    uploadRanges.length = 0;

    const gpuWords = this.dynamicVoxelsAttr.array as Uint32Array;
    let cursor = 0;
    for (const { cached } of activePicked) {
      const len = cached.indirectionWords.length + cached.poolWords.length;
      cached.arenaOffset = cursor;
      cached.arenaLength = len;
      gpuWords.set(cached.indirectionWords, cursor);
      gpuWords.set(cached.poolWords, cursor + cached.indirectionWords.length);
      cursor += len;
    }
    if (cursor > 0) {
      this.arenaFree[0].offset = cursor;
      this.arenaFree[0].length = DYNAMIC_VOXEL_POOL_WORDS - cursor;
      uploadRanges.push([0, cursor]);
    }
  }

  private getOrPackSparseBody(body: DynamicVoxelBody): CachedDynamicSparse {
    const existing = this.cachedDynBodies.get(body.entityId);
    if (existing && existing.revision === body.meshRevision && existing.volume === body.volume) {
      return existing;
    }
    if (existing) {
      this.freeArena(existing.arenaOffset, existing.arenaLength);
    }

    const vol = body.volume;
    const indWords = new Uint32Array(vol.indirection.length);
    const slotRemap = new Map<number, number>();
    const activeSlots: number[] = [];

    const bDimX = vol.bricksX;
    const bDimY = vol.bricksY;
    const bDimZ = vol.bricksZ;
    const pool16 = vol.brickPool16;

    let minVx = vol.sizeX;
    let minVy = vol.sizeY;
    let minVz = vol.sizeZ;
    let maxVx = 0;
    let maxVy = 0;
    let maxVz = 0;

    for (let bz = 0; bz < bDimZ; bz++) {
      const vz0 = bz * BRICK_SIZE;
      for (let by = 0; by < bDimY; by++) {
        const vy0 = by * BRICK_SIZE;
        const rowOff = bDimX * (by + bDimY * bz);
        for (let bx = 0; bx < bDimX; bx++) {
          const i = bx + rowOff;
          const entry = vol.indirection[i];
          if (entry === 0) continue;
          const vx0 = bx * BRICK_SIZE;

          if (decodeCellKind(entry) === CELL_MIXED) {
            const origSlot = decodeCellValue(entry);
            let compactSlot = slotRemap.get(origSlot);
            if (compactSlot === undefined) {
              compactSlot = activeSlots.length;
              slotRemap.set(origSlot, compactSlot);
              activeSlots.push(origSlot);
            }
            indWords[i] = encodeMixedCell(compactSlot);

            const base16 = origSlot * BRICK_VOXEL_COUNT;
            for (let lz = 0; lz < BRICK_SIZE; lz++) {
              const zOff = base16 + (lz << 6);
              for (let ly = 0; ly < BRICK_SIZE; ly++) {
                const yzOff = zOff + (ly << 3);
                for (let lx = 0; lx < BRICK_SIZE; lx++) {
                  if (pool16[yzOff + lx] !== 0) {
                    const vx = vx0 + lx;
                    const vy = vy0 + ly;
                    const vz = vz0 + lz;
                    if (vx < minVx) minVx = vx;
                    if (vy < minVy) minVy = vy;
                    if (vz < minVz) minVz = vz;
                    if (vx + 1 > maxVx) maxVx = vx + 1;
                    if (vy + 1 > maxVy) maxVy = vy + 1;
                    if (vz + 1 > maxVz) maxVz = vz + 1;
                  }
                }
              }
            }
          } else {
            indWords[i] = entry;
            if (vx0 < minVx) minVx = vx0;
            if (vy0 < minVy) minVy = vy0;
            if (vz0 < minVz) minVz = vz0;
            const vx1 = Math.min(vol.sizeX, vx0 + BRICK_SIZE);
            const vy1 = Math.min(vol.sizeY, vy0 + BRICK_SIZE);
            const vz1 = Math.min(vol.sizeZ, vz0 + BRICK_SIZE);
            if (vx1 > maxVx) maxVx = vx1;
            if (vy1 > maxVy) maxVy = vy1;
            if (vz1 > maxVz) maxVz = vz1;
          }
        }
      }
    }

    if (minVx >= maxVx) {
      minVx = 0;
      minVy = 0;
      minVz = 0;
      maxVx = 0;
      maxVy = 0;
      maxVz = 0;
    }

    const poolWords = new Uint32Array(activeSlots.length * BRICK_U32_COUNT);
    for (let i = 0; i < activeSlots.length; i++) {
      const src = activeSlots[i] * BRICK_U32_COUNT;
      poolWords.set(vol.brickPool32.subarray(src, src + BRICK_U32_COUNT), i * BRICK_U32_COUNT);
    }

    const record: CachedDynamicSparse = {
      entityId: body.entityId,
      revision: body.meshRevision,
      volume: vol,
      versionId: this.nextPackVersion++,
      indirectionWords: indWords,
      poolWords,
      minVox: [minVx, minVy, minVz],
      maxVox: [maxVx, maxVy, maxVz],
      arenaOffset: -1,
      arenaLength: 0,
      lastUsedFrame: this.syncFrameCounter,
    };
    this.cachedDynBodies.set(body.entityId, record);
    return record;
  }
}

const _q0 = new Quaternion();
const _q1 = new Quaternion();
const _qInterp = new Quaternion();
const _vCenter = new Vector3();
