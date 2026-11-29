import {
  BRICK_U32_COUNT,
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
import { storage, uniformArray } from 'three/tsl';
import {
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
export const DYNAMIC_GI_OBB_VEC4_COUNT = 4;
export const DYNAMIC_GI_OBB_STRIDE_FLOATS = DYNAMIC_GI_OBB_VEC4_COUNT * 4;
/**
 * 1,048,576 u32 words (4 MiB) holding sparse [indirection + active 8^3 mixed bricks] for DynamicVoxelBodies:
 * room for about 4,000 partly filled bricks, enough for a whole building shell at the default island size limit.
 */
export const DYNAMIC_VOXEL_POOL_WORDS = 1_048_576;

interface CachedDynamicSparse {
  revision: number;
  volume: VoxelVolume;
  versionId: number;
  indirectionWords: Uint32Array;
  poolWords: Uint32Array;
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
   * One bit per material id, set for see-through materials, in 32-bit words. Rays test it on every solid voxel
   * they meet, which is far more often than they need the table itself.
   */
  transmissiveMaskNode: ReturnType<typeof uniformArray>;
  /** Number of material ids `transmissiveMaskNode` covers; ids beyond it are opaque. */
  transmissiveMaskBits: number;
  dynamicObbsNode: StorageBufferNode<'vec4'>;
  dynamicVoxelsNode: StorageBufferNode<'uint'>;

  private readonly gpuBrickCapacity: number;
  private readonly gpuBrickPool: Uint32Array;
  private trackedPoolBuffer: ArrayBuffer;

  private readonly cachedDynBodies = new Map<number, CachedDynamicSparse>();
  private nextPackVersion = 1;
  private prevLayoutSignature = '';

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
    this.transmissiveMaskNode = uniformArray(maskWords, 'uint');
    this.transmissiveMaskBits = maskWords.length * 32;

    // 4 vec4s per DynamicVoxelBody:
    // [0]: (posX, posY, posZ, indirectionWordOffset)
    // [1]: (-qx, -qy, -qz, qw) inverse rotation
    // [2]: (bricksX, bricksY, bricksZ, poolWordOffset)
    // [3]: (sphereCenterX, sphereCenterY, sphereCenterZ, sphereRadius) world-space bounding sphere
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
  ): {
    uploadedBrickCount: number;
    activeDynamicCount: number;
    anyDynamicAwake: boolean;
    dynamicLayoutChanged: boolean;
  } {
    const volume = simWorld.staticVolume;
    const dirty = volume.consumeGpuSyncDirty();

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
      for (const slot of sortedSlots) {
        const wordOff = slot * BRICK_U32_COUNT;
        this.gpuBrickPool.set(
          volume.brickPool32.subarray(wordOff, wordOff + BRICK_U32_COUNT),
          wordOff,
        );
        this.brickPoolAttr.addUpdateRange(wordOff, BRICK_U32_COUNT);
      }
      this.brickPoolAttr.needsUpdate = true;
    }

    if (dirty.dirtyBrickIndices.length > 0) {
      const sortedIdx = dirty.dirtyBrickIndices.sort((a, b) => a - b);
      for (const bIdx of sortedIdx) {
        this.indirectionAttr.addUpdateRange(bIdx, 1);
      }
      this.indirectionAttr.needsUpdate = true;
    }

    if (dirty.dirtyMacroIndices.length > 0) {
      const sortedMacros = dirty.dirtyMacroIndices.sort((a, b) => a - b);
      for (const mIdx of sortedMacros) {
        this.macroMaskAttr.addUpdateRange(mIdx * 2, 2);
      }
      this.macroMaskAttr.needsUpdate = true;
    }

    const dynSync = this.syncDynamicBodyVoxels(
      simWorld.getDynamicBodies(),
      simWorld.alpha,
      focusWorldPos,
    );

    return {
      uploadedBrickCount: dirty.dirtyBrickSlots.length + dirty.dirtyBrickIndices.length,
      activeDynamicCount: dynSync.count,
      anyDynamicAwake: dynSync.anyAwake,
      dynamicLayoutChanged: dynSync.layoutChanged,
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

  private syncDynamicBodyVoxels(
    bodies: readonly DynamicVoxelBody[],
    alpha: number,
    focusWorldPos?: readonly [number, number, number],
  ): {
    count: number;
    anyAwake: boolean;
    layoutChanged: boolean;
  } {
    const headerArr = this.dynamicObbsAttr.array as Float32Array;
    const gpuWords = this.dynamicVoxelsAttr.array as Uint32Array;

    const aliveIds = new Set<number>();
    const candidates: Array<{
      body: DynamicVoxelBody;
      estimatedWords: number;
    }> = [];
    let totalRequiredWords = 0;

    // O(1) word-budget estimate (`indirection.length + allocatedBrickSlots * 256`) avoids packing/copying
    // candidate bodies that will be excluded by the 16-OBB or word-pool budget (P2-4)!
    for (const body of bodies) {
      aliveIds.add(body.entityId);
      const estimatedWords =
        body.volume.indirection.length + body.volume.allocatedBrickSlots * BRICK_U32_COUNT;
      totalRequiredWords += estimatedWords;
      candidates.push({ body, estimatedWords });
    }

    // Prioritize bodies nearest `focusWorldPos` whenever EITHER the 16-OBB count cap OR the word-pool budget
    // is exceeded (P2-5), then sort the chosen subset by entityId so buffer layout stays stable!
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
    let wordCursor = 0;

    for (const { body, estimatedWords } of candidates) {
      if (picked.length >= MAX_DYNAMIC_GI_OBBS) break;
      if (wordCursor + estimatedWords > DYNAMIC_VOXEL_POOL_WORDS) continue;
      const cached = this.getOrPackSparseBody(body);
      const totalWords = cached.indirectionWords.length + cached.poolWords.length;
      if (wordCursor + totalWords > DYNAMIC_VOXEL_POOL_WORDS) continue;
      picked.push({ body, cached });
      wordCursor += totalWords;
    }

    if (focusWorldPos && exceedsBudget) {
      picked.sort((a, b) => a.body.entityId - b.body.entityId);
    }

    const selected = picked;
    let count = 0;
    wordCursor = 0;
    let anyAwake = false;
    let sig = '';

    for (const { body, cached } of selected) {
      const totalWords = cached.indirectionWords.length + cached.poolWords.length;
      if (!body.sleeping) anyAwake = true;
      const indOff = wordCursor;
      const poolOff = wordCursor + cached.indirectionWords.length;
      sig += `${body.entityId}:${cached.versionId}@${indOff};`;

      // Match ChunkMeshManager.syncDynamicBodies interpolation pose so mesh G-Buffer and GI DDA stay aligned!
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

      const hx = body.volume.sizeX * VOXEL_SIZE_METERS * 0.5;
      const hy = body.volume.sizeY * VOXEL_SIZE_METERS * 0.5;
      const hz = body.volume.sizeZ * VOXEL_SIZE_METERS * 0.5;
      _vCenter.set(hx, hy, hz).applyQuaternion(_qInterp);
      const sphereRadius = Math.hypot(hx, hy, hz) + 0.02;

      const hBase = count * DYNAMIC_GI_OBB_STRIDE_FLOATS;
      headerArr[hBase + 0] = px;
      headerArr[hBase + 1] = py;
      headerArr[hBase + 2] = pz;
      headerArr[hBase + 3] = indOff;

      headerArr[hBase + 4] = -_qInterp.x;
      headerArr[hBase + 5] = -_qInterp.y;
      headerArr[hBase + 6] = -_qInterp.z;
      headerArr[hBase + 7] = _qInterp.w;

      headerArr[hBase + 8] = body.volume.bricksX;
      headerArr[hBase + 9] = body.volume.bricksY;
      headerArr[hBase + 10] = body.volume.bricksZ;
      headerArr[hBase + 11] = poolOff;

      headerArr[hBase + 12] = px + _vCenter.x;
      headerArr[hBase + 13] = py + _vCenter.y;
      headerArr[hBase + 14] = pz + _vCenter.z;
      headerArr[hBase + 15] = sphereRadius;

      wordCursor += totalWords;
      count++;
    }

    // Keep cached size/pack entries for living (even temporarily oversized) bodies; evict only destroyed ones
    for (const oldId of this.cachedDynBodies.keys()) {
      if (!aliveIds.has(oldId)) this.cachedDynBodies.delete(oldId);
    }

    const layoutChanged = sig !== this.prevLayoutSignature;
    if (layoutChanged) {
      this.prevLayoutSignature = sig;
      let writePos = 0;
      for (const { cached } of selected) {
        gpuWords.set(cached.indirectionWords, writePos);
        writePos += cached.indirectionWords.length;
        gpuWords.set(cached.poolWords, writePos);
        writePos += cached.poolWords.length;
      }
      if (writePos > 0) {
        this.dynamicVoxelsAttr.addUpdateRange(0, writePos);
        this.dynamicVoxelsAttr.needsUpdate = true;
      }
    }

    if (count > 0) {
      this.dynamicObbsAttr.addUpdateRange(0, count * DYNAMIC_GI_OBB_STRIDE_FLOATS);
      this.dynamicObbsAttr.needsUpdate = true;
    }

    return { count, anyAwake, layoutChanged };
  }

  private getOrPackSparseBody(body: DynamicVoxelBody): CachedDynamicSparse {
    const existing = this.cachedDynBodies.get(body.entityId);
    if (existing && existing.revision === body.meshRevision && existing.volume === body.volume) {
      return existing;
    }

    const vol = body.volume;
    const indWords = new Uint32Array(vol.indirection.length);
    const slotRemap = new Map<number, number>();
    const activeSlots: number[] = [];

    for (let i = 0; i < vol.indirection.length; i++) {
      const entry = vol.indirection[i];
      if (entry === 0) continue;
      if (decodeCellKind(entry) === CELL_MIXED) {
        const origSlot = decodeCellValue(entry);
        let compactSlot = slotRemap.get(origSlot);
        if (compactSlot === undefined) {
          compactSlot = activeSlots.length;
          slotRemap.set(origSlot, compactSlot);
          activeSlots.push(origSlot);
        }
        indWords[i] = encodeMixedCell(compactSlot);
      } else {
        indWords[i] = entry;
      }
    }

    const poolWords = new Uint32Array(activeSlots.length * BRICK_U32_COUNT);
    for (let i = 0; i < activeSlots.length; i++) {
      const src = activeSlots[i] * BRICK_U32_COUNT;
      poolWords.set(vol.brickPool32.subarray(src, src + BRICK_U32_COUNT), i * BRICK_U32_COUNT);
    }

    const record: CachedDynamicSparse = {
      revision: body.meshRevision,
      volume: vol,
      versionId: this.nextPackVersion++,
      indirectionWords: indWords,
      poolWords,
    };
    this.cachedDynBodies.set(body.entityId, record);
    return record;
  }
}

const _q0 = new Quaternion();
const _q1 = new Quaternion();
const _qInterp = new Quaternion();
const _vCenter = new Vector3();
