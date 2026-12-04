import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_KIND_SHIFT,
  CELL_SOLID,
  CELL_VALUE_MASK,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import type { MaterialRegistry } from '../materials/material-registry.ts';
import type { VoxelVolume } from './voxel-volume.ts';

/** Floats per material in `PaddedChunkInput.materialUvLut`. */
export const MATERIAL_UV_LUT_STRIDE = 3;

export interface ChunkSurfaceBuffers {
  /** 3 floats per vertex: volume-local position in meters. */
  positions: Float32Array;
  /** 3 floats per vertex: unit axis normal. */
  normals: Float32Array;
  /** 2 floats per vertex: repeating UV in physical meters / uvScaleMeters. */
  uvs: Float32Array;
  /** 3 floats per vertex: [textureLayer, aoFactor (0..1), materialId]. */
  materialData: Float32Array;
  /** Triangle indices (CCW front-facing). */
  indices: Uint32Array;
  quadCount: number;
}

/** The opaque surface of a chunk, plus its see-through surface when it has one. */
export interface ChunkMeshBuffers extends ChunkSurfaceBuffers {
  /**
   * Faces of see-through voxels (glass) that border air, meshed apart from the opaque surface so they can be
   * drawn in their own pass. Null when the chunk has none.
   */
  transmissive: ChunkSurfaceBuffers | null;
}

export interface PaddedChunkInput {
  /** Padded (chunkSize + 2)^3 voxel slice including 1-voxel halo for neighbor culling & AO. */
  paddedVoxels: Uint16Array;
  chunkSize: number;
  /** Base voxel coordinate of chunk origin (cx * chunkSize, cy * chunkSize, cz * chunkSize). */
  originVoxelX: number;
  originVoxelY: number;
  originVoxelZ: number;
  /** Optional volume UV origin offset (preserves texture alignment on detached islands). */
  uvOriginVoxelX: number;
  uvOriginVoxelY: number;
  uvOriginVoxelZ: number;
  enableVertexAO: boolean;
  /** Packed lookup [textureLayer, uvScaleMeters, isTransmissive] indexed by materialId * MATERIAL_UV_LUT_STRIDE. */
  materialUvLut: Float32Array;
}

export function buildMaterialUvLut(registry: MaterialRegistry): Float32Array {
  const count = Math.max(256, registry.getMaxId() + 1);
  const lut = new Float32Array(count * MATERIAL_UV_LUT_STRIDE);
  for (let i = 0; i < count; i++) {
    lut[i * MATERIAL_UV_LUT_STRIDE + 1] = 1.0;
  }
  for (const mat of registry.getAll()) {
    const base = mat.id * MATERIAL_UV_LUT_STRIDE;
    lut[base] = mat.textureLayer;
    lut[base + 1] = mat.uvScaleMeters > 0 ? mat.uvScaleMeters : 1.0;
    lut[base + 2] = mat.transmission ? 1 : 0;
  }
  return lut;
}

/**
 * Extracts a (chunkSize + 2)^3 padded Uint16Array slice for zero-copy Transferable dispatch to a Web Worker.
 * Returns null if the interior chunk contains zero occupied voxels.
 *
 * Copies brick by brick (a row at a time) instead of looking every voxel up through the indirection grid.
 */
export function extractPaddedChunkVoxels(
  volume: VoxelVolume,
  cx: number,
  cy: number,
  cz: number,
): Uint16Array | null {
  const cs = volume.chunkSize;
  const pad = cs + 2;
  const baseX = cx * cs;
  const baseY = cy * cs;
  const baseZ = cz * cs;
  const { indirection, bricksX, bricksY, bricksZ } = volume;
  const pool16 = volume.brickPool16;

  // Bricks of the chunk itself (chunk edges fall on brick edges), clipped to the volume
  const chunkBricks = cs >>> BRICK_SHIFT;
  const ibx0 = baseX >>> BRICK_SHIFT;
  const iby0 = baseY >>> BRICK_SHIFT;
  const ibz0 = baseZ >>> BRICK_SHIFT;
  const ibx1 = Math.min(bricksX, ibx0 + chunkBricks) - 1;
  const iby1 = Math.min(bricksY, iby0 + chunkBricks) - 1;
  const ibz1 = Math.min(bricksZ, ibz0 + chunkBricks) - 1;

  let hasInteriorBrick = false;
  findBrick: for (let bz = ibz0; bz <= ibz1; bz++) {
    for (let by = iby0; by <= iby1; by++) {
      const rowBase = bricksX * (by + bricksY * bz);
      for (let bx = ibx0; bx <= ibx1; bx++) {
        if (indirection[rowBase + bx] !== CELL_EMPTY) {
          hasInteriorBrick = true;
          break findBrick;
        }
      }
    }
  }
  if (!hasInteriorBrick) return null;

  const out = new Uint16Array(pad * pad * pad);
  let hasInteriorSolid = false;

  // Voxel range of the padded region that lies inside the volume, and the bricks it touches
  const x0 = Math.max(0, baseX - 1);
  const y0 = Math.max(0, baseY - 1);
  const z0 = Math.max(0, baseZ - 1);
  const x1 = Math.min(volume.sizeX - 1, baseX + cs);
  const y1 = Math.min(volume.sizeY - 1, baseY + cs);
  const z1 = Math.min(volume.sizeZ - 1, baseZ + cs);

  for (let bz = z0 >>> BRICK_SHIFT; bz <= z1 >>> BRICK_SHIFT; bz++) {
    const vz0 = Math.max(z0, bz << BRICK_SHIFT);
    const vz1 = Math.min(z1, (bz << BRICK_SHIFT) + BRICK_MASK);
    for (let by = y0 >>> BRICK_SHIFT; by <= y1 >>> BRICK_SHIFT; by++) {
      const vy0 = Math.max(y0, by << BRICK_SHIFT);
      const vy1 = Math.min(y1, (by << BRICK_SHIFT) + BRICK_MASK);
      const rowBase = bricksX * (by + bricksY * bz);
      for (let bx = x0 >>> BRICK_SHIFT; bx <= x1 >>> BRICK_SHIFT; bx++) {
        const entry = indirection[rowBase + bx];
        if (entry === CELL_EMPTY) continue;

        const vx0 = Math.max(x0, bx << BRICK_SHIFT);
        const vx1 = Math.min(x1, (bx << BRICK_SHIFT) + BRICK_MASK);
        const runLength = vx1 - vx0 + 1;
        const interior =
          bx >= ibx0 && bx <= ibx1 && by >= iby0 && by <= iby1 && bz >= ibz0 && bz <= ibz1;

        if (entry >>> CELL_KIND_SHIFT === CELL_SOLID) {
          const material = entry & CELL_VALUE_MASK;
          for (let vz = vz0; vz <= vz1; vz++) {
            for (let vy = vy0; vy <= vy1; vy++) {
              const dst = ((vz - baseZ + 1) * pad + (vy - baseY + 1)) * pad + (vx0 - baseX + 1);
              out.fill(material, dst, dst + runLength);
            }
          }
          if (interior) hasInteriorSolid = true;
          continue;
        }

        const slotBase = (entry & CELL_VALUE_MASK) * BRICK_VOXEL_COUNT;
        let anySolid = 0;
        for (let vz = vz0; vz <= vz1; vz++) {
          for (let vy = vy0; vy <= vy1; vy++) {
            const dst = ((vz - baseZ + 1) * pad + (vy - baseY + 1)) * pad + (vx0 - baseX + 1);
            const src =
              slotBase + ((vx0 & BRICK_MASK) | ((vy & BRICK_MASK) << 3) | ((vz & BRICK_MASK) << 6));
            for (let i = 0; i < runLength; i++) {
              const material = pool16[src + i];
              out[dst + i] = material;
              anySolid |= material;
            }
          }
        }
        if (interior && anySolid !== 0) hasInteriorSolid = true;
      }
    }
  }

  return hasInteriorSolid ? out : null;
}

// Reusable module-level synchronous scratch buffers (avoids dynamic JS array boxing & per-chunk allocations)
let maskScratch = new Int32Array(1024);
let transFlagsScratch = new Uint8Array(256);
let cachedUvLutRef: Float32Array | null = null;

let quadCap = 1024;
let posScratch = new Float32Array(quadCap * 12);
let normScratch = new Float32Array(quadCap * 12);
let uvScratch = new Float32Array(quadCap * 8);
let matScratch = new Float32Array(quadCap * 12);
let idxScratch = new Uint32Array(quadCap * 6);

/**
 * How far, in voxels, every quad edge is pushed out (0.3 mm at 0.1 m voxels), so neighbouring quads overlap and
 * leave no rasterization crack. GPUs place vertices to a 256th of a pixel; at 1080p and a 70 degree field of view
 * 0.3 mm still covers that out to about 60 m on a surface seen face-on, while up close it grows a block by less
 * than a pixel. Seen at a grazing angle the overlap shrinks along the view, so a far floor seam can still let a
 * rare pixel through to the sky; the composite pass verifies and heals those against the voxel volume.
 */
const QUAD_OVERLAP_VOXELS = 0.003;

function growQuadScratch(): void {
  quadCap *= 2;
  const growF32 = (old: Float32Array, len: number) => {
    const next = new Float32Array(len);
    next.set(old);
    return next;
  };
  posScratch = growF32(posScratch, quadCap * 12);
  normScratch = growF32(normScratch, quadCap * 12);
  uvScratch = growF32(uvScratch, quadCap * 8);
  matScratch = growF32(matScratch, quadCap * 12);
  const nextIdx = new Uint32Array(quadCap * 6);
  nextIdx.set(idxScratch);
  idxScratch = nextIdx;
}

function getTransmissiveFlags(materialUvLut: Float32Array): Uint8Array {
  if (cachedUvLutRef === materialUvLut) return transFlagsScratch;
  const slotCount = Math.floor(materialUvLut.length / MATERIAL_UV_LUT_STRIDE);
  if (transFlagsScratch.length < slotCount) {
    transFlagsScratch = new Uint8Array(slotCount);
  } else {
    transFlagsScratch.fill(0, 0, slotCount);
  }
  for (let id = 1; id < slotCount; id++) {
    transFlagsScratch[id] = materialUvLut[id * MATERIAL_UV_LUT_STRIDE + 2] > 0 ? 1 : 0;
  }
  cachedUvLutRef = materialUvLut;
  return transFlagsScratch;
}

const EMPTY_SURFACE: ChunkSurfaceBuffers = {
  positions: new Float32Array(0),
  normals: new Float32Array(0),
  uvs: new Float32Array(0),
  materialData: new Float32Array(0),
  indices: new Uint32Array(0),
  quadCount: 0,
};

/**
 * Pure headless Greedy Mesher operating on a padded (chunkSize + 2)^3 buffer.
 * Merges coplanar adjacent faces with identical materialId and AO signature,
 * and computes seamless volume-local world-meter UVs for DataArrayTexture tiling.
 *
 * Uses linear pointer strides, per-axis 32-bit slice occupancy bitmasks, and flat TypedArray output scratch
 * buffers with zero closures or per-voxel array allocations.
 */
export function greedyMeshPaddedChunk(input: PaddedChunkInput): ChunkMeshBuffers {
  const { paddedVoxels, chunkSize: cs, materialUvLut } = input;
  const pad = cs + 2;
  const pad2 = pad * pad;
  const baseOrigin = pad2 + pad + 1;

  const isTrans = getTransmissiveFlags(materialUvLut);
  const transLen = Math.floor(materialUvLut.length / MATERIAL_UV_LUT_STRIDE);

  let opaqueMask0 = 0;
  let opaqueMask1 = 0;
  let opaqueMask2 = 0;
  let glassMask0 = 0;
  let glassMask1 = 0;
  let glassMask2 = 0;
  let haloHasGlass = false;

  if (cs <= 32) {
    for (let z = 0; z < cs; z++) {
      const zBit = 1 << z;
      const zBase = baseOrigin + z * pad2;
      let zOpaque = 0;
      let zGlass = 0;
      for (let y = 0; y < cs; y++) {
        const yBit = 1 << y;
        const rowBase = zBase + y * pad;
        let yOpaque = 0;
        let yGlass = 0;
        for (let x = 0; x < cs; x++) {
          const mat = paddedVoxels[rowBase + x];
          if (mat === AIR_MATERIAL_ID) continue;
          const xBit = 1 << x;
          if (mat < transLen && isTrans[mat] !== 0) {
            glassMask0 |= xBit;
            yGlass = 1;
          } else {
            opaqueMask0 |= xBit;
            yOpaque = 1;
          }
        }
        if (yOpaque !== 0) {
          opaqueMask1 |= yBit;
          zOpaque = 1;
        }
        if (yGlass !== 0) {
          glassMask1 |= yBit;
          zGlass = 1;
        }
      }
      if (zOpaque !== 0) opaqueMask2 |= zBit;
      if (zGlass !== 0) glassMask2 |= zBit;
    }

    // Check all 6 outer 1-voxel boundary planes (including edges & corners for diagonal Vertex AO!)
    // only when interior has no glass, so opaque faces bordering or diagonally touching an adjacent
    // chunk's glass still mesh and shade identically across chunk seams.
    if (glassMask2 === 0 && opaqueMask2 !== 0) {
      const last = cs + 1;
      const zFaces = [0, last * pad2];
      checkHalo: for (let f = 0; f < 2; f++) {
        const fBase = zFaces[f];
        for (let py = 0; py <= last; py++) {
          const rBase = fBase + py * pad;
          for (let px = 0; px <= last; px++) {
            const m = paddedVoxels[rBase + px];
            if (m !== 0 && m < transLen && isTrans[m] !== 0) {
              haloHasGlass = true;
              break checkHalo;
            }
          }
        }
      }
      if (!haloHasGlass) {
        checkHaloXY: for (let pz = 1; pz <= cs; pz++) {
          const zB = pz * pad2;
          // y = -1 and y = cs rows (including x = -1 and x = cs edge columns)
          const r0 = zB;
          const r1 = zB + last * pad;
          for (let px = 0; px <= last; px++) {
            const m0 = paddedVoxels[r0 + px];
            const m1 = paddedVoxels[r1 + px];
            if (
              (m0 !== 0 && m0 < transLen && isTrans[m0] !== 0) ||
              (m1 !== 0 && m1 < transLen && isTrans[m1] !== 0)
            ) {
              haloHasGlass = true;
              break checkHaloXY;
            }
          }
          // x = -1 and x = cs interior columns
          for (let py = 1; py <= cs; py++) {
            const rB = zB + py * pad;
            const m0 = paddedVoxels[rB];
            const m1 = paddedVoxels[rB + last];
            if (
              (m0 !== 0 && m0 < transLen && isTrans[m0] !== 0) ||
              (m1 !== 0 && m1 < transLen && isTrans[m1] !== 0)
            ) {
              haloHasGlass = true;
              break checkHaloXY;
            }
          }
        }
      }
    }
  } else {
    opaqueMask0 = -1;
    opaqueMask1 = -1;
    opaqueMask2 = -1;
    for (let i = 0; i < paddedVoxels.length; i++) {
      const m = paddedVoxels[i];
      if (m !== 0 && m < transLen && isTrans[m] !== 0) {
        glassMask0 = -1;
        glassMask1 = -1;
        glassMask2 = -1;
        break;
      }
    }
  }

  const anyGlassInPadded = glassMask2 !== 0 || haloHasGlass;
  const opaque =
    opaqueMask2 === 0
      ? {
          positions: EMPTY_SURFACE.positions.slice(),
          normals: EMPTY_SURFACE.normals.slice(),
          uvs: EMPTY_SURFACE.uvs.slice(),
          materialData: EMPTY_SURFACE.materialData.slice(),
          indices: EMPTY_SURFACE.indices.slice(),
          quadCount: 0,
        }
      : greedyMeshSurfaceFast(
          input,
          false,
          anyGlassInPadded,
          isTrans,
          transLen,
          opaqueMask0,
          opaqueMask1,
          opaqueMask2,
        );

  if (glassMask2 === 0) {
    return { ...opaque, transmissive: null };
  }

  const transmissive = greedyMeshSurfaceFast(
    input,
    true,
    true,
    isTrans,
    transLen,
    glassMask0,
    glassMask1,
    glassMask2,
  );
  return { ...opaque, transmissive: transmissive.quadCount > 0 ? transmissive : null };
}

function greedyMeshSurfaceFast(
  input: PaddedChunkInput,
  transmissivePass: boolean,
  anyGlassInPadded: boolean,
  isTrans: Uint8Array,
  transLen: number,
  sliceMask0: number,
  sliceMask1: number,
  sliceMask2: number,
): ChunkSurfaceBuffers {
  const {
    paddedVoxels,
    chunkSize: cs,
    originVoxelX,
    originVoxelY,
    originVoxelZ,
    uvOriginVoxelX,
    uvOriginVoxelY,
    uvOriginVoxelZ,
    materialUvLut,
  } = input;
  const enableVertexAO = input.enableVertexAO && !transmissivePass;

  const pad = cs + 2;
  const pad2 = pad * pad;
  const baseOrigin = pad2 + pad + 1;
  const maskLen = cs * cs;
  if (maskScratch.length < maskLen) {
    maskScratch = new Int32Array(maskLen);
  }
  const mask = maskScratch;

  const uvLutLen = materialUvLut.length;
  const uvBaseX = originVoxelX + uvOriginVoxelX;
  const uvBaseY = originVoxelY + uvOriginVoxelY;
  const uvBaseZ = originVoxelZ + uvOriginVoxelZ;

  let quadCount = 0;

  for (let axis = 0; axis < 3; axis++) {
    const sliceMask = axis === 0 ? sliceMask0 : axis === 1 ? sliceMask1 : sliceMask2;
    if (sliceMask === 0) continue;

    const dStride = axis === 0 ? 1 : axis === 1 ? pad : pad2;
    const uStride = axis === 0 ? pad : axis === 1 ? pad2 : 1;
    const vStride = axis === 0 ? pad2 : axis === 1 ? 1 : pad;

    // Precompute AO neighbor offsets on the coplanar air slice
    const offUm = -uStride;
    const offUp = uStride;
    const offVm = -vStride;
    const offVp = vStride;
    const offUmVm = -uStride - vStride;
    const offUpVm = uStride - vStride;
    const offUpVp = uStride + vStride;
    const offUmVp = -uStride + vStride;

    for (let dirSign = -1; dirSign <= 1; dirSign += 2) {
      const normalX = axis === 0 ? dirSign : 0;
      const normalY = axis === 1 ? dirSign : 0;
      const normalZ = axis === 2 ? dirSign : 0;
      const dirOffset = dirSign * dStride;
      const faceShift = dirSign > 0 ? 1 : 0;

      for (let d = 0; d < cs; d++) {
        if (cs <= 32 && (sliceMask & (1 << d)) === 0) continue;

        const sliceBase = baseOrigin + d * dStride;
        let maskEmpty = true;
        let n = 0;

        if (!anyGlassInPadded) {
          // Fast path (99% of chunks): zero glass anywhere in padded chunk, so `mat !== 0` is strictly opaque!
          for (let v = 0; v < cs; v++) {
            let pIdx = sliceBase + v * vStride;
            for (let u = 0; u < cs; u++, pIdx += uStride, n++) {
              const mat = paddedVoxels[pIdx];
              const nIdx = pIdx + dirOffset;
              if (mat === AIR_MATERIAL_ID || paddedVoxels[nIdx] !== AIR_MATERIAL_ID) {
                mask[n] = 0;
                continue;
              }

              let aoPacked = 0xff;
              if (enableVertexAO) {
                const um = paddedVoxels[nIdx + offUm] !== AIR_MATERIAL_ID ? 1 : 0;
                const up = paddedVoxels[nIdx + offUp] !== AIR_MATERIAL_ID ? 1 : 0;
                const vm = paddedVoxels[nIdx + offVm] !== AIR_MATERIAL_ID ? 1 : 0;
                const vp = paddedVoxels[nIdx + offVp] !== AIR_MATERIAL_ID ? 1 : 0;
                const umvm = paddedVoxels[nIdx + offUmVm] !== AIR_MATERIAL_ID ? 1 : 0;
                const upvm = paddedVoxels[nIdx + offUpVm] !== AIR_MATERIAL_ID ? 1 : 0;
                const upvp = paddedVoxels[nIdx + offUpVp] !== AIR_MATERIAL_ID ? 1 : 0;
                const umvp = paddedVoxels[nIdx + offUmVp] !== AIR_MATERIAL_ID ? 1 : 0;

                const ao00 = um & vm ? 0 : 3 - (um + vm + umvm);
                const ao10 = up & vm ? 0 : 3 - (up + vm + upvm);
                const ao11 = up & vp ? 0 : 3 - (up + vp + upvp);
                const ao01 = um & vp ? 0 : 3 - (um + vp + umvp);
                aoPacked = ao00 | (ao10 << 2) | (ao11 << 4) | (ao01 << 6);
              }

              mask[n] = (mat & 0xffff) | (aoPacked << 16);
              maskEmpty = false;
            }
          }
        } else if (!transmissivePass) {
          // Opaque pass in a chunk touching glass
          for (let v = 0; v < cs; v++) {
            let pIdx = sliceBase + v * vStride;
            for (let u = 0; u < cs; u++, pIdx += uStride, n++) {
              const mat = paddedVoxels[pIdx];
              if (mat === AIR_MATERIAL_ID || (mat < transLen && isTrans[mat] !== 0)) {
                mask[n] = 0;
                continue;
              }
              const nIdx = pIdx + dirOffset;
              const neighbor = paddedVoxels[nIdx];
              if (
                neighbor !== AIR_MATERIAL_ID &&
                !(neighbor < transLen && isTrans[neighbor] !== 0)
              ) {
                mask[n] = 0;
                continue;
              }

              let aoPacked = 0xff;
              if (enableVertexAO) {
                const mUm = paddedVoxels[nIdx + offUm];
                const mUp = paddedVoxels[nIdx + offUp];
                const mVm = paddedVoxels[nIdx + offVm];
                const mVp = paddedVoxels[nIdx + offVp];
                const mUmVm = paddedVoxels[nIdx + offUmVm];
                const mUpVm = paddedVoxels[nIdx + offUpVm];
                const mUpVp = paddedVoxels[nIdx + offUpVp];
                const mUmVp = paddedVoxels[nIdx + offUmVp];

                const um = mUm !== 0 && !(mUm < transLen && isTrans[mUm] !== 0) ? 1 : 0;
                const up = mUp !== 0 && !(mUp < transLen && isTrans[mUp] !== 0) ? 1 : 0;
                const vm = mVm !== 0 && !(mVm < transLen && isTrans[mVm] !== 0) ? 1 : 0;
                const vp = mVp !== 0 && !(mVp < transLen && isTrans[mVp] !== 0) ? 1 : 0;
                const umvm = mUmVm !== 0 && !(mUmVm < transLen && isTrans[mUmVm] !== 0) ? 1 : 0;
                const upvm = mUpVm !== 0 && !(mUpVm < transLen && isTrans[mUpVm] !== 0) ? 1 : 0;
                const upvp = mUpVp !== 0 && !(mUpVp < transLen && isTrans[mUpVp] !== 0) ? 1 : 0;
                const umvp = mUmVp !== 0 && !(mUmVp < transLen && isTrans[mUmVp] !== 0) ? 1 : 0;

                const ao00 = um & vm ? 0 : 3 - (um + vm + umvm);
                const ao10 = up & vm ? 0 : 3 - (up + vm + upvm);
                const ao11 = up & vp ? 0 : 3 - (up + vp + upvp);
                const ao01 = um & vp ? 0 : 3 - (um + vp + umvp);
                aoPacked = ao00 | (ao10 << 2) | (ao11 << 4) | (ao01 << 6);
              }

              mask[n] = (mat & 0xffff) | (aoPacked << 16);
              maskEmpty = false;
            }
          }
        } else {
          // Transmissive (glass) pass: only faces bordering air, no vertex AO
          for (let v = 0; v < cs; v++) {
            let pIdx = sliceBase + v * vStride;
            for (let u = 0; u < cs; u++, pIdx += uStride, n++) {
              const mat = paddedVoxels[pIdx];
              if (
                mat === AIR_MATERIAL_ID ||
                mat >= transLen ||
                isTrans[mat] === 0 ||
                paddedVoxels[pIdx + dirOffset] !== AIR_MATERIAL_ID
              ) {
                mask[n] = 0;
                continue;
              }
              mask[n] = (mat & 0xffff) | (0xff << 16);
              maskEmpty = false;
            }
          }
        }

        if (maskEmpty) continue;

        const dPlane = d + faceShift;

        // Greedy 2D rectangle merge over cs x cs mask
        n = 0;
        for (let j = 0; j < cs; j++) {
          for (let i = 0; i < cs; ) {
            const cell = mask[n];
            if (cell === 0) {
              i++;
              n++;
              continue;
            }

            let width = 1;
            while (i + width < cs && mask[n + width] === cell) {
              width++;
            }

            let height = 1;
            outer: while (j + height < cs) {
              const rowStart = n + height * cs;
              for (let k = 0; k < width; k++) {
                if (mask[rowStart + k] !== cell) {
                  break outer;
                }
              }
              height++;
            }

            for (let hj = 0; hj < height; hj++) {
              const rowStart = n + hj * cs;
              mask.fill(0, rowStart, rowStart + width);
            }

            if (quadCount === quadCap) {
              growQuadScratch();
            }

            const matId = cell & 0xffff;
            const aoPacked = (cell >>> 16) & 0xff;
            const ao00 = (aoPacked & 3) * 0.22 + 0.34;
            const ao10 = ((aoPacked >>> 2) & 3) * 0.22 + 0.34;
            const ao11 = ((aoPacked >>> 4) & 3) * 0.22 + 0.34;
            const ao01 = ((aoPacked >>> 6) & 3) * 0.22 + 0.34;

            const lutIdx = matId * MATERIAL_UV_LUT_STRIDE;
            const texLayer = lutIdx < uvLutLen ? materialUvLut[lutIdx] : 0;
            const uvScale = lutIdx + 1 < uvLutLen ? materialUvLut[lutIdx + 1] : 1.0;
            const metersPerVoxelUv = VOXEL_SIZE_METERS / uvScale;

            let c0: number;
            let c1: number;
            let c2: number;
            let du0 = 0;
            let du1 = 0;
            let du2 = 0;
            let dv0 = 0;
            let dv1 = 0;
            let dv2 = 0;
            let uvOriginU: number;
            let uvOriginV: number;
            let swapUv: boolean;

            if (axis === 0) {
              c0 = dPlane;
              c1 = i;
              c2 = j;
              du1 = width;
              dv2 = height;
              uvOriginU = (uvBaseZ + c2) * metersPerVoxelUv;
              uvOriginV = (uvBaseY + c1) * metersPerVoxelUv;
              swapUv = true;
            } else if (axis === 1) {
              c0 = j;
              c1 = dPlane;
              c2 = i;
              du2 = width;
              dv0 = height;
              uvOriginU = (uvBaseX + c0) * metersPerVoxelUv;
              uvOriginV = (uvBaseZ + c2) * metersPerVoxelUv;
              swapUv = true;
            } else {
              c0 = i;
              c1 = j;
              c2 = dPlane;
              du0 = width;
              dv1 = height;
              uvOriginU = (uvBaseX + c0) * metersPerVoxelUv;
              uvOriginV = (uvBaseY + c1) * metersPerVoxelUv;
              swapUv = false;
            }

            const ix0 = originVoxelX + c0;
            const iy0 = originVoxelY + c1;
            const iz0 = originVoxelZ + c2;

            // Close the cracks where quads meet: a quad's corner lying on another quad's edge (a T-junction)
            // rasterizes with its own rounding, so a pixel on the shared line can be covered by neither quad
            // and show whatever lies behind the wall. Every edge is pushed out by a hair, so the quads of a
            // surface overlap and the faces at an edge reach just past each other. Glass is left exact, so it
            // is never blended twice.
            const grow = transmissivePass ? 0 : QUAD_OVERLAP_VOXELS;
            // Unit steps along the quad's width (u) and height (v)
            const u0 = du0 / width;
            const u1 = du1 / width;
            const u2 = du2 / width;
            const v0 = dv0 / height;
            const v1 = dv1 / height;
            const v2 = dv2 / height;
            const uLo = -grow;
            const uHi = width + grow;
            const vLo = -grow;
            const vHi = height + grow;

            const pOff = quadCount * 12;
            posScratch[pOff] = (ix0 + u0 * uLo + v0 * vLo) * VOXEL_SIZE_METERS;
            posScratch[pOff + 1] = (iy0 + u1 * uLo + v1 * vLo) * VOXEL_SIZE_METERS;
            posScratch[pOff + 2] = (iz0 + u2 * uLo + v2 * vLo) * VOXEL_SIZE_METERS;
            posScratch[pOff + 3] = (ix0 + u0 * uHi + v0 * vLo) * VOXEL_SIZE_METERS;
            posScratch[pOff + 4] = (iy0 + u1 * uHi + v1 * vLo) * VOXEL_SIZE_METERS;
            posScratch[pOff + 5] = (iz0 + u2 * uHi + v2 * vLo) * VOXEL_SIZE_METERS;
            posScratch[pOff + 6] = (ix0 + u0 * uHi + v0 * vHi) * VOXEL_SIZE_METERS;
            posScratch[pOff + 7] = (iy0 + u1 * uHi + v1 * vHi) * VOXEL_SIZE_METERS;
            posScratch[pOff + 8] = (iz0 + u2 * uHi + v2 * vHi) * VOXEL_SIZE_METERS;
            posScratch[pOff + 9] = (ix0 + u0 * uLo + v0 * vHi) * VOXEL_SIZE_METERS;
            posScratch[pOff + 10] = (iy0 + u1 * uLo + v1 * vHi) * VOXEL_SIZE_METERS;
            posScratch[pOff + 11] = (iz0 + u2 * uLo + v2 * vHi) * VOXEL_SIZE_METERS;

            normScratch[pOff] = normalX;
            normScratch[pOff + 1] = normalY;
            normScratch[pOff + 2] = normalZ;
            normScratch[pOff + 3] = normalX;
            normScratch[pOff + 4] = normalY;
            normScratch[pOff + 5] = normalZ;
            normScratch[pOff + 6] = normalX;
            normScratch[pOff + 7] = normalY;
            normScratch[pOff + 8] = normalZ;
            normScratch[pOff + 9] = normalX;
            normScratch[pOff + 10] = normalY;
            normScratch[pOff + 11] = normalZ;

            // Texture coordinates follow world position, so the pushed-out edges carry them along unchanged
            const uvU0 = uvOriginU + (swapUv ? vLo : uLo) * metersPerVoxelUv;
            const uvU1 = uvOriginU + (swapUv ? vHi : uHi) * metersPerVoxelUv;
            const uvV0 = uvOriginV + (swapUv ? uLo : vLo) * metersPerVoxelUv;
            const uvV1 = uvOriginV + (swapUv ? uHi : vHi) * metersPerVoxelUv;
            const uvOff = quadCount * 8;
            if (swapUv) {
              uvScratch[uvOff] = uvU0;
              uvScratch[uvOff + 1] = uvV0;
              uvScratch[uvOff + 2] = uvU0;
              uvScratch[uvOff + 3] = uvV1;
              uvScratch[uvOff + 4] = uvU1;
              uvScratch[uvOff + 5] = uvV1;
              uvScratch[uvOff + 6] = uvU1;
              uvScratch[uvOff + 7] = uvV0;
            } else {
              uvScratch[uvOff] = uvU0;
              uvScratch[uvOff + 1] = uvV0;
              uvScratch[uvOff + 2] = uvU1;
              uvScratch[uvOff + 3] = uvV0;
              uvScratch[uvOff + 4] = uvU1;
              uvScratch[uvOff + 5] = uvV1;
              uvScratch[uvOff + 6] = uvU0;
              uvScratch[uvOff + 7] = uvV1;
            }

            matScratch[pOff] = texLayer;
            matScratch[pOff + 1] = ao00;
            matScratch[pOff + 2] = matId;
            matScratch[pOff + 3] = texLayer;
            matScratch[pOff + 4] = ao10;
            matScratch[pOff + 5] = matId;
            matScratch[pOff + 6] = texLayer;
            matScratch[pOff + 7] = ao11;
            matScratch[pOff + 8] = matId;
            matScratch[pOff + 9] = texLayer;
            matScratch[pOff + 10] = ao01;
            matScratch[pOff + 11] = matId;

            const vertBase = quadCount * 4;
            const iOff = quadCount * 6;
            const flipDiag = ao00 + ao11 < ao10 + ao01;
            if (dirSign > 0) {
              if (flipDiag) {
                idxScratch[iOff] = vertBase + 1;
                idxScratch[iOff + 1] = vertBase + 2;
                idxScratch[iOff + 2] = vertBase + 3;
                idxScratch[iOff + 3] = vertBase + 1;
                idxScratch[iOff + 4] = vertBase + 3;
                idxScratch[iOff + 5] = vertBase + 0;
              } else {
                idxScratch[iOff] = vertBase + 0;
                idxScratch[iOff + 1] = vertBase + 1;
                idxScratch[iOff + 2] = vertBase + 2;
                idxScratch[iOff + 3] = vertBase + 0;
                idxScratch[iOff + 4] = vertBase + 2;
                idxScratch[iOff + 5] = vertBase + 3;
              }
            } else if (flipDiag) {
              idxScratch[iOff] = vertBase + 1;
              idxScratch[iOff + 1] = vertBase + 3;
              idxScratch[iOff + 2] = vertBase + 2;
              idxScratch[iOff + 3] = vertBase + 1;
              idxScratch[iOff + 4] = vertBase + 0;
              idxScratch[iOff + 5] = vertBase + 3;
            } else {
              idxScratch[iOff] = vertBase + 0;
              idxScratch[iOff + 1] = vertBase + 2;
              idxScratch[iOff + 2] = vertBase + 1;
              idxScratch[iOff + 3] = vertBase + 0;
              idxScratch[iOff + 4] = vertBase + 3;
              idxScratch[iOff + 5] = vertBase + 2;
            }

            quadCount++;
            i += width;
            n += width;
          }
        }
      }
    }
  }

  return {
    positions: posScratch.slice(0, quadCount * 12),
    normals: normScratch.slice(0, quadCount * 12),
    uvs: uvScratch.slice(0, quadCount * 8),
    materialData: matScratch.slice(0, quadCount * 12),
    indices: idxScratch.slice(0, quadCount * 6),
    quadCount,
  };
}

/** Convenience helper for meshing a chunk directly from a VoxelVolume instance. */
export function greedyMeshChunk(
  volume: VoxelVolume,
  cx: number,
  cy: number,
  cz: number,
  registry: MaterialRegistry,
  enableVertexAO = true,
): ChunkMeshBuffers | null {
  const padded = extractPaddedChunkVoxels(volume, cx, cy, cz);
  if (!padded) return null;
  const cs = volume.chunkSize;
  return greedyMeshPaddedChunk({
    paddedVoxels: padded,
    chunkSize: cs,
    originVoxelX: cx * cs,
    originVoxelY: cy * cs,
    originVoxelZ: cz * cs,
    uvOriginVoxelX: volume.uvOriginVoxel[0],
    uvOriginVoxelY: volume.uvOriginVoxel[1],
    uvOriginVoxelZ: volume.uvOriginVoxel[2],
    enableVertexAO,
    materialUvLut: buildMaterialUvLut(registry),
  });
}
