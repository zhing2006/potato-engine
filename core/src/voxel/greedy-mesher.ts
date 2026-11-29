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

function computeCornerAO(side1: number, side2: number, corner: number): number {
  if (side1 && side2) return 0;
  return 3 - (side1 + side2 + corner);
}

/**
 * Pure headless Greedy Mesher operating on a padded (chunkSize + 2)^3 buffer.
 * Merges coplanar adjacent faces with identical materialId and AO signature,
 * and computes seamless volume-local world-meter UVs for DataArrayTexture tiling.
 *
 * See-through voxels are meshed as a second surface: an opaque voxel shows its face through a see-through
 * neighbor, a see-through voxel only shows a face toward air, and see-through voxels cast no ambient occlusion.
 */
export function greedyMeshPaddedChunk(input: PaddedChunkInput): ChunkMeshBuffers {
  const { paddedVoxels, materialUvLut } = input;
  let hasTransmissive = false;
  for (let i = 0; i < paddedVoxels.length; i++) {
    const lutIdx = paddedVoxels[i] * MATERIAL_UV_LUT_STRIDE + 2;
    if (lutIdx < materialUvLut.length && materialUvLut[lutIdx] > 0) {
      hasTransmissive = true;
      break;
    }
  }

  const opaque = greedyMeshSurface(input, false, hasTransmissive);
  if (!hasTransmissive) return { ...opaque, transmissive: null };
  const transmissive = greedyMeshSurface(input, true, true);
  return { ...opaque, transmissive: transmissive.quadCount > 0 ? transmissive : null };
}

/** Meshes either the opaque surface or the see-through one (`transmissivePass`) of a padded chunk. */
function greedyMeshSurface(
  input: PaddedChunkInput,
  transmissivePass: boolean,
  hasTransmissive: boolean,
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
  // Glass shows no contact shadows of its own
  const enableVertexAO = input.enableVertexAO && !transmissivePass;

  const isSeeThrough = (mat: number): boolean => {
    if (!hasTransmissive) return false;
    const lutIdx = mat * MATERIAL_UV_LUT_STRIDE + 2;
    return lutIdx < materialUvLut.length && materialUvLut[lutIdx] > 0;
  };

  const pad = cs + 2;
  const pad2 = pad * pad;

  const samplePadded = (x: number, y: number, z: number): number => {
    return paddedVoxels[(z + 1) * pad2 + (y + 1) * pad + (x + 1)];
  };

  const mask = new Int32Array(cs * cs);

  const posArr: number[] = [];
  const normArr: number[] = [];
  const uvArr: number[] = [];
  const matArr: number[] = [];
  const idxArr: number[] = [];
  let quadCount = 0;

  const originVoxels = [originVoxelX, originVoxelY, originVoxelZ];
  const uvBaseVoxels = [
    originVoxelX + uvOriginVoxelX,
    originVoxelY + uvOriginVoxelY,
    originVoxelZ + uvOriginVoxelZ,
  ];

  const coord = [0, 0, 0];
  const du = [0, 0, 0];
  const dv = [0, 0, 0];

  // Sweep 3 axes (axis = 0 -> X, 1 -> Y, 2 -> Z), both +1 and -1 face directions
  for (let axis = 0; axis < 3; axis++) {
    const uAxis = (axis + 1) % 3;
    const vAxis = (axis + 2) % 3;

    for (let dirSign = -1; dirSign <= 1; dirSign += 2) {
      const normalX = axis === 0 ? dirSign : 0;
      const normalY = axis === 1 ? dirSign : 0;
      const normalZ = axis === 2 ? dirSign : 0;

      for (let d = 0; d < cs; d++) {
        let maskEmpty = true;
        let n = 0;

        for (let v = 0; v < cs; v++) {
          for (let u = 0; u < cs; u++) {
            coord[axis] = d;
            coord[uAxis] = u;
            coord[vAxis] = v;

            const mat = samplePadded(coord[0], coord[1], coord[2]);
            if (mat === AIR_MATERIAL_ID || isSeeThrough(mat) !== transmissivePass) {
              mask[n++] = 0;
              continue;
            }

            coord[axis] = d + dirSign;
            const neighbor = samplePadded(coord[0], coord[1], coord[2]);
            const faceHidden = transmissivePass
              ? neighbor !== AIR_MATERIAL_ID
              : neighbor !== AIR_MATERIAL_ID && !isSeeThrough(neighbor);
            if (faceHidden) {
              mask[n++] = 0;
              continue;
            }

            let aoPacked = 0xff; // All 4 corners = 3 (1.0 brightness) -> 0b11_11_11_11
            if (enableVertexAO) {
              // Sample 8 coplanar air-layer neighbors around (u, v) at d + dirSign
              const nLayer = d + dirSign;
              const sampleOcc = (duOff: number, dvOff: number): number => {
                coord[axis] = nLayer;
                coord[uAxis] = u + duOff;
                coord[vAxis] = v + dvOff;
                const occluder = samplePadded(coord[0], coord[1], coord[2]);
                return occluder !== AIR_MATERIAL_ID && !isSeeThrough(occluder) ? 1 : 0;
              };

              const um = sampleOcc(-1, 0);
              const up = sampleOcc(1, 0);
              const vm = sampleOcc(0, -1);
              const vp = sampleOcc(0, 1);
              const umvm = sampleOcc(-1, -1);
              const upvm = sampleOcc(1, -1);
              const upvp = sampleOcc(1, 1);
              const umvp = sampleOcc(-1, 1);

              // Corners: c00=(0,0), c10=(1,0), c11=(1,1), c01=(0,1)
              const ao00 = computeCornerAO(um, vm, umvm);
              const ao10 = computeCornerAO(up, vm, upvm);
              const ao11 = computeCornerAO(up, vp, upvp);
              const ao01 = computeCornerAO(um, vp, umvp);
              aoPacked = ao00 | (ao10 << 2) | (ao11 << 4) | (ao01 << 6);
            }

            // Pack 16-bit materialId (1..65535) + 8-bit AO signature into non-zero int32
            mask[n++] = (mat & 0xffff) | (aoPacked << 16);
            maskEmpty = false;
          }
        }

        if (maskEmpty) continue;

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

            // Zero consumed rectangle
            for (let hj = 0; hj < height; hj++) {
              const rowStart = n + hj * cs;
              for (let wk = 0; wk < width; wk++) {
                mask[rowStart + wk] = 0;
              }
            }

            // Emit merged quad
            const matId = cell & 0xffff;
            const aoPacked = (cell >>> 16) & 0xff;
            const ao00 = (aoPacked & 3) * 0.22 + 0.34;
            const ao10 = ((aoPacked >>> 2) & 3) * 0.22 + 0.34;
            const ao11 = ((aoPacked >>> 4) & 3) * 0.22 + 0.34;
            const ao01 = ((aoPacked >>> 6) & 3) * 0.22 + 0.34;

            const lutIdx = matId * MATERIAL_UV_LUT_STRIDE;
            const texLayer = lutIdx < materialUvLut.length ? materialUvLut[lutIdx] : 0;
            const uvScale = lutIdx + 1 < materialUvLut.length ? materialUvLut[lutIdx + 1] : 1.0;
            const metersPerVoxelUv = VOXEL_SIZE_METERS / uvScale;

            coord[axis] = d + (dirSign > 0 ? 1 : 0);
            coord[uAxis] = i;
            coord[vAxis] = j;

            du[0] = 0;
            du[1] = 0;
            du[2] = 0;
            dv[0] = 0;
            dv[1] = 0;
            dv[2] = 0;
            du[uAxis] = width;
            dv[vAxis] = height;

            const ix0 = originVoxels[0] + coord[0];
            const iy0 = originVoxels[1] + coord[1];
            const iz0 = originVoxels[2] + coord[2];

            const v0x = ix0 * VOXEL_SIZE_METERS;
            const v0y = iy0 * VOXEL_SIZE_METERS;
            const v0z = iz0 * VOXEL_SIZE_METERS;

            const v1x = (ix0 + du[0]) * VOXEL_SIZE_METERS;
            const v1y = (iy0 + du[1]) * VOXEL_SIZE_METERS;
            const v1z = (iz0 + du[2]) * VOXEL_SIZE_METERS;

            const v2x = (ix0 + du[0] + dv[0]) * VOXEL_SIZE_METERS;
            const v2y = (iy0 + du[1] + dv[1]) * VOXEL_SIZE_METERS;
            const v2z = (iz0 + du[2] + dv[2]) * VOXEL_SIZE_METERS;

            const v3x = (ix0 + dv[0]) * VOXEL_SIZE_METERS;
            const v3y = (iy0 + dv[1]) * VOXEL_SIZE_METERS;
            const v3z = (iz0 + dv[2]) * VOXEL_SIZE_METERS;

            const vertBase = posArr.length / 3;

            // Compute consistent planar world-meter UVs so textures never stretch or mirror awkwardly
            // For Y faces (axis=1): U along X, V along Z. For X/Z walls: U horizontal, V vertical (+Y up).
            let uAxisUv = uAxis;
            let vAxisUv = vAxis;
            let swapUv = false;
            if (axis === 0) {
              // uAxis=Y, vAxis=Z -> put Z horizontal (U), Y vertical (V)
              uAxisUv = vAxis;
              vAxisUv = uAxis;
              swapUv = true;
            } else if (axis === 1) {
              // uAxis=Z, vAxis=X -> put X as U, Z as V
              uAxisUv = vAxis;
              vAxisUv = uAxis;
              swapUv = true;
            }
            // axis === 2: uAxis=X (horizontal U), vAxis=Y (vertical V) -> swapUv = false

            const uvOriginU = (uvBaseVoxels[uAxisUv] + coord[uAxisUv]) * metersPerVoxelUv;
            const uvOriginV = (uvBaseVoxels[vAxisUv] + coord[vAxisUv]) * metersPerVoxelUv;
            const dU = (swapUv ? height : width) * metersPerVoxelUv;
            const dV = (swapUv ? width : height) * metersPerVoxelUv;

            // 4 corners: v0=(0,0), v1=(du,0), v2=(du,dv), v3=(0,dv)
            // Computed from exact integer voxel sums before scaling so shared edges match bit-for-bit in Float32.
            posArr.push(v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z);

            for (let c = 0; c < 4; c++) {
              normArr.push(normalX, normalY, normalZ);
            }

            if (swapUv) {
              uvArr.push(
                uvOriginU,
                uvOriginV,
                uvOriginU,
                uvOriginV + dV,
                uvOriginU + dU,
                uvOriginV + dV,
                uvOriginU + dU,
                uvOriginV,
              );
            } else {
              uvArr.push(
                uvOriginU,
                uvOriginV,
                uvOriginU + dU,
                uvOriginV,
                uvOriginU + dU,
                uvOriginV + dV,
                uvOriginU,
                uvOriginV + dV,
              );
            }

            matArr.push(
              texLayer,
              ao00,
              matId,
              texLayer,
              ao10,
              matId,
              texLayer,
              ao11,
              matId,
              texLayer,
              ao01,
              matId,
            );

            // Prevent AO diagonal anisotropy by choosing the brighter diagonal; maintain CCW winding!
            // Note: basis (axis, uAxis, vAxis) is always right-handed ((axis+1)%3, (axis+2)%3),
            // so du x dv points in +axis! Thus dirSign > 0 needs (0,1,2, 0,2,3) and dirSign < 0 needs (0,2,1, 0,3,2).
            const flipDiag = ao00 + ao11 < ao10 + ao01;
            if (dirSign > 0) {
              if (flipDiag) {
                idxArr.push(
                  vertBase + 1,
                  vertBase + 2,
                  vertBase + 3,
                  vertBase + 1,
                  vertBase + 3,
                  vertBase + 0,
                );
              } else {
                idxArr.push(
                  vertBase + 0,
                  vertBase + 1,
                  vertBase + 2,
                  vertBase + 0,
                  vertBase + 2,
                  vertBase + 3,
                );
              }
            } else if (flipDiag) {
              idxArr.push(
                vertBase + 1,
                vertBase + 3,
                vertBase + 2,
                vertBase + 1,
                vertBase + 0,
                vertBase + 3,
              );
            } else {
              idxArr.push(
                vertBase + 0,
                vertBase + 2,
                vertBase + 1,
                vertBase + 0,
                vertBase + 3,
                vertBase + 2,
              );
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
    positions: new Float32Array(posArr),
    normals: new Float32Array(normArr),
    uvs: new Float32Array(uvArr),
    materialData: new Float32Array(matArr),
    indices: new Uint32Array(idxArr),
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
