import {
  AIR_MATERIAL_ID,
  BRICK_SIZE,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import type { MaterialRegistry } from '../materials/material-registry.ts';
import type { VoxelVolume } from './voxel-volume.ts';

export interface BrickCuboid {
  /** Center in local brick meters [0..0.8]. */
  centerX: number;
  centerY: number;
  centerZ: number;
  /** Half-extents in meters. */
  halfX: number;
  halfY: number;
  halfZ: number;
}

export interface MergedCuboid extends BrickCuboid {
  /** Mass in kg computed from constituent voxel materials (1 voxel = 0.001 m^3). */
  massKg: number;
}

const VOXEL_VOLUME_M3 = VOXEL_SIZE_METERS * VOXEL_SIZE_METERS * VOXEL_SIZE_METERS; // 0.001 m^3
const DEFAULT_VOXEL_MASS_KG = 1800 * VOXEL_VOLUME_M3;

// Reusable 512-byte scratch grid for synchronous non-mutating brick occupancy merges
const brickMergeScratch = new Uint8Array(BRICK_VOXEL_COUNT);

// Cell grid of `mergeSolidCuboids`, reused between calls. Merging consumes every cell it reads, so the grid is
// all zero again whenever a call returns and never needs clearing.
let cellMassScratch = new Float32Array(0);

function buildVoxelMassLut(registry: MaterialRegistry): Float32Array {
  const lut = new Float32Array(Math.max(16, registry.getMaxId() + 1));
  lut.fill(DEFAULT_VOXEL_MASS_KG);
  lut[AIR_MATERIAL_ID] = 0;
  for (const mat of registry.getAll()) {
    if (mat.id !== AIR_MATERIAL_ID) {
      lut[mat.id] = mat.density * VOXEL_VOLUME_M3;
    }
  }
  return lut;
}

/**
 * 3D Greedy Occupancy Merger for a single 8x8x8 static brick (`localIdx = x | (y << 3) | (z << 6)`).
 * Produces non-overlapping exact 0.1m cuboids covering every non-zero cell without mutating the input array.
 */
export function mergeBrickOccupancyCuboids(occupancy512: Uint8Array): BrickCuboid[] {
  const grid = brickMergeScratch;
  let hasAny = false;
  for (let i = 0; i < BRICK_VOXEL_COUNT; i++) {
    const v = occupancy512[i] !== 0 ? 1 : 0;
    grid[i] = v;
    if (v !== 0) hasAny = true;
  }
  if (!hasAny) return [];

  const cuboids: BrickCuboid[] = [];
  for (let z = 0; z < BRICK_SIZE; z++) {
    const zOff = z << 6;
    for (let y = 0; y < BRICK_SIZE; y++) {
      const yzOff = zOff | (y << 3);
      for (let x = 0; x < BRICK_SIZE; ) {
        if (grid[yzOff | x] === 0) {
          x++;
          continue;
        }

        let wx = 1;
        while (x + wx < BRICK_SIZE && grid[yzOff | (x + wx)] !== 0) {
          wx++;
        }

        let wy = 1;
        expandY: while (y + wy < BRICK_SIZE) {
          const rowOff = zOff | ((y + wy) << 3);
          for (let ix = 0; ix < wx; ix++) {
            if (grid[rowOff | (x + ix)] === 0) break expandY;
          }
          wy++;
        }

        let wz = 1;
        expandZ: while (z + wz < BRICK_SIZE) {
          const sliceOff = (z + wz) << 6;
          for (let iy = 0; iy < wy; iy++) {
            const rowOff = sliceOff | ((y + iy) << 3);
            for (let ix = 0; ix < wx; ix++) {
              if (grid[rowOff | (x + ix)] === 0) break expandZ;
            }
          }
          wz++;
        }

        for (let iz = 0; iz < wz; iz++) {
          const sliceOff = (z + iz) << 6;
          for (let iy = 0; iy < wy; iy++) {
            const rowOff = sliceOff | ((y + iy) << 3);
            for (let ix = 0; ix < wx; ix++) {
              grid[rowOff | (x + ix)] = 0;
            }
          }
        }

        const halfX = wx * VOXEL_SIZE_METERS * 0.5;
        const halfY = wy * VOXEL_SIZE_METERS * 0.5;
        const halfZ = wz * VOXEL_SIZE_METERS * 0.5;

        cuboids.push({
          centerX: x * VOXEL_SIZE_METERS + halfX,
          centerY: y * VOXEL_SIZE_METERS + halfY,
          centerZ: z * VOXEL_SIZE_METERS + halfZ,
          halfX,
          halfY,
          halfZ,
        });

        x += wx;
      }
    }
  }

  return cuboids;
}

/**
 * 3D Greedy Solid Cuboid Merger: decomposes all occupied voxels in a VoxelVolume
 * into a small set of non-overlapping solid cuboids for fast Rapier3D Compound Colliders.
 */
export function mergeSolidCuboids(
  volume: VoxelVolume,
  registry: MaterialRegistry,
  stride = 1,
): MergedCuboid[] {
  const step = Math.max(1, stride | 0);
  const nx = Math.ceil(volume.sizeX / step);
  const ny = Math.ceil(volume.sizeY / step);
  const nz = Math.ceil(volume.sizeZ / step);
  const nxy = nx * ny;

  const massLut = buildVoxelMassLut(registry);
  const lutLen = massLut.length;

  // Store mass (kg) per cell; 0 means empty or already consumed
  if (cellMassScratch.length < nxy * nz) cellMassScratch = new Float32Array(nxy * nz);
  const cellMass = cellMassScratch;
  let hasAny = false;
  let minCX = nx;
  let minCY = ny;
  let minCZ = nz;
  let maxCX = -1;
  let maxCY = -1;
  let maxCZ = -1;

  if (step === 1) {
    const indirection = volume.indirection;
    const pool16 = volume.brickPool16;
    const bricksX = volume.bricksX;
    const bricksY = volume.bricksY;
    const bricksZ = volume.bricksZ;

    for (let bz = 0; bz < bricksZ; bz++) {
      const vzBase = bz * BRICK_SIZE;
      for (let by = 0; by < bricksY; by++) {
        const vyBase = by * BRICK_SIZE;
        const bRowBase = bricksX * (by + bricksY * bz);
        for (let bx = 0; bx < bricksX; bx++) {
          const entry = indirection[bx + bRowBase];
          if (entry === CELL_EMPTY) continue;

          const vxBase = bx * BRICK_SIZE;
          const kind = entry >>> 30;
          if (kind === CELL_SOLID) {
            const matId = entry & 0x3fffffff;
            const matMass = matId < lutLen ? massLut[matId] : DEFAULT_VOXEL_MASS_KG;
            if (matMass <= 0) continue;
            hasAny = true;
            if (vxBase < minCX) minCX = vxBase;
            if (vyBase < minCY) minCY = vyBase;
            if (vzBase < minCZ) minCZ = vzBase;
            if (vxBase + 7 > maxCX) maxCX = vxBase + 7;
            if (vyBase + 7 > maxCY) maxCY = vyBase + 7;
            if (vzBase + 7 > maxCZ) maxCZ = vzBase + 7;

            for (let lz = 0; lz < BRICK_SIZE; lz++) {
              const zOff = (vzBase + lz) * nxy;
              for (let ly = 0; ly < BRICK_SIZE; ly++) {
                const rowOff = zOff + (vyBase + ly) * nx + vxBase;
                for (let lx = 0; lx < BRICK_SIZE; lx++) {
                  cellMass[rowOff + lx] = matMass;
                }
              }
            }
          } else {
            const slotBase = (entry & 0x3fffffff) * BRICK_VOXEL_COUNT;
            for (let lz = 0; lz < BRICK_SIZE; lz++) {
              const vz = vzBase + lz;
              const zOff = vz * nxy;
              const lzShift = lz << 6;
              for (let ly = 0; ly < BRICK_SIZE; ly++) {
                const vy = vyBase + ly;
                const rowOff = zOff + vy * nx + vxBase;
                const lyzShift = lzShift | (ly << 3);
                for (let lx = 0; lx < BRICK_SIZE; lx++) {
                  const matId = pool16[slotBase + (lyzShift | lx)];
                  if (matId === AIR_MATERIAL_ID) continue;
                  const matMass = matId < lutLen ? massLut[matId] : DEFAULT_VOXEL_MASS_KG;
                  cellMass[rowOff + lx] = matMass;
                  hasAny = true;
                  const vx = vxBase + lx;
                  if (vx < minCX) minCX = vx;
                  if (vy < minCY) minCY = vy;
                  if (vz < minCZ) minCZ = vz;
                  if (vx > maxCX) maxCX = vx;
                  if (vy > maxCY) maxCY = vy;
                  if (vz > maxCZ) maxCZ = vz;
                }
              }
            }
          }
        }
      }
    }
  } else {
    const cursor = volume.createReadCursor();
    for (let cz = 0; cz < nz; cz++) {
      for (let cy = 0; cy < ny; cy++) {
        for (let cx = 0; cx < nx; cx++) {
          let mass = 0;
          for (let dz = 0; dz < step; dz++) {
            const vz = cz * step + dz;
            if (vz >= volume.sizeZ) break;
            for (let dy = 0; dy < step; dy++) {
              const vy = cy * step + dy;
              if (vy >= volume.sizeY) break;
              for (let dx = 0; dx < step; dx++) {
                const vx = cx * step + dx;
                if (vx >= volume.sizeX) break;
                const matId = cursor.get(vx, vy, vz);
                if (matId !== AIR_MATERIAL_ID) {
                  mass += matId < lutLen ? massLut[matId] : DEFAULT_VOXEL_MASS_KG;
                }
              }
            }
          }
          if (mass > 0) {
            cellMass[cx + nx * (cy + ny * cz)] = mass;
            hasAny = true;
            if (cx < minCX) minCX = cx;
            if (cy < minCY) minCY = cy;
            if (cz < minCZ) minCZ = cz;
            if (cx > maxCX) maxCX = cx;
            if (cy > maxCY) maxCY = cy;
            if (cz > maxCZ) maxCZ = cz;
          }
        }
      }
    }
  }

  if (!hasAny) return [];

  const cuboids: MergedCuboid[] = [];
  const cellMeters = step * VOXEL_SIZE_METERS;
  const endX = maxCX + 1;
  const endY = maxCY + 1;
  const endZ = maxCZ + 1;

  for (let z = minCZ; z < endZ; z++) {
    const zOff = z * nxy;
    for (let y = minCY; y < endY; y++) {
      const yzOff = zOff + y * nx;
      for (let x = minCX; x < endX; ) {
        if (cellMass[yzOff + x] <= 0) {
          x++;
          continue;
        }

        let wx = 1;
        while (x + wx < endX && cellMass[yzOff + x + wx] > 0) {
          wx++;
        }

        let wy = 1;
        expandY: while (y + wy < endY) {
          const rowOff = zOff + (y + wy) * nx + x;
          for (let ix = 0; ix < wx; ix++) {
            if (cellMass[rowOff + ix] <= 0) break expandY;
          }
          wy++;
        }

        let wz = 1;
        expandZ: while (z + wz < endZ) {
          const sliceOff = (z + wz) * nxy;
          for (let iy = 0; iy < wy; iy++) {
            const rowOff = sliceOff + (y + iy) * nx + x;
            for (let ix = 0; ix < wx; ix++) {
              if (cellMass[rowOff + ix] <= 0) break expandZ;
            }
          }
          wz++;
        }

        let totalMass = 0;
        for (let iz = 0; iz < wz; iz++) {
          const sliceOff = (z + iz) * nxy;
          for (let iy = 0; iy < wy; iy++) {
            const rowOff = sliceOff + (y + iy) * nx + x;
            for (let ix = 0; ix < wx; ix++) {
              totalMass += cellMass[rowOff + ix];
              cellMass[rowOff + ix] = 0;
            }
          }
        }

        const halfX = wx * cellMeters * 0.5;
        const halfY = wy * cellMeters * 0.5;
        const halfZ = wz * cellMeters * 0.5;

        cuboids.push({
          centerX: x * cellMeters + halfX,
          centerY: y * cellMeters + halfY,
          centerZ: z * cellMeters + halfZ,
          halfX,
          halfY,
          halfZ,
          massKg: totalMass,
        });

        x += wx;
      }
    }
  }

  return cuboids;
}
