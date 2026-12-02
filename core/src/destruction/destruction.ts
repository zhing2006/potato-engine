import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  INV_VOXEL_SIZE,
} from '../constants.ts';
import type { MaterialRegistry } from '../materials/material-registry.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import {
  type ConnectivitySplitOptions,
  type DetachedIslandVolume,
  extractDisconnectedIslands,
  type MicroDebrisPiece,
} from './connectivity.ts';

export interface CarveSphereOptions extends ConnectivitySplitOptions {
  /** Impact power at sphere center (compared against material durability with quadratic falloff). */
  power?: number;
  /** Whether surviving 1-voxel crust around the hole converts to `damagedMaterialId`. */
  exposeDamagedCrust?: boolean;
  /** Whether to run 3D connectivity Flood-Fill to detach floating islands. */
  checkConnectivity?: boolean;
}

export interface CarveResult {
  carvedCount: number;
  boundsVoxel: [number, number, number, number, number, number] | null;
  removedSamples: MicroDebrisPiece[];
  detachedIslands: DetachedIslandVolume[];
  microDebris: MicroDebrisPiece[];
}

/** Maximum number of carved voxels returned as ejected rubble chips per carve. */
const MAX_REMOVED_SAMPLES = 64;

// Module-level reusable typed scratch arrays for crust candidates (synchronous, non-reentrant)
let crustCap = 1024;
let crustXs = new Int32Array(crustCap);
let crustYs = new Int32Array(crustCap);
let crustZs = new Int32Array(crustCap);
let crustMats = new Uint16Array(crustCap);

function growCrustScratch(): void {
  crustCap *= 2;
  const growI32 = (old: Int32Array) => {
    const next = new Int32Array(crustCap);
    next.set(old);
    return next;
  };
  crustXs = growI32(crustXs);
  crustYs = growI32(crustYs);
  crustZs = growI32(crustZs);
  const nextMats = new Uint16Array(crustCap);
  nextMats.set(crustMats);
  crustMats = nextMats;
}

/** Deterministic uniform index in [0, candidateCount) for reservoir sampling, keyed by voxel coordinates. */
function reservoirSlot(x: number, y: number, z: number, candidateCount: number): number {
  let h = Math.imul(x, 0x9e3779b1) ^ Math.imul(y, 0x85ebca6b) ^ Math.imul(z, 0xc2b2ae35);
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b);
  h ^= h >>> 16;
  return (h >>> 0) % candidateCount;
}

/**
 * Carves a spherical destruction crater in a VoxelVolume (in volume-local meters),
 * exposes damaged inner-core crust on fracture edges, and extracts disconnected islands.
 */
export function carveDestructionSphere(
  volume: VoxelVolume,
  registry: MaterialRegistry,
  centerMetersX: number,
  centerMetersY: number,
  centerMetersZ: number,
  radiusMeters: number,
  options: CarveSphereOptions = {},
): CarveResult {
  return volume.batchEdit(() =>
    carveSphereUnbatched(
      volume,
      registry,
      centerMetersX,
      centerMetersY,
      centerMetersZ,
      radiusMeters,
      options,
    ),
  );
}

function carveSphereUnbatched(
  volume: VoxelVolume,
  registry: MaterialRegistry,
  centerMetersX: number,
  centerMetersY: number,
  centerMetersZ: number,
  radiusMeters: number,
  options: CarveSphereOptions,
): CarveResult {
  const power = options.power ?? 150;
  const exposeCrust = options.exposeDamagedCrust ?? true;
  const checkConn = options.checkConnectivity ?? true;

  const cx = centerMetersX * INV_VOXEL_SIZE;
  const cy = centerMetersY * INV_VOXEL_SIZE;
  const cz = centerMetersZ * INV_VOXEL_SIZE;
  const rVox = Math.max(0.6, radiusMeters * INV_VOXEL_SIZE);
  const outerVox = exposeCrust ? rVox + 1.15 : rVox;
  const rVox2 = rVox * rVox;
  const invRVox2 = 1 / rVox2;
  const outerVox2 = outerVox * outerVox;

  const x0 = Math.max(0, Math.floor(cx - outerVox));
  const y0 = Math.max(0, Math.floor(cy - outerVox));
  const z0 = Math.max(0, Math.floor(cz - outerVox));
  const x1 = Math.min(volume.sizeX - 1, Math.ceil(cx + outerVox));
  const y1 = Math.min(volume.sizeY - 1, Math.ceil(cy + outerVox));
  const z1 = Math.min(volume.sizeZ - 1, Math.ceil(cz + outerVox));

  const tables = registry.getCpuTables();
  const destructibleLut = tables.destructible;
  const durabilityLut = tables.durability;
  const damagedLut = tables.damagedMaterialId;
  const lutLen = destructibleLut.length;

  const indirection = volume.indirection;
  const bricksX = volume.bricksX;
  const bricksY = volume.bricksY;

  let carvedCount = 0;
  let bMinX = Number.POSITIVE_INFINITY;
  let bMinY = Number.POSITIVE_INFINITY;
  let bMinZ = Number.POSITIVE_INFINITY;
  let bMaxX = Number.NEGATIVE_INFINITY;
  let bMaxY = Number.NEGATIVE_INFINITY;
  let bMaxZ = Number.NEGATIVE_INFINITY;

  const removedSamples: MicroDebrisPiece[] = [];
  let chipCandidates = 0;
  let crustLen = 0;

  for (let z = z0; z <= z1; z++) {
    const dz = z + 0.5 - cz;
    const dz2 = dz * dz;
    if (dz2 > outerVox2) continue;
    const bz = z >>> BRICK_SHIFT;
    const lzShift = (z & BRICK_MASK) << 6;

    for (let y = y0; y <= y1; y++) {
      const dy = y + 0.5 - cy;
      const dyz2 = dy * dy + dz2;
      if (dyz2 > outerVox2) continue;

      const by = y >>> BRICK_SHIFT;
      const bRowBase = bricksX * (by + bricksY * bz);
      const lyzShift = lzShift | ((y & BRICK_MASK) << 3);

      // Clip X range tightly to the chord of `outerVox2 - dyz2`
      const halfSpanX = Math.sqrt(outerVox2 - dyz2);
      const rx0 = Math.max(x0, Math.ceil(cx - halfSpanX - 0.5));
      const rx1 = Math.min(x1, Math.floor(cx + halfSpanX - 0.5));

      for (let x = rx0; x <= rx1; x++) {
        const bx = x >>> BRICK_SHIFT;
        const entry = indirection[bRowBase + bx];
        if (entry === CELL_EMPTY) {
          x = (bx << BRICK_SHIFT) + BRICK_MASK;
          continue;
        }

        const kind = entry >>> 30;
        const matId =
          kind === CELL_SOLID
            ? entry & 0x3fffffff
            : volume.brickPool16[
                (entry & 0x3fffffff) * BRICK_VOXEL_COUNT + (lyzShift | (x & BRICK_MASK))
              ];
        if (matId === AIR_MATERIAL_ID) continue;

        const isDestructible =
          matId < lutLen ? destructibleLut[matId] !== 0 : registry.isDestructible(matId);
        if (!isDestructible) continue;

        const dx = x + 0.5 - cx;
        const d2 = dx * dx + dyz2;
        if (d2 > outerVox2) continue;

        const durability =
          matId < lutLen ? durabilityLut[matId] : (registry.get(matId)?.durability ?? 50);

        if (d2 <= rVox2) {
          const effectivePower = power * (1 - d2 * invRVox2 * 0.65);
          if (effectivePower >= durability * 0.45) {
            volume.setVoxel(x, y, z, AIR_MATERIAL_ID);
            carvedCount++;
            if (x < bMinX) bMinX = x;
            if (y < bMinY) bMinY = y;
            if (z < bMinZ) bMinZ = z;
            if (x > bMaxX) bMaxX = x;
            if (y > bMaxY) bMaxY = y;
            if (z > bMaxZ) bMaxZ = z;

            if (((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) % 3 === 0) {
              chipCandidates++;
              const slot =
                removedSamples.length < MAX_REMOVED_SAMPLES
                  ? removedSamples.length
                  : reservoirSlot(x, y, z, chipCandidates);
              if (slot < MAX_REMOVED_SAMPLES) {
                removedSamples[slot] = { voxelX: x, voxelY: y, voxelZ: z, materialId: matId };
              }
            }
            continue;
          }
        }

        if (exposeCrust) {
          const damagedMatId =
            matId < lutLen ? damagedLut[matId] : (registry.get(matId)?.damagedMaterialId ?? -1);
          if (damagedMatId >= 0) {
            if (crustLen === crustCap) growCrustScratch();
            crustXs[crustLen] = x;
            crustYs[crustLen] = y;
            crustZs[crustLen] = z;
            crustMats[crustLen] = damagedMatId;
            crustLen++;
          }
        }
      }
    }
  }

  if (carvedCount === 0) {
    return {
      carvedCount: 0,
      boundsVoxel: null,
      removedSamples: [],
      detachedIslands: [],
      microDebris: [],
    };
  }

  // Convert surviving crust voxels that now border newly exposed air (re-read live pool16 on each test
  // because `setVoxel` may split a neighbor's CELL_SOLID brick or grow `brickPool16` during this loop)
  if (crustLen > 0) {
    const sx = volume.sizeX;
    const sy = volume.sizeY;
    const sz = volume.sizeZ;
    const isAir = (nx: number, ny: number, nz: number): boolean => {
      if (nx < 0 || ny < 0 || nz < 0 || nx >= sx || ny >= sy || nz >= sz) return true;
      const entry =
        indirection[
          (nx >>> BRICK_SHIFT) + bricksX * ((ny >>> BRICK_SHIFT) + bricksY * (nz >>> BRICK_SHIFT))
        ];
      if (entry === CELL_EMPTY) return true;
      if (entry >>> 30 === CELL_SOLID) return (entry & 0x3fffffff) === AIR_MATERIAL_ID;
      const localIdx = (nx & BRICK_MASK) | ((ny & BRICK_MASK) << 3) | ((nz & BRICK_MASK) << 6);
      return (
        volume.brickPool16[(entry & 0x3fffffff) * BRICK_VOXEL_COUNT + localIdx] === AIR_MATERIAL_ID
      );
    };

    for (let i = 0; i < crustLen; i++) {
      const x = crustXs[i];
      const y = crustYs[i];
      const z = crustZs[i];
      if (
        isAir(x + 1, y, z) ||
        isAir(x - 1, y, z) ||
        isAir(x, y + 1, z) ||
        isAir(x, y - 1, z) ||
        isAir(x, y, z + 1) ||
        isAir(x, y, z - 1)
      ) {
        volume.setVoxel(x, y, z, crustMats[i]);
      }
    }
  }

  let detachedIslands: DetachedIslandVolume[] = [];
  let microDebris: MicroDebrisPiece[] = [];

  if (checkConn) {
    const customAnchor = options.isAnchoredMaterial;
    const isAnchoredMaterial = customAnchor
      ? (matId: number) =>
          !(matId < lutLen ? destructibleLut[matId] !== 0 : registry.isDestructible(matId)) ||
          customAnchor(matId)
      : (matId: number) =>
          !(matId < lutLen ? destructibleLut[matId] !== 0 : registry.isDestructible(matId));
    const split = extractDisconnectedIslands(volume, bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ, {
      ...options,
      isAnchoredMaterial,
    });
    detachedIslands = split.islands;
    microDebris = split.microDebris;
  }

  return {
    carvedCount,
    boundsVoxel: [bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ],
    removedSamples,
    detachedIslands,
    microDebris,
  };
}
