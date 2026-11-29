import { AIR_MATERIAL_ID, INV_VOXEL_SIZE } from '../constants.ts';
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

  const x0 = Math.max(0, Math.floor(cx - outerVox));
  const y0 = Math.max(0, Math.floor(cy - outerVox));
  const z0 = Math.max(0, Math.floor(cz - outerVox));
  const x1 = Math.min(volume.sizeX - 1, Math.ceil(cx + outerVox));
  const y1 = Math.min(volume.sizeY - 1, Math.ceil(cy + outerVox));
  const z1 = Math.min(volume.sizeZ - 1, Math.ceil(cz + outerVox));

  let carvedCount = 0;
  let bMinX = Number.POSITIVE_INFINITY;
  let bMinY = Number.POSITIVE_INFINITY;
  let bMinZ = Number.POSITIVE_INFINITY;
  let bMaxX = Number.NEGATIVE_INFINITY;
  let bMaxY = Number.NEGATIVE_INFINITY;
  let bMaxZ = Number.NEGATIVE_INFINITY;

  const removedSamples: MicroDebrisPiece[] = [];
  let chipCandidates = 0;
  const crustCandidates: Array<[number, number, number, number]> = [];

  for (let z = z0; z <= z1; z++) {
    const dz = z + 0.5 - cz;
    for (let y = y0; y <= y1; y++) {
      const dy = y + 0.5 - cy;
      const dyz2 = dy * dy + dz * dz;
      for (let x = x0; x <= x1; x++) {
        const dx = x + 0.5 - cx;
        const dist = Math.sqrt(dx * dx + dyz2);
        if (dist > outerVox) continue;

        const matId = volume.getVoxel(x, y, z);
        if (matId === AIR_MATERIAL_ID) continue;

        const matDef = registry.get(matId);
        if (matDef?.destructible === false) continue;
        const durability = matDef?.durability ?? 50;

        if (dist <= rVox) {
          const normDist = dist / rVox;
          const effectivePower = power * (1 - normDist * normDist * 0.65);
          if (effectivePower >= durability * 0.45) {
            volume.setVoxel(x, y, z, AIR_MATERIAL_ID);
            carvedCount++;
            if (x < bMinX) bMinX = x;
            if (y < bMinY) bMinY = y;
            if (z < bMinZ) bMinZ = z;
            if (x > bMaxX) bMaxX = x;
            if (y > bMaxY) bMaxY = y;
            if (z > bMaxZ) bMaxZ = z;

            // Every third carved voxel (coordinate hash) is a chip candidate. Reservoir sampling keeps each
            // candidate equally likely once the cap is reached, so the chips cover the whole crater instead of
            // the side the scan visits first (which would bias the spray toward -z).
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

        if (exposeCrust && matDef?.damagedMaterialId !== undefined) {
          crustCandidates.push([x, y, z, matDef.damagedMaterialId]);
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

  // Only convert crust voxels that now actually border newly exposed air!
  for (const [x, y, z, damagedMatId] of crustCandidates) {
    if (volume.getVoxel(x, y, z) === AIR_MATERIAL_ID) continue;
    const touchesAir =
      volume.getVoxel(x + 1, y, z) === AIR_MATERIAL_ID ||
      volume.getVoxel(x - 1, y, z) === AIR_MATERIAL_ID ||
      volume.getVoxel(x, y + 1, z) === AIR_MATERIAL_ID ||
      volume.getVoxel(x, y - 1, z) === AIR_MATERIAL_ID ||
      volume.getVoxel(x, y, z + 1) === AIR_MATERIAL_ID ||
      volume.getVoxel(x, y, z - 1) === AIR_MATERIAL_ID;
    if (touchesAir) {
      volume.setVoxel(x, y, z, damagedMatId);
    }
  }

  let detachedIslands: DetachedIslandVolume[] = [];
  let microDebris: MicroDebrisPiece[] = [];

  if (checkConn) {
    const customAnchor = options.isAnchoredMaterial;
    const isAnchoredMaterial = customAnchor
      ? (matId: number) => !registry.isDestructible(matId) || customAnchor(matId)
      : (matId: number) => !registry.isDestructible(matId);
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
