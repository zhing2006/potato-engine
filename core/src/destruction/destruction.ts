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
  /**
   * How ragged the hole is: the radius swings by up to this share either way with a noise pattern fixed in the
   * world, in chunks about half a meter across over a finer grain (0, the default, is a clean sphere).
   */
  roughness?: number;
  /** Picks the raggedness pattern, so blasts at one spot need not break alike. */
  roughnessSeed?: number;
  /**
   * When true, carves voxels regardless of material `destructible` flag or `durability` threshold,
   * and does not treat non-destructible materials as permanent mid-air anchors during connectivity
   * checks (ground anchoring and any explicit `isAnchoredMaterial` predicate still apply).
   */
  ignoreDestructible?: boolean;
}

export interface CarveResult {
  carvedCount: number;
  /** Each material the carve removed at least one voxel of, once. */
  carvedMaterials: number[];
  boundsVoxel: [number, number, number, number, number, number] | null;
  removedSamples: MicroDebrisPiece[];
  detachedIslands: DetachedIslandVolume[];
  microDebris: MicroDebrisPiece[];
}

/**
 * Lump sizes in voxels of the two octaves that make a carve ragged, and the weight of the coarse one: broken
 * chunks a few voxels across with a little finer breakup, not single-voxel speckle along the edge.
 */
const ROUGH_COARSE_VOXELS = 5;
const ROUGH_FINE_VOXELS = 2.5;
const ROUGH_COARSE_WEIGHT = 0.8;
/** Stretches the summed noise, which bunches up around its middle, back out toward -1..1. */
const ROUGH_STRETCH = 3.2;

/** A value in 0..1 from an integer lattice point and a seed; integer arithmetic, so every client agrees. */
function latticeHash3(x: number, y: number, z: number, seed: number): number {
  let h =
    Math.imul(x, 0x8da6b343) ^
    Math.imul(y, 0xd8163841) ^
    Math.imul(z, 0xcb1ab31f) ^
    Math.imul(seed, 0x165667b1);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
}

function valueNoise3(x: number, y: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
  const plane = (zz: number) =>
    lerp(
      lerp(latticeHash3(ix, iy, zz, seed), latticeHash3(ix + 1, iy, zz, seed), ux),
      lerp(latticeHash3(ix, iy + 1, zz, seed), latticeHash3(ix + 1, iy + 1, zz, seed), ux),
      uy,
    );
  return lerp(plane(iz), plane(iz + 1), uz);
}

/** What a ragged carve multiplies its radius by toward a point, in voxels: 1 plus up to `roughness` either way. */
export function roughCarveRadiusFactor(
  x: number,
  y: number,
  z: number,
  roughness: number,
  seed: number,
): number {
  const n =
    valueNoise3(x / ROUGH_COARSE_VOXELS, y / ROUGH_COARSE_VOXELS, z / ROUGH_COARSE_VOXELS, seed) *
      ROUGH_COARSE_WEIGHT +
    valueNoise3(x / ROUGH_FINE_VOXELS, y / ROUGH_FINE_VOXELS, z / ROUGH_FINE_VOXELS, seed + 1) *
      (1 - ROUGH_COARSE_WEIGHT);
  return 1 + roughness * Math.max(-1, Math.min(1, (n - 0.5) * ROUGH_STRETCH));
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
  const ignoreDestructible = options.ignoreDestructible === true;

  const cx = centerMetersX * INV_VOXEL_SIZE;
  const cy = centerMetersY * INV_VOXEL_SIZE;
  const cz = centerMetersZ * INV_VOXEL_SIZE;
  const roughness = Math.max(0, Math.min(0.8, options.roughness ?? 0));
  const roughSeed = options.roughnessSeed ?? 0;
  const crustWidth = exposeCrust ? 1.15 : 0;
  const rVox = Math.max(0.6, radiusMeters * INV_VOXEL_SIZE);
  const outerVox = rVox * (1 + roughness) + crustWidth;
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
  const carvedMaterials: number[] = [];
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

        if (!ignoreDestructible) {
          const isDestructible =
            matId < lutLen ? destructibleLut[matId] !== 0 : registry.isDestructible(matId);
          if (!isDestructible) continue;
        }

        const dx = x + 0.5 - cx;
        const d2 = dx * dx + dyz2;
        if (d2 > outerVox2) continue;

        // The hole's radius here; a ragged one also narrows the reach of the damaged crust around it
        let r2 = rVox2;
        let invR2 = invRVox2;
        if (roughness > 0) {
          // The noise is read where the voxel's direction from the center meets the clean sphere, so the
          // radius depends on direction alone and the hole stays one piece, never a pocket off on its own
          const toSphere = rVox / Math.max(Math.sqrt(d2), 1e-6);
          const r =
            rVox *
            roughCarveRadiusFactor(
              cx + dx * toSphere,
              cy + dy * toSphere,
              cz + dz * toSphere,
              roughness,
              roughSeed,
            );
          const reach = r + crustWidth;
          if (d2 > reach * reach) continue;
          r2 = r * r;
          invR2 = 1 / r2;
        }

        const durability =
          matId < lutLen ? durabilityLut[matId] : (registry.get(matId)?.durability ?? 50);

        if (d2 <= r2) {
          const effectivePower = power * (1 - d2 * invR2 * 0.65);
          if (ignoreDestructible || effectivePower >= durability * 0.45) {
            volume.setVoxel(x, y, z, AIR_MATERIAL_ID);
            carvedCount++;
            if (!carvedMaterials.includes(matId)) carvedMaterials.push(matId);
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
      carvedMaterials,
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
    const isAnchoredMaterial = ignoreDestructible
      ? customAnchor
      : customAnchor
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
    carvedMaterials,
    boundsVoxel: [bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ],
    removedSamples,
    detachedIslands,
    microDebris,
  };
}
