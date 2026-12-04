import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_SIZE,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  INV_VOXEL_SIZE,
  MACRO_VOXEL_SIZE,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import {
  MATERIAL_TRANSMISSION_LUT_STRIDE,
  type MaterialRegistry,
} from '../materials/material-registry.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';

export interface VoxelRaycastHit {
  hit: true;
  voxelX: number;
  voxelY: number;
  voxelZ: number;
  materialId: number;
  normalX: number;
  normalY: number;
  normalZ: number;
  distanceMeters: number;
  hitPointMeters: [number, number, number];
}

export interface PenetrationSegment {
  /** Entity ID of the hit volume (`0` for static world, `> 0` for a dynamic rigid body). */
  entityId?: number;
  entryVoxel: [number, number, number];
  entryNormal: [number, number, number];
  materialId: number;
  entryDistanceMeters: number;
  thicknessMeters: number;
  entryPointMeters: [number, number, number];
  exitPointMeters: [number, number, number];
  entryEnergyRatio: number;
  exitEnergyRatio: number;
}

export interface PenetrationRaycastResult {
  initialEnergy: number;
  remainingEnergy: number;
  stopped: boolean;
  stopPointMeters: [number, number, number];
  segments: PenetrationSegment[];
}

/**
 * Turns `raycastVolume` into a light ray: see-through voxels are passed through instead of hit, and what they
 * absorb along the way is summed.
 */
export interface LightTransmissionTrace {
  /** `MaterialRegistry.getTransmissionLut()` of the registry the volume's material ids belong to. */
  lut: Float32Array;
  /** Optical depth per colour channel, added to as the ray crosses see-through voxels; transmittance is `exp(-opticalDepth)`. */
  opticalDepth: [number, number, number];
}

const TIE_EPS = 1e-7;
/** How far (in voxels) behind a bounding face an origin may sit and still count as starting on that face. */
const SURFACE_START_EPS = 1e-7;

function fallbackAxisFromDir(dx: number, dy: number, dz: number): number {
  const ax = Math.abs(dx);
  const ay = Math.abs(dy);
  const az = Math.abs(dz);
  if (ax >= ay && ax >= az) return 0;
  if (ay >= az) return 1;
  return 2;
}

let slabTMin = 0;
let slabTMax = 0;
let slabEntryAxis = -1;

function computeTMax(pos: number, v: number, step: number, d: number): number {
  if (step > 0) return (v + 1 - pos) / d;
  if (step < 0) return (v - pos) / d;
  return Number.POSITIVE_INFINITY;
}

function intersectRayBox(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): boolean {
  let tMin = 0;
  let tMax = Number.POSITIVE_INFINITY;
  let entryAxis = -1;

  if (Math.abs(dx) < 1e-12) {
    if (ox < 0 || ox > maxX) return false;
  } else {
    const invD = 1 / dx;
    let t1 = -ox * invD;
    let t2 = (maxX - ox) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) {
      tMin = t1;
      entryAxis = 0;
    } else if (entryAxis === -1 && t1 > -SURFACE_START_EPS && t2 > 0) {
      entryAxis = 0;
    }
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  if (Math.abs(dy) < 1e-12) {
    if (oy < 0 || oy > maxY) return false;
  } else {
    const invD = 1 / dy;
    let t1 = -oy * invD;
    let t2 = (maxY - oy) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) {
      tMin = t1;
      entryAxis = 1;
    } else if (entryAxis === -1 && t1 > -SURFACE_START_EPS && t2 > 0) {
      entryAxis = 1;
    }
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  if (Math.abs(dz) < 1e-12) {
    if (oz < 0 || oz > maxZ) return false;
  } else {
    const invD = 1 / dz;
    let t1 = -oz * invD;
    let t2 = (maxZ - oz) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) {
      tMin = t1;
      entryAxis = 2;
    } else if (entryAxis === -1 && t1 > -SURFACE_START_EPS && t2 > 0) {
      entryAxis = 2;
    }
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  slabTMin = tMin;
  slabTMax = tMax;
  slabEntryAxis = entryAxis;
  return true;
}

/**
 * Hierarchical 3D Amanatides & Woo DDA raycaster against VoxelVolume.
 * Skips empty 32^3 macro cells and empty 8^3 bricks in single jumps.
 *
 * With `light` given the ray behaves as light does: it only stops at opaque voxels, and the chord it travels
 * through each see-through voxel adds that material's absorption to `light.opticalDepth`.
 */
export function raycastVolume(
  volume: VoxelVolume,
  originMetersX: number,
  originMetersY: number,
  originMetersZ: number,
  dirX: number,
  dirY: number,
  dirZ: number,
  maxDistanceMeters = 512,
  light?: LightTransmissionTrace,
): VoxelRaycastHit | null {
  const len = Math.hypot(dirX, dirY, dirZ);
  if (len < 1e-9 || maxDistanceMeters <= 0) return null;

  const dx = dirX / len;
  const dy = dirY / len;
  const dz = dirZ / len;

  const sizeX = volume.sizeX;
  const sizeY = volume.sizeY;
  const sizeZ = volume.sizeZ;

  // Convert to voxel-space units (1 unit = 1 voxel = 0.1m)
  const ox = originMetersX * INV_VOXEL_SIZE;
  const oy = originMetersY * INV_VOXEL_SIZE;
  const oz = originMetersZ * INV_VOXEL_SIZE;
  const maxVoxDist = maxDistanceMeters * INV_VOXEL_SIZE;

  if (!intersectRayBox(ox, oy, oz, dx, dy, dz, sizeX, sizeY, sizeZ)) return null;

  const tEntry = slabTMin;
  const tExit = slabTMax;
  const entryAxis = slabEntryAxis;
  if (tEntry > maxVoxDist) return null;

  const tLimit = Math.min(tExit, maxVoxDist);
  let t = tEntry > 0 ? tEntry + 1e-5 : 0;

  let vx = Math.min(sizeX - 1, Math.max(0, Math.floor(ox + dx * t)));
  let vy = Math.min(sizeY - 1, Math.max(0, Math.floor(oy + dy * t)));
  let vz = Math.min(sizeZ - 1, Math.max(0, Math.floor(oz + dz * t)));

  const stepX = dx > 0 ? 1 : dx < 0 ? -1 : 0;
  const stepY = dy > 0 ? 1 : dy < 0 ? -1 : 0;
  const stepZ = dz > 0 ? 1 : dz < 0 ? -1 : 0;

  const tDeltaX = stepX !== 0 ? Math.abs(1 / dx) : Number.POSITIVE_INFINITY;
  const tDeltaY = stepY !== 0 ? Math.abs(1 / dy) : Number.POSITIVE_INFINITY;
  const tDeltaZ = stepZ !== 0 ? Math.abs(1 / dz) : Number.POSITIVE_INFINITY;

  let tMaxX = computeTMax(ox, vx, stepX, dx);
  let tMaxY = computeTMax(oy, vy, stepY, dy);
  let tMaxZ = computeTMax(oz, vz, stepZ, dz);

  // Use the exact slab axis that determined tEntry (guaranteed to have non-zero direction component!)
  let lastAxis = entryAxis >= 0 ? entryAxis : fallbackAxisFromDir(dx, dy, dz);

  const bricksX = volume.bricksX;
  const bricksY = volume.bricksY;
  const macrosX = volume.macrosX;
  const macrosY = volume.macrosY;
  const macroMask = volume.macroMask;
  const indirection = volume.indirection;
  const pool16 = volume.brickPool16;

  const maxIter = sizeX + sizeY + sizeZ + 16;
  for (let iter = 0; iter < maxIter; iter++) {
    if (t > tLimit) break;
    if (vx < 0 || vy < 0 || vz < 0 || vx >= sizeX || vy >= sizeY || vz >= sizeZ) {
      break;
    }

    const bx = vx >>> BRICK_SHIFT;
    const by = vy >>> BRICK_SHIFT;
    const bz = vz >>> BRICK_SHIFT;
    const mx = bx >>> 2;
    const my = by >>> 2;
    const mz = bz >>> 2;

    // Hierarchical skip 1: jump across entire 32^3 empty macro cell
    const mBase = (mx + macrosX * (my + macrosY * mz)) << 1;
    if ((macroMask[mBase] | macroMask[mBase + 1]) === 0) {
      const cellMinX = mx * MACRO_VOXEL_SIZE;
      const cellMinY = my * MACRO_VOXEL_SIZE;
      const cellMinZ = mz * MACRO_VOXEL_SIZE;
      const exitX =
        stepX > 0
          ? (cellMinX + MACRO_VOXEL_SIZE - ox) / dx
          : stepX < 0
            ? (cellMinX - ox) / dx
            : Number.POSITIVE_INFINITY;
      const exitY =
        stepY > 0
          ? (cellMinY + MACRO_VOXEL_SIZE - oy) / dy
          : stepY < 0
            ? (cellMinY - oy) / dy
            : Number.POSITIVE_INFINITY;
      const exitZ =
        stepZ > 0
          ? (cellMinZ + MACRO_VOXEL_SIZE - oz) / dz
          : stepZ < 0
            ? (cellMinZ - oz) / dz
            : Number.POSITIVE_INFINITY;

      const minExit = Math.min(exitX, exitY, exitZ);
      t = minExit;
      const crossX = exitX <= minExit + TIE_EPS;
      const crossY = exitY <= minExit + TIE_EPS;
      const crossZ = exitZ <= minExit + TIE_EPS;
      lastAxis = crossX ? 0 : crossY ? 1 : 2;
      vx = crossX
        ? stepX > 0
          ? cellMinX + MACRO_VOXEL_SIZE
          : cellMinX - 1
        : Math.floor(ox + dx * (t + 1e-5));
      vy = crossY
        ? stepY > 0
          ? cellMinY + MACRO_VOXEL_SIZE
          : cellMinY - 1
        : Math.floor(oy + dy * (t + 1e-5));
      vz = crossZ
        ? stepZ > 0
          ? cellMinZ + MACRO_VOXEL_SIZE
          : cellMinZ - 1
        : Math.floor(oz + dz * (t + 1e-5));
      tMaxX = computeTMax(ox, vx, stepX, dx);
      tMaxY = computeTMax(oy, vy, stepY, dy);
      tMaxZ = computeTMax(oz, vz, stepZ, dz);
      continue;
    }

    // Hierarchical skip 2: jump across entire 8^3 empty brick
    const entry = indirection[bx + bricksX * (by + bricksY * bz)];
    if (entry === CELL_EMPTY) {
      const bMinX = bx * BRICK_SIZE;
      const bMinY = by * BRICK_SIZE;
      const bMinZ = bz * BRICK_SIZE;
      const exitX =
        stepX > 0
          ? (bMinX + BRICK_SIZE - ox) / dx
          : stepX < 0
            ? (bMinX - ox) / dx
            : Number.POSITIVE_INFINITY;
      const exitY =
        stepY > 0
          ? (bMinY + BRICK_SIZE - oy) / dy
          : stepY < 0
            ? (bMinY - oy) / dy
            : Number.POSITIVE_INFINITY;
      const exitZ =
        stepZ > 0
          ? (bMinZ + BRICK_SIZE - oz) / dz
          : stepZ < 0
            ? (bMinZ - oz) / dz
            : Number.POSITIVE_INFINITY;

      const minExit = Math.min(exitX, exitY, exitZ);
      t = minExit;
      const crossX = exitX <= minExit + TIE_EPS;
      const crossY = exitY <= minExit + TIE_EPS;
      const crossZ = exitZ <= minExit + TIE_EPS;
      lastAxis = crossX ? 0 : crossY ? 1 : 2;
      vx = crossX ? (stepX > 0 ? bMinX + BRICK_SIZE : bMinX - 1) : Math.floor(ox + dx * (t + 1e-5));
      vy = crossY ? (stepY > 0 ? bMinY + BRICK_SIZE : bMinY - 1) : Math.floor(oy + dy * (t + 1e-5));
      vz = crossZ ? (stepZ > 0 ? bMinZ + BRICK_SIZE : bMinZ - 1) : Math.floor(oz + dz * (t + 1e-5));
      tMaxX = computeTMax(ox, vx, stepX, dx);
      tMaxY = computeTMax(oy, vy, stepY, dy);
      tMaxZ = computeTMax(oz, vz, stepZ, dz);
      continue;
    }

    const matId =
      decodeCellKind(entry) === CELL_SOLID
        ? decodeCellValue(entry)
        : pool16[
            decodeCellValue(entry) * BRICK_VOXEL_COUNT +
              ((vx & BRICK_MASK) | ((vy & BRICK_MASK) << 3) | ((vz & BRICK_MASK) << 6))
          ];
    const lightBase = matId * MATERIAL_TRANSMISSION_LUT_STRIDE;
    if (light && matId !== AIR_MATERIAL_ID && light.lut[lightBase + 3] > 0) {
      const chord = Math.max(0, Math.min(tMaxX, tMaxY, tMaxZ, tLimit) - t);
      light.opticalDepth[0] += light.lut[lightBase] * chord;
      light.opticalDepth[1] += light.lut[lightBase + 1] * chord;
      light.opticalDepth[2] += light.lut[lightBase + 2] * chord;
    } else if (matId !== AIR_MATERIAL_ID) {
      const hitVoxT = Math.max(0, t <= tEntry + 2e-5 ? tEntry : t);
      const distMeters = hitVoxT * VOXEL_SIZE_METERS;
      const normalX = lastAxis === 0 ? -stepX : 0;
      const normalY = lastAxis === 1 ? -stepY : 0;
      const normalZ = lastAxis === 2 ? -stepZ : 0;
      return {
        hit: true,
        voxelX: vx,
        voxelY: vy,
        voxelZ: vz,
        materialId: matId,
        normalX: normalX === 0 ? 0 : normalX,
        normalY: normalY === 0 ? 0 : normalY,
        normalZ: normalZ === 0 ? 0 : normalZ,
        distanceMeters: distMeters,
        hitPointMeters: [
          originMetersX + dx * distMeters,
          originMetersY + dy * distMeters,
          originMetersZ + dz * distMeters,
        ],
      };
    }

    // 1-voxel Amanatides & Woo step: advance all tied axes simultaneously to skip zero-length corner grazes
    const minTMax = Math.min(tMaxX, tMaxY, tMaxZ);
    t = minTMax;
    const crossX = tMaxX <= minTMax + TIE_EPS;
    const crossY = tMaxY <= minTMax + TIE_EPS;
    const crossZ = tMaxZ <= minTMax + TIE_EPS;
    if (crossX) {
      tMaxX += tDeltaX;
      vx += stepX;
    }
    if (crossY) {
      tMaxY += tDeltaY;
      vy += stepY;
    }
    if (crossZ) {
      tMaxZ += tDeltaZ;
      vz += stepZ;
    }
    lastAxis = crossX ? 0 : crossY ? 1 : 2;
  }

  return null;
}

/**
 * Traces a penetrating projectile ray through multiple thin/destructible materials,
 * accumulating exact chord thickness and energy decay per traversed voxel.
 */
export function raycastPenetration(
  volume: VoxelVolume,
  registry: MaterialRegistry,
  originMetersX: number,
  originMetersY: number,
  originMetersZ: number,
  dirX: number,
  dirY: number,
  dirZ: number,
  initialEnergy: number,
  maxDistanceMeters = 256,
): PenetrationRaycastResult {
  const len = Math.hypot(dirX, dirY, dirZ);
  if (len < 1e-9 || initialEnergy <= 0) {
    return {
      initialEnergy,
      remainingEnergy: 0,
      stopped: true,
      stopPointMeters: [originMetersX, originMetersY, originMetersZ],
      segments: [],
    };
  }

  const dx = dirX / len;
  const dy = dirY / len;
  const dz = dirZ / len;

  const sizeX = volume.sizeX;
  const sizeY = volume.sizeY;
  const sizeZ = volume.sizeZ;

  const ox = originMetersX * INV_VOXEL_SIZE;
  const oy = originMetersY * INV_VOXEL_SIZE;
  const oz = originMetersZ * INV_VOXEL_SIZE;
  const maxVoxDist = maxDistanceMeters * INV_VOXEL_SIZE;

  if (!intersectRayBox(ox, oy, oz, dx, dy, dz, sizeX, sizeY, sizeZ) || slabTMin > maxVoxDist) {
    return {
      initialEnergy,
      remainingEnergy: initialEnergy,
      stopped: false,
      stopPointMeters: [
        originMetersX + dx * maxDistanceMeters,
        originMetersY + dy * maxDistanceMeters,
        originMetersZ + dz * maxDistanceMeters,
      ],
      segments: [],
    };
  }

  const tEntry = slabTMin;
  const tExit = slabTMax;
  const entryAxis = slabEntryAxis;
  const tLimit = Math.min(tExit, maxVoxDist);
  let t = tEntry > 0 ? tEntry + 1e-5 : 0;

  let vx = Math.min(sizeX - 1, Math.max(0, Math.floor(ox + dx * t)));
  let vy = Math.min(sizeY - 1, Math.max(0, Math.floor(oy + dy * t)));
  let vz = Math.min(sizeZ - 1, Math.max(0, Math.floor(oz + dz * t)));

  const stepX = dx > 0 ? 1 : dx < 0 ? -1 : 0;
  const stepY = dy > 0 ? 1 : dy < 0 ? -1 : 0;
  const stepZ = dz > 0 ? 1 : dz < 0 ? -1 : 0;

  const tDeltaX = stepX !== 0 ? Math.abs(1 / dx) : Number.POSITIVE_INFINITY;
  const tDeltaY = stepY !== 0 ? Math.abs(1 / dy) : Number.POSITIVE_INFINITY;
  const tDeltaZ = stepZ !== 0 ? Math.abs(1 / dz) : Number.POSITIVE_INFINITY;

  let tMaxX = computeTMax(ox, vx, stepX, dx);
  let tMaxY = computeTMax(oy, vy, stepY, dy);
  let tMaxZ = computeTMax(oz, vz, stepZ, dz);

  let energy = initialEnergy;
  let lastAxis = entryAxis >= 0 ? entryAxis : fallbackAxisFromDir(dx, dy, dz);
  const segments: PenetrationSegment[] = [];
  let activeSeg: PenetrationSegment | null = null;

  const bricksX = volume.bricksX;
  const bricksY = volume.bricksY;
  const macrosX = volume.macrosX;
  const macrosY = volume.macrosY;
  const macroMask = volume.macroMask;
  const indirection = volume.indirection;
  const pool16 = volume.brickPool16;
  const decayLut = registry.getCpuTables().penetrationDecay;
  const decayLutLen = decayLut.length;

  const maxIter = sizeX + sizeY + sizeZ + 16;
  for (let iter = 0; iter < maxIter && t <= tLimit; iter++) {
    if (vx < 0 || vy < 0 || vz < 0 || vx >= sizeX || vy >= sizeY || vz >= sizeZ) {
      break;
    }

    const bx = vx >>> BRICK_SHIFT;
    const by = vy >>> BRICK_SHIFT;
    const bz = vz >>> BRICK_SHIFT;
    const mx = bx >>> 2;
    const my = by >>> 2;
    const mz = bz >>> 2;

    const mBase = (mx + macrosX * (my + macrosY * mz)) << 1;
    if ((macroMask[mBase] | macroMask[mBase + 1]) === 0) {
      activeSeg = null;
      const cellMinX = mx * MACRO_VOXEL_SIZE;
      const cellMinY = my * MACRO_VOXEL_SIZE;
      const cellMinZ = mz * MACRO_VOXEL_SIZE;
      const exitX =
        stepX > 0
          ? (cellMinX + MACRO_VOXEL_SIZE - ox) / dx
          : stepX < 0
            ? (cellMinX - ox) / dx
            : Number.POSITIVE_INFINITY;
      const exitY =
        stepY > 0
          ? (cellMinY + MACRO_VOXEL_SIZE - oy) / dy
          : stepY < 0
            ? (cellMinY - oy) / dy
            : Number.POSITIVE_INFINITY;
      const exitZ =
        stepZ > 0
          ? (cellMinZ + MACRO_VOXEL_SIZE - oz) / dz
          : stepZ < 0
            ? (cellMinZ - oz) / dz
            : Number.POSITIVE_INFINITY;

      const minExit = Math.min(exitX, exitY, exitZ);
      t = minExit;
      const crossX = exitX <= minExit + TIE_EPS;
      const crossY = exitY <= minExit + TIE_EPS;
      const crossZ = exitZ <= minExit + TIE_EPS;
      lastAxis = crossX ? 0 : crossY ? 1 : 2;
      vx = crossX
        ? stepX > 0
          ? cellMinX + MACRO_VOXEL_SIZE
          : cellMinX - 1
        : Math.floor(ox + dx * (t + 1e-5));
      vy = crossY
        ? stepY > 0
          ? cellMinY + MACRO_VOXEL_SIZE
          : cellMinY - 1
        : Math.floor(oy + dy * (t + 1e-5));
      vz = crossZ
        ? stepZ > 0
          ? cellMinZ + MACRO_VOXEL_SIZE
          : cellMinZ - 1
        : Math.floor(oz + dz * (t + 1e-5));
      tMaxX = computeTMax(ox, vx, stepX, dx);
      tMaxY = computeTMax(oy, vy, stepY, dy);
      tMaxZ = computeTMax(oz, vz, stepZ, dz);
      continue;
    }

    const entry = indirection[bx + bricksX * (by + bricksY * bz)];
    if (entry === CELL_EMPTY) {
      activeSeg = null;
      const bMinX = bx * BRICK_SIZE;
      const bMinY = by * BRICK_SIZE;
      const bMinZ = bz * BRICK_SIZE;
      const exitX =
        stepX > 0
          ? (bMinX + BRICK_SIZE - ox) / dx
          : stepX < 0
            ? (bMinX - ox) / dx
            : Number.POSITIVE_INFINITY;
      const exitY =
        stepY > 0
          ? (bMinY + BRICK_SIZE - oy) / dy
          : stepY < 0
            ? (bMinY - oy) / dy
            : Number.POSITIVE_INFINITY;
      const exitZ =
        stepZ > 0
          ? (bMinZ + BRICK_SIZE - oz) / dz
          : stepZ < 0
            ? (bMinZ - oz) / dz
            : Number.POSITIVE_INFINITY;

      const minExit = Math.min(exitX, exitY, exitZ);
      t = minExit;
      const crossX = exitX <= minExit + TIE_EPS;
      const crossY = exitY <= minExit + TIE_EPS;
      const crossZ = exitZ <= minExit + TIE_EPS;
      lastAxis = crossX ? 0 : crossY ? 1 : 2;
      vx = crossX ? (stepX > 0 ? bMinX + BRICK_SIZE : bMinX - 1) : Math.floor(ox + dx * (t + 1e-5));
      vy = crossY ? (stepY > 0 ? bMinY + BRICK_SIZE : bMinY - 1) : Math.floor(oy + dy * (t + 1e-5));
      vz = crossZ ? (stepZ > 0 ? bMinZ + BRICK_SIZE : bMinZ - 1) : Math.floor(oz + dz * (t + 1e-5));
      tMaxX = computeTMax(ox, vx, stepX, dx);
      tMaxY = computeTMax(oy, vy, stepY, dy);
      tMaxZ = computeTMax(oz, vz, stepZ, dz);
      continue;
    }

    const matId =
      decodeCellKind(entry) === CELL_SOLID
        ? decodeCellValue(entry)
        : pool16[
            decodeCellValue(entry) * BRICK_VOXEL_COUNT +
              ((vx & BRICK_MASK) | ((vy & BRICK_MASK) << 3) | ((vz & BRICK_MASK) << 6))
          ];

    const nextT = Math.min(tMaxX, tMaxY, tMaxZ);
    const crossX = tMaxX <= nextT + TIE_EPS;
    const crossY = tMaxY <= nextT + TIE_EPS;
    const crossZ = tMaxZ <= nextT + TIE_EPS;
    if (crossX) tMaxX += tDeltaX;
    if (crossY) tMaxY += tDeltaY;
    if (crossZ) tMaxZ += tDeltaZ;
    const nextAxis = crossX ? 0 : crossY ? 1 : 2;

    const clampedNextT = Math.min(nextT, tLimit);
    const chordVoxels = Math.max(0, clampedNextT - t);

    if (chordVoxels > 1e-9) {
      if (matId !== AIR_MATERIAL_ID) {
        const decayPerVoxel =
          matId < decayLutLen ? decayLut[matId] : (registry.get(matId)?.penetrationDecay ?? 15);
        const cost = decayPerVoxel * chordVoxels;

        if (!activeSeg || activeSeg.materialId !== matId) {
          const nX = lastAxis === 0 ? -stepX : 0;
          const nY = lastAxis === 1 ? -stepY : 0;
          const nZ = lastAxis === 2 ? -stepZ : 0;
          const entryDistM = t * VOXEL_SIZE_METERS;
          const entryPt: [number, number, number] = [
            originMetersX + dx * entryDistM,
            originMetersY + dy * entryDistM,
            originMetersZ + dz * entryDistM,
          ];
          const entryRatio =
            initialEnergy > 0 ? Math.max(0, Math.min(1, energy / initialEnergy)) : 0;
          activeSeg = {
            entryVoxel: [vx, vy, vz],
            entryNormal: [nX === 0 ? 0 : nX, nY === 0 ? 0 : nY, nZ === 0 ? 0 : nZ],
            materialId: matId,
            entryDistanceMeters: entryDistM,
            thicknessMeters: 0,
            entryPointMeters: entryPt,
            exitPointMeters: [...entryPt],
            entryEnergyRatio: entryRatio,
            exitEnergyRatio: entryRatio,
          };
          segments.push(activeSeg);
        }

        if (energy <= cost) {
          const frac = Number.isFinite(cost) && cost > 0 ? energy / cost : 0;
          const stopT = (t + chordVoxels * frac) * VOXEL_SIZE_METERS;
          const stopPt: [number, number, number] = [
            originMetersX + dx * stopT,
            originMetersY + dy * stopT,
            originMetersZ + dz * stopT,
          ];
          activeSeg.thicknessMeters += chordVoxels * frac * VOXEL_SIZE_METERS;
          activeSeg.exitPointMeters = stopPt;
          activeSeg.exitEnergyRatio = 0;
          return {
            initialEnergy,
            remainingEnergy: 0,
            stopped: true,
            stopPointMeters: stopPt,
            segments,
          };
        }

        energy -= cost;
        const exitDistM = clampedNextT * VOXEL_SIZE_METERS;
        activeSeg.thicknessMeters += chordVoxels * VOXEL_SIZE_METERS;
        activeSeg.exitPointMeters = [
          originMetersX + dx * exitDistM,
          originMetersY + dy * exitDistM,
          originMetersZ + dz * exitDistM,
        ];
        activeSeg.exitEnergyRatio =
          initialEnergy > 0 ? Math.max(0, Math.min(1, energy / initialEnergy)) : 0;
      } else {
        activeSeg = null;
      }
    }

    t = nextT;
    lastAxis = nextAxis;
    if (crossX) vx += stepX;
    if (crossY) vy += stepY;
    if (crossZ) vz += stepZ;
  }

  const finalDist = Math.min(maxDistanceMeters, tLimit * VOXEL_SIZE_METERS);
  return {
    initialEnergy,
    remainingEnergy: energy,
    stopped: false,
    stopPointMeters: [
      originMetersX + dx * finalDist,
      originMetersY + dy * finalDist,
      originMetersZ + dz * finalDist,
    ],
    segments,
  };
}
