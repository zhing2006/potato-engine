import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  INV_VOXEL_SIZE,
} from '../constants.ts';
import {
  type AABBBox,
  overlapsSolidVoxels,
  type SweptMoveOptions,
  type SweptMoveResult,
} from '../raycast/sweep-collision.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import type { DynamicVoxelBody, InternalBodyRecord } from './physics-types.ts';

function overlapsDynamicBody(
  publicBody: DynamicVoxelBody,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): boolean {
  const bAabb = publicBody.worldAabb;
  const bMinX = bAabb[0];
  const bMinY = bAabb[1];
  const bMinZ = bAabb[2];
  const bMaxX = bAabb[3];
  const bMaxY = bAabb[4];
  const bMaxZ = bAabb[5];
  if (
    maxX <= bMinX ||
    minX >= bMaxX ||
    maxY <= bMinY ||
    minY >= bMaxY ||
    maxZ <= bMinZ ||
    minZ >= bMaxZ
  ) {
    return false;
  }
  // Sample grid inside intersection box at 0.08m intervals against rotated DynamicVoxelBody
  const ix0 = Math.max(minX + 1e-3, bMinX);
  const iy0 = Math.max(minY + 1e-3, bMinY);
  const iz0 = Math.max(minZ + 1e-3, bMinZ);
  const ix1 = Math.min(maxX - 1e-3, bMaxX);
  const iy1 = Math.min(maxY - 1e-3, bMaxY);
  const iz1 = Math.min(maxZ - 1e-3, bMaxZ);
  if (ix0 > ix1 + 1e-5 || iy0 > iy1 + 1e-5 || iz0 > iz1 + 1e-5) {
    return false;
  }

  // Precompute inverse rotation matrix (-qx, -qy, -qz, qw) scaled to voxel units
  const rot = publicBody.rotation;
  const iqx = -rot[0];
  const iqy = -rot[1];
  const iqz = -rot[2];
  const qw = rot[3];
  const x2 = iqx + iqx;
  const y2 = iqy + iqy;
  const z2 = iqz + iqz;
  const xx = iqx * x2;
  const xy = iqx * y2;
  const xz = iqx * z2;
  const yy = iqy * y2;
  const yz = iqy * z2;
  const zz = iqz * z2;
  const wx = qw * x2;
  const wy = qw * y2;
  const wz = qw * z2;

  const m00 = (1 - (yy + zz)) * INV_VOXEL_SIZE;
  const m01 = (xy - wz) * INV_VOXEL_SIZE;
  const m02 = (xz + wy) * INV_VOXEL_SIZE;
  const m10 = (xy + wz) * INV_VOXEL_SIZE;
  const m11 = (1 - (xx + zz)) * INV_VOXEL_SIZE;
  const m12 = (yz - wx) * INV_VOXEL_SIZE;
  const m20 = (xz - wy) * INV_VOXEL_SIZE;
  const m21 = (yz + wx) * INV_VOXEL_SIZE;
  const m22 = (1 - (xx + yy)) * INV_VOXEL_SIZE;

  const pos = publicBody.position;
  const dx0 = ix0 - pos[0];
  const dy0 = iy0 - pos[1];
  const dz0 = iz0 - pos[2];
  const baseVx = m00 * dx0 + m01 * dy0 + m02 * dz0;
  const baseVy = m10 * dx0 + m11 * dy0 + m12 * dz0;
  const baseVz = m20 * dx0 + m21 * dy0 + m22 * dz0;

  const vol = publicBody.volume;
  const sizeX = vol.sizeX;
  const sizeY = vol.sizeY;
  const sizeZ = vol.sizeZ;
  const bricksX = vol.bricksX;
  const bricksY = vol.bricksY;
  const indirection = vol.indirection;
  const pool16 = vol.brickPool16;
  let lastBIdx = -1;
  let lastEntry = CELL_EMPTY;

  const step = 0.08;
  for (let sy = iy0; sy <= iy1 + 1e-5; sy = sy < iy1 && sy + step > iy1 ? iy1 : sy + step) {
    const dsy = sy - iy0;
    const yx = baseVx + m01 * dsy;
    const yy0 = baseVy + m11 * dsy;
    const yz0 = baseVz + m21 * dsy;
    for (let sz = iz0; sz <= iz1 + 1e-5; sz = sz < iz1 && sz + step > iz1 ? iz1 : sz + step) {
      const dsz = sz - iz0;
      const yzx = yx + m02 * dsz;
      const yzy = yy0 + m12 * dsz;
      const yzz = yz0 + m22 * dsz;
      for (let sx = ix0; sx <= ix1 + 1e-5; sx = sx < ix1 && sx + step > ix1 ? ix1 : sx + step) {
        const dsx = sx - ix0;
        const vx = Math.floor(yzx + m00 * dsx);
        const vy = Math.floor(yzy + m10 * dsx);
        const vz = Math.floor(yzz + m20 * dsx);
        if (vx < 0 || vy < 0 || vz < 0 || vx >= sizeX || vy >= sizeY || vz >= sizeZ) {
          continue;
        }
        const bIdx =
          (vx >>> BRICK_SHIFT) + bricksX * ((vy >>> BRICK_SHIFT) + bricksY * (vz >>> BRICK_SHIFT));
        if (bIdx !== lastBIdx) {
          lastBIdx = bIdx;
          lastEntry = indirection[bIdx];
        }
        if (lastEntry === CELL_EMPTY) continue;
        if (decodeCellKind(lastEntry) === CELL_SOLID) {
          if (decodeCellValue(lastEntry) !== AIR_MATERIAL_ID) return true;
          continue;
        }
        const localIdx = (vx & BRICK_MASK) | ((vy & BRICK_MASK) << 3) | ((vz & BRICK_MASK) << 6);
        if (pool16[decodeCellValue(lastEntry) * BRICK_VOXEL_COUNT + localIdx] !== AIR_MATERIAL_ID) {
          return true;
        }
      }
    }
  }
  return false;
}

export function overlapsSolidWithBodyList(
  staticVolume: VoxelVolume,
  bodies: readonly DynamicVoxelBody[],
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): boolean {
  if (overlapsSolidVoxels(staticVolume, minX, minY, minZ, maxX, maxY, maxZ)) {
    return true;
  }
  const len = bodies.length;
  for (let i = 0; i < len; i++) {
    if (overlapsDynamicBody(bodies[i], minX, minY, minZ, maxX, maxY, maxZ)) {
      return true;
    }
  }
  return false;
}

/**
 * Tests whether an axis-aligned world-space box overlaps either the static voxel world
 * or any active DynamicVoxelBody (matching `moveCharacter` collision semantics).
 */
export function overlapsSolidWorldOrBodies(
  staticVolume: VoxelVolume,
  bodies: Iterable<InternalBodyRecord>,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): boolean {
  if (overlapsSolidVoxels(staticVolume, minX, minY, minZ, maxX, maxY, maxZ)) {
    return true;
  }
  for (const { publicBody } of bodies) {
    if (overlapsDynamicBody(publicBody, minX, minY, minZ, maxX, maxY, maxZ)) {
      return true;
    }
  }
  return false;
}

let charSweepPos = 0;
let charSweepBlocked = false;

function sweepCharacterAxis(
  overlapsSolid: (
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ) => boolean,
  startX: number,
  startY: number,
  startZ: number,
  hx: number,
  hy: number,
  hz: number,
  axis: 0 | 1 | 2,
  delta: number,
): void {
  const startPos = axis === 0 ? startX : axis === 1 ? startY : startZ;
  if (Math.abs(delta) < 1e-9) {
    charSweepPos = startPos;
    charSweepBlocked = false;
    return;
  }
  let c0 = startX;
  let c1 = startY;
  let c2 = startZ;
  const steps = Math.max(1, Math.ceil(Math.abs(delta) / 0.04));
  const stepDelta = delta / steps;
  for (let i = 0; i < steps; i++) {
    const prev = axis === 0 ? c0 : axis === 1 ? c1 : c2;
    const next = prev + stepDelta;
    if (axis === 0) c0 = next;
    else if (axis === 1) c1 = next;
    else c2 = next;

    if (overlapsSolid(c0 - hx, c1 - hy, c2 - hz, c0 + hx, c1 + hy, c2 + hz)) {
      // Binary-search within the colliding sub-step to settle within < 0.7mm of the contact surface
      // so low-FPS vertical drops never hover >1cm above ground and fail grounded checks!
      let lo = prev;
      let hi = next;
      for (let b = 0; b < 6; b++) {
        const mid = (lo + hi) * 0.5;
        if (axis === 0) c0 = mid;
        else if (axis === 1) c1 = mid;
        else c2 = mid;
        if (overlapsSolid(c0 - hx, c1 - hy, c2 - hz, c0 + hx, c1 + hy, c2 + hz)) {
          hi = mid;
        } else {
          lo = mid;
        }
      }
      charSweepPos = lo;
      charSweepBlocked = true;
      return;
    }
  }
  charSweepPos = axis === 0 ? c0 : axis === 1 ? c1 : c2;
  charSweepBlocked = false;
}

/**
 * Sweeps a character AABB against BOTH the static voxel world AND fallen/tilted DynamicVoxelBodies,
 * allowing players to walk up tilted fallen wall slabs as ramps onto upper floors!
 */
export function moveCharacterInWorld(
  overlapsSolid: (
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ) => boolean,
  box: AABBBox,
  velX: number,
  velY: number,
  velZ: number,
  dt: number,
  options: SweptMoveOptions = {},
): SweptMoveResult {
  const maxStep = options.maxStepHeightMeters ?? 0.32;
  const cx = box.centerX;
  let cy = box.centerY;
  const cz = box.centerZ;
  const { halfX: hx, halfY: hy, halfZ: hz } = box;

  let outVx = velX;
  let outVy = velY;
  let outVz = velZ;

  const dy = velY * dt;
  sweepCharacterAxis(overlapsSolid, cx, cy, cz, hx, hy, hz, 1, dy);
  cy = charSweepPos;
  let startedGrounded = false;
  let hitCeiling = false;

  if (charSweepBlocked) {
    if (dy < 0) startedGrounded = true;
    else if (dy > 0) hitCeiling = true;
    outVy = 0;
  } else {
    startedGrounded = overlapsSolid(cx - hx, cy - hy - 0.01, cz - hz, cx + hx, cy - hy, cz + hz);
  }

  const dx = velX * dt;
  const dz = velZ * dt;
  sweepCharacterAxis(overlapsSolid, cx, cy, cz, hx, hy, hz, 0, dx);
  const baseXPos = charSweepPos;
  const baseXBlocked = charSweepBlocked;
  sweepCharacterAxis(overlapsSolid, baseXPos, cy, cz, hx, hy, hz, 2, dz);
  const baseZPos = charSweepPos;
  const baseZBlocked = charSweepBlocked;

  let finalX = baseXPos;
  let finalY = cy;
  let finalZ = baseZPos;
  let blockedX = baseXBlocked;
  let blockedZ = baseZBlocked;
  let steppedHeightMeters = 0;

  if (startedGrounded && maxStep > 0 && (blockedX || blockedZ)) {
    sweepCharacterAxis(overlapsSolid, cx, cy, cz, hx, hy, hz, 1, maxStep);
    const upPos = charSweepPos;
    if (upPos > cy + 0.01) {
      sweepCharacterAxis(overlapsSolid, cx, upPos, cz, hx, hy, hz, 0, dx);
      const sXPos = charSweepPos;
      const sXBlocked = charSweepBlocked;
      sweepCharacterAxis(overlapsSolid, sXPos, upPos, cz, hx, hy, hz, 2, dz);
      const sZPos = charSweepPos;
      const sZBlocked = charSweepBlocked;

      const baseD2 = (finalX - cx) ** 2 + (finalZ - cz) ** 2;
      const stepD2 = (sXPos - cx) ** 2 + (sZPos - cz) ** 2;
      const clearedBlockedAxis = (blockedX && !sXBlocked) || (blockedZ && !sZBlocked);
      if (stepD2 > baseD2 + 1e-9 || (clearedBlockedAxis && stepD2 >= baseD2 - 1e-9)) {
        sweepCharacterAxis(overlapsSolid, sXPos, upPos, sZPos, hx, hy, hz, 1, -(upPos - cy));
        const downPos = charSweepPos;
        const climbed = downPos - cy;
        if (climbed >= -1e-3 && climbed <= maxStep + 1e-3) {
          finalX = sXPos;
          finalY = downPos;
          finalZ = sZPos;
          blockedX = sXBlocked;
          blockedZ = sZBlocked;
          steppedHeightMeters = Math.max(0, climbed);
        }
      }
    }
  }

  if (blockedX) outVx = 0;
  if (blockedZ) outVz = 0;

  // Re-check support at the final horizontal position and snap down small stair drops when grounded
  let grounded =
    outVy > 0
      ? false
      : overlapsSolid(
          finalX - hx,
          finalY - hy - 0.01,
          finalZ - hz,
          finalX + hx,
          finalY - hy,
          finalZ + hz,
        );

  if (!grounded && startedGrounded && outVy <= 0 && maxStep > 0 && steppedHeightMeters === 0) {
    sweepCharacterAxis(overlapsSolid, finalX, finalY, finalZ, hx, hy, hz, 1, -(maxStep + 0.005));
    const drop = finalY - charSweepPos;
    if (charSweepBlocked && drop > 0 && drop <= maxStep + 1e-3) {
      finalY = charSweepPos;
      outVy = 0;
      grounded = true;
      steppedHeightMeters = -drop;
    }
  }

  return {
    centerX: finalX,
    centerY: finalY,
    centerZ: finalZ,
    velocityX: outVx,
    velocityY: outVy,
    velocityZ: outVz,
    grounded,
    hitCeiling,
    hitWall: blockedX || blockedZ,
    steppedHeightMeters,
  };
}
