import { AIR_MATERIAL_ID, INV_VOXEL_SIZE } from '../constants.ts';
import {
  type AABBBox,
  overlapsSolidVoxels,
  type SweptMoveOptions,
  type SweptMoveResult,
} from '../raycast/sweep-collision.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import { worldToBodyLocal } from './body-math.ts';
import type { InternalBodyRecord } from './physics-types.ts';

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
    const [bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ] = publicBody.worldAabb;
    if (
      maxX <= bMinX ||
      minX >= bMaxX ||
      maxY <= bMinY ||
      minY >= bMaxY ||
      maxZ <= bMinZ ||
      minZ >= bMaxZ
    ) {
      continue;
    }
    // Sample grid inside intersection box at 0.08m intervals against rotated DynamicVoxelBody
    const ix0 = Math.max(minX + 1e-3, bMinX);
    const iy0 = Math.max(minY + 1e-3, bMinY);
    const iz0 = Math.max(minZ + 1e-3, bMinZ);
    const ix1 = Math.min(maxX - 1e-3, bMaxX);
    const iy1 = Math.min(maxY - 1e-3, bMaxY);
    const iz1 = Math.min(maxZ - 1e-3, bMaxZ);
    const step = 0.08;
    for (let sz = iz0; sz <= iz1 + 1e-5; sz = sz < iz1 && sz + step > iz1 ? iz1 : sz + step) {
      for (let sy = iy0; sy <= iy1 + 1e-5; sy = sy < iy1 && sy + step > iy1 ? iy1 : sy + step) {
        for (let sx = ix0; sx <= ix1 + 1e-5; sx = sx < ix1 && sx + step > ix1 ? ix1 : sx + step) {
          const [lx, ly, lz] = worldToBodyLocal(sx, sy, sz, publicBody);
          const vx = Math.floor(lx * INV_VOXEL_SIZE);
          const vy = Math.floor(ly * INV_VOXEL_SIZE);
          const vz = Math.floor(lz * INV_VOXEL_SIZE);
          if (publicBody.volume.getVoxel(vx, vy, vz) !== AIR_MATERIAL_ID) {
            return true;
          }
        }
      }
    }
  }
  return false;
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

  const overlapsWorldOrBodies = (
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ): boolean => overlapsSolid(minX, minY, minZ, maxX, maxY, maxZ);

  const sweepAxis = (
    startX: number,
    startY: number,
    startZ: number,
    axis: 0 | 1 | 2,
    delta: number,
  ): { pos: number; blocked: boolean } => {
    const c = [startX, startY, startZ];
    if (Math.abs(delta) < 1e-9) return { pos: c[axis], blocked: false };
    const steps = Math.max(1, Math.ceil(Math.abs(delta) / 0.04));
    const stepDelta = delta / steps;
    for (let i = 0; i < steps; i++) {
      const prev = c[axis];
      const next = prev + stepDelta;
      c[axis] = next;
      if (overlapsWorldOrBodies(c[0] - hx, c[1] - hy, c[2] - hz, c[0] + hx, c[1] + hy, c[2] + hz)) {
        // Binary-search within the colliding sub-step to settle within < 0.7mm of the contact surface
        // so low-FPS vertical drops never hover >1cm above ground and fail grounded checks!
        let lo = prev;
        let hi = next;
        for (let b = 0; b < 6; b++) {
          const mid = (lo + hi) * 0.5;
          c[axis] = mid;
          if (
            overlapsWorldOrBodies(c[0] - hx, c[1] - hy, c[2] - hz, c[0] + hx, c[1] + hy, c[2] + hz)
          ) {
            hi = mid;
          } else {
            lo = mid;
          }
        }
        c[axis] = lo;
        return { pos: c[axis], blocked: true };
      }
    }
    return { pos: c[axis], blocked: false };
  };

  const dy = velY * dt;
  const resY = sweepAxis(cx, cy, cz, 1, dy);
  cy = resY.pos;
  let startedGrounded = false;
  let hitCeiling = false;

  if (resY.blocked) {
    if (dy < 0) startedGrounded = true;
    else if (dy > 0) hitCeiling = true;
    outVy = 0;
  } else {
    startedGrounded = overlapsWorldOrBodies(
      cx - hx,
      cy - hy - 0.01,
      cz - hz,
      cx + hx,
      cy - hy,
      cz + hz,
    );
  }

  const dx = velX * dt;
  const dz = velZ * dt;
  const baseResX = sweepAxis(cx, cy, cz, 0, dx);
  const baseResZ = sweepAxis(baseResX.pos, cy, cz, 2, dz);

  let finalX = baseResX.pos;
  let finalY = cy;
  let finalZ = baseResZ.pos;
  let blockedX = baseResX.blocked;
  let blockedZ = baseResZ.blocked;
  let steppedHeightMeters = 0;

  if (startedGrounded && maxStep > 0 && (blockedX || blockedZ)) {
    const upRes = sweepAxis(cx, cy, cz, 1, maxStep);
    if (upRes.pos > cy + 0.01) {
      const sX = sweepAxis(cx, upRes.pos, cz, 0, dx);
      const sZ = sweepAxis(sX.pos, upRes.pos, cz, 2, dz);
      const baseD2 = (finalX - cx) ** 2 + (finalZ - cz) ** 2;
      const stepD2 = (sX.pos - cx) ** 2 + (sZ.pos - cz) ** 2;
      const clearedBlockedAxis = (blockedX && !sX.blocked) || (blockedZ && !sZ.blocked);
      if (stepD2 > baseD2 + 1e-9 || (clearedBlockedAxis && stepD2 >= baseD2 - 1e-9)) {
        const downRes = sweepAxis(sX.pos, upRes.pos, sZ.pos, 1, -(upRes.pos - cy));
        const climbed = downRes.pos - cy;
        if (climbed >= -1e-3 && climbed <= maxStep + 1e-3) {
          finalX = sX.pos;
          finalY = downRes.pos;
          finalZ = sZ.pos;
          blockedX = sX.blocked;
          blockedZ = sZ.blocked;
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
      : overlapsWorldOrBodies(
          finalX - hx,
          finalY - hy - 0.01,
          finalZ - hz,
          finalX + hx,
          finalY - hy,
          finalZ + hz,
        );

  if (!grounded && startedGrounded && outVy <= 0 && maxStep > 0 && steppedHeightMeters === 0) {
    const stepDownRes = sweepAxis(finalX, finalY, finalZ, 1, -(maxStep + 0.005));
    const drop = finalY - stepDownRes.pos;
    if (stepDownRes.blocked && drop > 0 && drop <= maxStep + 1e-3) {
      finalY = stepDownRes.pos;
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
