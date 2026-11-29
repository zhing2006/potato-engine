import { AIR_MATERIAL_ID, INV_VOXEL_SIZE, VOXEL_SIZE_METERS } from '../constants.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';

export interface AABBBox {
  /** Center position in meters (foot-relative or center-relative: here min + halfExtents). */
  centerX: number;
  centerY: number;
  centerZ: number;
  halfX: number;
  halfY: number;
  halfZ: number;
}

export interface SweptMoveOptions {
  /** Maximum step height in meters to automatically climb over 0.1m~0.3m voxel rubble. */
  maxStepHeightMeters?: number;
}

export interface SweptMoveResult {
  centerX: number;
  centerY: number;
  centerZ: number;
  velocityX: number;
  velocityY: number;
  velocityZ: number;
  grounded: boolean;
  hitCeiling: boolean;
  hitWall: boolean;
  /** Signed vertical snap in meters (>0 stepped up, <0 stepped down onto a lower tread). */
  steppedHeightMeters: number;
}

const EPS = 1e-4;

export function overlapsSolidVoxels(
  volume: VoxelVolume,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): boolean {
  const vx0 = Math.floor((minX + EPS) * INV_VOXEL_SIZE);
  const vy0 = Math.floor((minY + EPS) * INV_VOXEL_SIZE);
  const vz0 = Math.floor((minZ + EPS) * INV_VOXEL_SIZE);
  const vx1 = Math.floor((maxX - EPS) * INV_VOXEL_SIZE);
  const vy1 = Math.floor((maxY - EPS) * INV_VOXEL_SIZE);
  const vz1 = Math.floor((maxZ - EPS) * INV_VOXEL_SIZE);

  for (let z = vz0; z <= vz1; z++) {
    for (let y = vy0; y <= vy1; y++) {
      for (let x = vx0; x <= vx1; x++) {
        if (volume.getVoxel(x, y, z) !== AIR_MATERIAL_ID) {
          return true;
        }
      }
    }
  }
  return false;
}

function sweepSingleAxis(
  volume: VoxelVolume,
  cx: number,
  cy: number,
  cz: number,
  hx: number,
  hy: number,
  hz: number,
  axis: 0 | 1 | 2,
  delta: number,
): { pos: number; blocked: boolean } {
  if (Math.abs(delta) < 1e-9) {
    return { pos: axis === 0 ? cx : axis === 1 ? cy : cz, blocked: false };
  }

  const center = [cx, cy, cz];
  const half = [hx, hy, hz];
  const sign = delta > 0 ? 1 : -1;

  // Sub-step by at most half a voxel (0.05m) to prevent tunneling at high speed
  const maxStep = VOXEL_SIZE_METERS * 0.5;
  const steps = Math.max(1, Math.ceil(Math.abs(delta) / maxStep));
  const stepDelta = delta / steps;

  for (let s = 0; s < steps; s++) {
    const candidate = center[axis] + stepDelta;
    const prev = center[axis];
    center[axis] = candidate;

    const minX = center[0] - half[0];
    const maxX = center[0] + half[0];
    const minY = center[1] - half[1];
    const maxY = center[1] + half[1];
    const minZ = center[2] - half[2];
    const maxZ = center[2] + half[2];

    if (overlapsSolidVoxels(volume, minX, minY, minZ, maxX, maxY, maxZ)) {
      // Snap tightly against the blocking voxel plane
      if (sign > 0) {
        const leadingVox = Math.floor((candidate + half[axis] - EPS) * INV_VOXEL_SIZE);
        const snapped = leadingVox * VOXEL_SIZE_METERS - half[axis] - EPS;
        center[axis] = Math.max(prev, snapped);
      } else {
        const leadingVox = Math.floor((candidate - half[axis] + EPS) * INV_VOXEL_SIZE);
        const snapped = (leadingVox + 1) * VOXEL_SIZE_METERS + half[axis] + EPS;
        center[axis] = Math.min(prev, snapped);
      }
      return { pos: center[axis], blocked: true };
    }
  }

  return { pos: center[axis], blocked: false };
}

/**
 * Moves an axis-aligned bounding box through a VoxelVolume with wall sliding
 * and automatic rubble/stair stepping (default <= 0.32m = 3 voxels).
 */
export function moveSweptAABB(
  volume: VoxelVolume,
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

  // 1. Vertical sweep first so grounded state is accurate before horizontal motion
  const dy = velY * dt;
  const resY = sweepSingleAxis(volume, cx, cy, cz, hx, hy, hz, 1, dy);
  cy = resY.pos;
  let startedGrounded = false;
  let hitCeiling = false;

  if (resY.blocked) {
    if (dy < 0) startedGrounded = true;
    else if (dy > 0) hitCeiling = true;
    outVy = 0;
  } else {
    // Also detect resting right on top of ground within skin tolerance
    startedGrounded = overlapsSolidVoxels(
      volume,
      cx - hx,
      cy - hy - 0.005,
      cz - hz,
      cx + hx,
      cy - hy,
      cz + hz,
    );
  }

  // 2. Horizontal X + Z sweep
  const dx = velX * dt;
  const dz = velZ * dt;

  const baseResX = sweepSingleAxis(volume, cx, cy, cz, hx, hy, hz, 0, dx);
  const afterX = baseResX.pos;
  const baseResZ = sweepSingleAxis(volume, afterX, cy, cz, hx, hy, hz, 2, dz);
  const afterZ = baseResZ.pos;

  let finalX = afterX;
  let finalY = cy;
  let finalZ = afterZ;
  let blockedX = baseResX.blocked;
  let blockedZ = baseResZ.blocked;
  let steppedHeightMeters = 0;

  // 3. Auto-step over <= maxStep rubble/stairs when grounded and horizontally blocked
  if (startedGrounded && maxStep > 0 && (blockedX || blockedZ)) {
    const upRes = sweepSingleAxis(volume, cx, cy, cz, hx, hy, hz, 1, maxStep);
    const liftedY = upRes.pos;
    if (liftedY > cy + 0.01) {
      const stepResX = sweepSingleAxis(volume, cx, liftedY, cz, hx, hy, hz, 0, dx);
      const stepResZ = sweepSingleAxis(volume, stepResX.pos, liftedY, cz, hx, hy, hz, 2, dz);
      const baseHorizDist2 = (afterX - cx) ** 2 + (afterZ - cz) ** 2;
      const stepHorizDist2 = (stepResX.pos - cx) ** 2 + (stepResZ.pos - cz) ** 2;

      const clearedBlockedAxis = (blockedX && !stepResX.blocked) || (blockedZ && !stepResZ.blocked);
      if (
        stepHorizDist2 > baseHorizDist2 + 1e-9 ||
        (clearedBlockedAxis && stepHorizDist2 >= baseHorizDist2 - 1e-9)
      ) {
        // Settle back down onto the new step surface
        const downRes = sweepSingleAxis(
          volume,
          stepResX.pos,
          liftedY,
          stepResZ.pos,
          hx,
          hy,
          hz,
          1,
          -(liftedY - cy),
        );
        const climbed = downRes.pos - cy;
        if (climbed >= -1e-3 && climbed <= maxStep + 1e-3) {
          finalX = stepResX.pos;
          finalY = downRes.pos;
          finalZ = stepResZ.pos;
          blockedX = stepResX.blocked;
          blockedZ = stepResZ.blocked;
          steppedHeightMeters = Math.max(0, climbed);
        }
      }
    }
  }

  if (blockedX) outVx = 0;
  if (blockedZ) outVz = 0;

  // 4. Re-evaluate support at the final horizontal position and snap down small stair drops when grounded
  let grounded =
    outVy > 0
      ? false
      : overlapsSolidVoxels(
          volume,
          finalX - hx,
          finalY - hy - 0.005,
          finalZ - hz,
          finalX + hx,
          finalY - hy,
          finalZ + hz,
        );

  if (!grounded && startedGrounded && outVy <= 0 && maxStep > 0 && steppedHeightMeters === 0) {
    const stepDownRes = sweepSingleAxis(
      volume,
      finalX,
      finalY,
      finalZ,
      hx,
      hy,
      hz,
      1,
      -(maxStep + 0.005),
    );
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
