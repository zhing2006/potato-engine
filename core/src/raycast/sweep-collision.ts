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
  VOXEL_SIZE_METERS,
} from '../constants.ts';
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
  const vx0 = Math.max(0, Math.floor((minX + EPS) * INV_VOXEL_SIZE));
  const vy0 = Math.max(0, Math.floor((minY + EPS) * INV_VOXEL_SIZE));
  const vz0 = Math.max(0, Math.floor((minZ + EPS) * INV_VOXEL_SIZE));
  const vx1 = Math.min(volume.sizeX - 1, Math.floor((maxX - EPS) * INV_VOXEL_SIZE));
  const vy1 = Math.min(volume.sizeY - 1, Math.floor((maxY - EPS) * INV_VOXEL_SIZE));
  const vz1 = Math.min(volume.sizeZ - 1, Math.floor((maxZ - EPS) * INV_VOXEL_SIZE));
  if (vx0 > vx1 || vy0 > vy1 || vz0 > vz1) return false;

  const indirection = volume.indirection;
  const pool16 = volume.brickPool16;
  const bricksX = volume.bricksX;
  const bricksY = volume.bricksY;

  const bx0 = vx0 >>> BRICK_SHIFT;
  const by0 = vy0 >>> BRICK_SHIFT;
  const bz0 = vz0 >>> BRICK_SHIFT;
  const bx1 = vx1 >>> BRICK_SHIFT;
  const by1 = vy1 >>> BRICK_SHIFT;
  const bz1 = vz1 >>> BRICK_SHIFT;

  for (let by = by0; by <= by1; by++) {
    const ly0 = by === by0 ? vy0 & BRICK_MASK : 0;
    const ly1 = by === by1 ? vy1 & BRICK_MASK : 7;
    for (let bz = bz0; bz <= bz1; bz++) {
      const lz0 = bz === bz0 ? vz0 & BRICK_MASK : 0;
      const lz1 = bz === bz1 ? vz1 & BRICK_MASK : 7;
      const bRow = bricksX * (by + bricksY * bz);
      for (let bx = bx0; bx <= bx1; bx++) {
        const entry = indirection[bRow + bx];
        if (entry === CELL_EMPTY) continue;
        if (decodeCellKind(entry) === CELL_SOLID) {
          if (decodeCellValue(entry) !== AIR_MATERIAL_ID) return true;
          continue;
        }
        const base = decodeCellValue(entry) * BRICK_VOXEL_COUNT;
        const lx0 = bx === bx0 ? vx0 & BRICK_MASK : 0;
        const lx1 = bx === bx1 ? vx1 & BRICK_MASK : 7;
        for (let ly = ly0; ly <= ly1; ly++) {
          const yOff = base + (ly << 3);
          for (let lz = lz0; lz <= lz1; lz++) {
            const yzOff = yOff + (lz << 6);
            for (let lx = lx0; lx <= lx1; lx++) {
              if (pool16[yzOff + lx] !== AIR_MATERIAL_ID) {
                return true;
              }
            }
          }
        }
      }
    }
  }
  return false;
}

let sweepOutPos = 0;
let sweepOutBlocked = false;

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
): void {
  const startPos = axis === 0 ? cx : axis === 1 ? cy : cz;
  if (Math.abs(delta) < 1e-9) {
    sweepOutPos = startPos;
    sweepOutBlocked = false;
    return;
  }

  let c0 = cx;
  let c1 = cy;
  let c2 = cz;
  const hAxis = axis === 0 ? hx : axis === 1 ? hy : hz;
  const sign = delta > 0 ? 1 : -1;

  // Sub-step by at most half a voxel (0.05m) to prevent tunneling at high speed
  const maxStep = VOXEL_SIZE_METERS * 0.5;
  const steps = Math.max(1, Math.ceil(Math.abs(delta) / maxStep));
  const stepDelta = delta / steps;

  for (let s = 0; s < steps; s++) {
    const prev = axis === 0 ? c0 : axis === 1 ? c1 : c2;
    const candidate = prev + stepDelta;
    if (axis === 0) c0 = candidate;
    else if (axis === 1) c1 = candidate;
    else c2 = candidate;

    if (overlapsSolidVoxels(volume, c0 - hx, c1 - hy, c2 - hz, c0 + hx, c1 + hy, c2 + hz)) {
      // Snap tightly against the blocking voxel plane
      if (sign > 0) {
        const leadingVox = Math.floor((candidate + hAxis - EPS) * INV_VOXEL_SIZE);
        const snapped = leadingVox * VOXEL_SIZE_METERS - hAxis - EPS;
        sweepOutPos = Math.max(prev, snapped);
      } else {
        const leadingVox = Math.floor((candidate - hAxis + EPS) * INV_VOXEL_SIZE);
        const snapped = (leadingVox + 1) * VOXEL_SIZE_METERS + hAxis + EPS;
        sweepOutPos = Math.min(prev, snapped);
      }
      sweepOutBlocked = true;
      return;
    }
  }

  sweepOutPos = axis === 0 ? c0 : axis === 1 ? c1 : c2;
  sweepOutBlocked = false;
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
  sweepSingleAxis(volume, cx, cy, cz, hx, hy, hz, 1, dy);
  cy = sweepOutPos;
  let startedGrounded = false;
  let hitCeiling = false;

  if (sweepOutBlocked) {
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

  sweepSingleAxis(volume, cx, cy, cz, hx, hy, hz, 0, dx);
  const afterX = sweepOutPos;
  const baseBlockedX = sweepOutBlocked;
  sweepSingleAxis(volume, afterX, cy, cz, hx, hy, hz, 2, dz);
  const afterZ = sweepOutPos;
  const baseBlockedZ = sweepOutBlocked;

  let finalX = afterX;
  let finalY = cy;
  let finalZ = afterZ;
  let blockedX = baseBlockedX;
  let blockedZ = baseBlockedZ;
  let steppedHeightMeters = 0;

  // 3. Auto-step over <= maxStep rubble/stairs when grounded and horizontally blocked
  if (startedGrounded && maxStep > 0 && (blockedX || blockedZ)) {
    sweepSingleAxis(volume, cx, cy, cz, hx, hy, hz, 1, maxStep);
    const liftedY = sweepOutPos;
    if (liftedY > cy + 0.01) {
      sweepSingleAxis(volume, cx, liftedY, cz, hx, hy, hz, 0, dx);
      const stepXPos = sweepOutPos;
      const stepXBlocked = sweepOutBlocked;
      sweepSingleAxis(volume, stepXPos, liftedY, cz, hx, hy, hz, 2, dz);
      const stepZPos = sweepOutPos;
      const stepZBlocked = sweepOutBlocked;
      const baseHorizDist2 = (afterX - cx) ** 2 + (afterZ - cz) ** 2;
      const stepHorizDist2 = (stepXPos - cx) ** 2 + (stepZPos - cz) ** 2;

      const clearedBlockedAxis = (blockedX && !stepXBlocked) || (blockedZ && !stepZBlocked);
      if (
        stepHorizDist2 > baseHorizDist2 + 1e-9 ||
        (clearedBlockedAxis && stepHorizDist2 >= baseHorizDist2 - 1e-9)
      ) {
        // Settle back down onto the new step surface
        sweepSingleAxis(volume, stepXPos, liftedY, stepZPos, hx, hy, hz, 1, -(liftedY - cy));
        const downPos = sweepOutPos;
        const climbed = downPos - cy;
        if (climbed >= -1e-3 && climbed <= maxStep + 1e-3) {
          finalX = stepXPos;
          finalY = downPos;
          finalZ = stepZPos;
          blockedX = stepXBlocked;
          blockedZ = stepZBlocked;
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
    sweepSingleAxis(volume, finalX, finalY, finalZ, hx, hy, hz, 1, -(maxStep + 0.005));
    const drop = finalY - sweepOutPos;
    if (sweepOutBlocked && drop > 0 && drop <= maxStep + 1e-3) {
      finalY = sweepOutPos;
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
