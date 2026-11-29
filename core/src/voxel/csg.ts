import { AIR_MATERIAL_ID, BRICK_MASK, BRICK_SHIFT, BRICK_SIZE } from '../constants.ts';
import type { VoxelVolume } from './voxel-volume.ts';

/**
 * Fills an axis-aligned voxel box [minX..maxX, minY..maxY, minZ..maxZ] inclusive.
 * Interior 8x8x8 bricks completely covered by the box are set in O(1) via fillBrickUniform.
 */
export function fillBox(
  volume: VoxelVolume,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
  materialId: number,
): void {
  const x0 = Math.max(0, Math.min(minX, maxX) | 0);
  const y0 = Math.max(0, Math.min(minY, maxY) | 0);
  const z0 = Math.max(0, Math.min(minZ, maxZ) | 0);
  const x1 = Math.min(volume.sizeX - 1, Math.max(minX, maxX) | 0);
  const y1 = Math.min(volume.sizeY - 1, Math.max(minY, maxY) | 0);
  const z1 = Math.min(volume.sizeZ - 1, Math.max(minZ, maxZ) | 0);

  if (x0 > x1 || y0 > y1 || z0 > z1) return;

  const bx0 = x0 >>> BRICK_SHIFT;
  const by0 = y0 >>> BRICK_SHIFT;
  const bz0 = z0 >>> BRICK_SHIFT;
  const bx1 = x1 >>> BRICK_SHIFT;
  const by1 = y1 >>> BRICK_SHIFT;
  const bz1 = z1 >>> BRICK_SHIFT;

  for (let bz = bz0; bz <= bz1; bz++) {
    const bMinZ = bz * BRICK_SIZE;
    const bMaxZ = bMinZ + BRICK_MASK;
    const fullZ = z0 <= bMinZ && z1 >= bMaxZ;

    for (let by = by0; by <= by1; by++) {
      const bMinY = by * BRICK_SIZE;
      const bMaxY = bMinY + BRICK_MASK;
      const fullY = y0 <= bMinY && y1 >= bMaxY;

      for (let bx = bx0; bx <= bx1; bx++) {
        const bMinX = bx * BRICK_SIZE;
        const bMaxX = bMinX + BRICK_MASK;
        const fullX = x0 <= bMinX && x1 >= bMaxX;

        if (fullX && fullY && fullZ) {
          volume.fillBrickUniform(bx, by, bz, materialId);
        } else {
          const sx0 = Math.max(x0, bMinX);
          const sx1 = Math.min(x1, bMaxX);
          const sy0 = Math.max(y0, bMinY);
          const sy1 = Math.min(y1, bMaxY);
          const sz0 = Math.max(z0, bMinZ);
          const sz1 = Math.min(z1, bMaxZ);
          for (let z = sz0; z <= sz1; z++) {
            for (let y = sy0; y <= sy1; y++) {
              for (let x = sx0; x <= sx1; x++) {
                volume.setVoxel(x, y, z, materialId);
              }
            }
          }
        }
      }
    }
  }
}

export function subtractBox(
  volume: VoxelVolume,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): void {
  fillBox(volume, minX, minY, minZ, maxX, maxY, maxZ, AIR_MATERIAL_ID);
}

export interface HollowRoomOptions {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  wallThickness: number;
  outerWallMaterial: number;
  innerWallMaterial?: number;
  floorMaterial?: number;
  ceilingMaterial?: number;
}

/** Builds a room shell with optional inner plaster lining and distinct floor/ceiling materials. */
export function hollowRoom(volume: VoxelVolume, opts: HollowRoomOptions): void {
  const { minX, minY, minZ, maxX, maxY, maxZ, wallThickness, outerWallMaterial } = opts;
  const t = Math.max(1, wallThickness | 0);
  fillBox(volume, minX, minY, minZ, maxX, maxY, maxZ, outerWallMaterial);

  if (opts.innerWallMaterial !== undefined && t >= 2) {
    fillBox(
      volume,
      minX + t - 1,
      minY + t - 1,
      minZ + t - 1,
      maxX - t + 1,
      maxY - t + 1,
      maxZ - t + 1,
      opts.innerWallMaterial,
    );
  }

  if (opts.floorMaterial !== undefined) {
    fillBox(volume, minX + t, minY, minZ + t, maxX - t, minY + t - 1, maxZ - t, opts.floorMaterial);
  }

  if (opts.ceilingMaterial !== undefined) {
    fillBox(
      volume,
      minX + t,
      maxY - t + 1,
      minZ + t,
      maxX - t,
      maxY,
      maxZ - t,
      opts.ceilingMaterial,
    );
  }

  subtractBox(volume, minX + t, minY + t, minZ + t, maxX - t, maxY - t, maxZ - t);
}

export function fillSphere(
  volume: VoxelVolume,
  cx: number,
  cy: number,
  cz: number,
  radiusVoxels: number,
  materialId: number,
): number {
  const r2 = radiusVoxels * radiusVoxels;
  const x0 = Math.max(0, Math.floor(cx - radiusVoxels));
  const y0 = Math.max(0, Math.floor(cy - radiusVoxels));
  const z0 = Math.max(0, Math.floor(cz - radiusVoxels));
  const x1 = Math.min(volume.sizeX - 1, Math.ceil(cx + radiusVoxels));
  const y1 = Math.min(volume.sizeY - 1, Math.ceil(cy + radiusVoxels));
  const z1 = Math.min(volume.sizeZ - 1, Math.ceil(cz + radiusVoxels));

  let changed = 0;
  for (let z = z0; z <= z1; z++) {
    const dz = z + 0.5 - cz;
    for (let y = y0; y <= y1; y++) {
      const dy = y + 0.5 - cy;
      const dyz2 = dy * dy + dz * dz;
      if (dyz2 > r2) continue;
      for (let x = x0; x <= x1; x++) {
        const dx = x + 0.5 - cx;
        if (dx * dx + dyz2 <= r2) {
          if (volume.setVoxel(x, y, z, materialId)) {
            changed++;
          }
        }
      }
    }
  }
  return changed;
}

export function fillCylinderY(
  volume: VoxelVolume,
  cx: number,
  minY: number,
  maxY: number,
  cz: number,
  radiusVoxels: number,
  materialId: number,
): void {
  const r2 = radiusVoxels * radiusVoxels;
  const x0 = Math.max(0, Math.floor(cx - radiusVoxels));
  const z0 = Math.max(0, Math.floor(cz - radiusVoxels));
  const x1 = Math.min(volume.sizeX - 1, Math.ceil(cx + radiusVoxels));
  const z1 = Math.min(volume.sizeZ - 1, Math.ceil(cz + radiusVoxels));
  const y0 = Math.max(0, minY | 0);
  const y1 = Math.min(volume.sizeY - 1, maxY | 0);

  for (let z = z0; z <= z1; z++) {
    const dz = z + 0.5 - cz;
    for (let x = x0; x <= x1; x++) {
      const dx = x + 0.5 - cx;
      if (dx * dx + dz * dz <= r2) {
        for (let y = y0; y <= y1; y++) {
          volume.setVoxel(x, y, z, materialId);
        }
      }
    }
  }
}
