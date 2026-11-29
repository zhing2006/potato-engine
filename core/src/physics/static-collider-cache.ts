import RAPIER from '@dimforge/rapier3d-simd-compat';
import {
  AIR_MATERIAL_ID,
  BRICK_SIZE,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import type { MicroDebrisPiece } from '../destruction/connectivity.ts';
import { mergeBrickOccupancyCuboids } from '../voxel/cuboid-merger.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import type { InternalBodyRecord } from './physics-types.ts';

export class StaticColliderCache {
  private readonly staticBrickColliders = new Map<number, number[]>();
  private readonly brickOccupancyScratch = new Uint8Array(BRICK_VOXEL_COUNT);
  evictDirty = false;
  private evictionKeepBitset: Uint32Array | null = null;

  get size(): number {
    return this.staticBrickColliders.size;
  }

  exportEntries(): Array<[number, number[]]> {
    const entries: Array<[number, number[]]> = [];
    for (const [bIdx, handles] of this.staticBrickColliders) {
      entries.push([bIdx, [...handles]]);
    }
    return entries;
  }

  restoreEntries(entries: ReadonlyArray<[number, number[]]>): void {
    this.staticBrickColliders.clear();
    for (const [bIdx, handles] of entries) {
      this.staticBrickColliders.set(bIdx, [...handles]);
    }
    this.evictDirty = true;
  }

  clear(): void {
    this.staticBrickColliders.clear();
    this.evictionKeepBitset = null;
    this.evictDirty = false;
  }

  /**
   * Generates static Rapier cuboids ONLY for non-empty 8^3 world bricks near awake DynamicVoxelBodies.
   */
  syncOnDemand(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    fixedAnchorBody: RAPIER.RigidBody,
    bodies: Iterable<InternalBodyRecord>,
  ): void {
    const brickMeters = BRICK_SIZE * VOXEL_SIZE_METERS; // 0.8m
    for (const rec of bodies) {
      if (rec.rigidBody.isSleeping()) continue;
      const [minX, minY, minZ, maxX, maxY, maxZ] = rec.publicBody.worldAabb;
      const pad = 0.8;
      const bx0 = Math.max(0, Math.floor((minX - pad) / brickMeters));
      const by0 = Math.max(0, Math.floor((minY - pad) / brickMeters));
      const bz0 = Math.max(0, Math.floor((minZ - pad) / brickMeters));
      const bx1 = Math.min(staticVolume.bricksX - 1, Math.floor((maxX + pad) / brickMeters));
      const by1 = Math.min(staticVolume.bricksY - 1, Math.floor((maxY + pad) / brickMeters));
      const bz1 = Math.min(staticVolume.bricksZ - 1, Math.floor((maxZ + pad) / brickMeters));

      for (let bz = bz0; bz <= bz1; bz++) {
        for (let by = by0; by <= by1; by++) {
          for (let bx = bx0; bx <= bx1; bx++) {
            if (!staticVolume.isBrickNonEmpty(bx, by, bz)) continue;
            const bIdx = staticVolume.brickIndex(bx, by, bz);
            if (this.staticBrickColliders.has(bIdx)) continue;
            this.buildBrickCollider(staticVolume, physicsWorld, fixedAnchorBody, bx, by, bz, bIdx);
          }
        }
      }
    }
  }

  private buildBrickCollider(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    fixedAnchorBody: RAPIER.RigidBody,
    bx: number,
    by: number,
    bz: number,
    bIdx: number,
  ): void {
    const entry = staticVolume.indirection[bIdx];
    if (entry === CELL_EMPTY) return;

    const brickMeters = BRICK_SIZE * VOXEL_SIZE_METERS;
    const ox = bx * brickMeters;
    const oy = by * brickMeters;
    const oz = bz * brickMeters;
    const kind = decodeCellKind(entry);

    if (kind === CELL_SOLID) {
      const half = brickMeters * 0.5;
      const desc = RAPIER.ColliderDesc.cuboid(half, half, half)
        .setTranslation(ox + half, oy + half, oz + half)
        .setFriction(0.8)
        .setRestitution(0.1);
      const col = physicsWorld.createCollider(desc, fixedAnchorBody);
      this.staticBrickColliders.set(bIdx, [col.handle]);
      return;
    }

    const slot = decodeCellValue(entry);
    const base = slot * BRICK_VOXEL_COUNT;
    const pool16 = staticVolume.brickPool16;
    const occ = this.brickOccupancyScratch;
    for (let i = 0; i < BRICK_VOXEL_COUNT; i++) {
      occ[i] = pool16[base + i] !== AIR_MATERIAL_ID ? 1 : 0;
    }

    const cuboids = mergeBrickOccupancyCuboids(occ);
    const handles: number[] = [];
    for (const c of cuboids) {
      const desc = RAPIER.ColliderDesc.cuboid(c.halfX, c.halfY, c.halfZ)
        .setTranslation(ox + c.centerX, oy + c.centerY, oz + c.centerZ)
        .setFriction(0.8)
        .setRestitution(0.1);
      const col = physicsWorld.createCollider(desc, fixedAnchorBody);
      handles.push(col.handle);
    }
    this.staticBrickColliders.set(bIdx, handles);
  }

  evictFar(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    bodies: Iterable<InternalBodyRecord>,
  ): void {
    const brickCount = staticVolume.indirection.length;
    const neededWords = (brickCount + 31) >>> 5;
    if (!this.evictionKeepBitset || this.evictionKeepBitset.length < neededWords) {
      this.evictionKeepBitset = new Uint32Array(neededWords);
    }
    const keepBits = this.evictionKeepBitset;
    keepBits.fill(0);

    const brickMeters = BRICK_SIZE * VOXEL_SIZE_METERS;
    const invBrickMeters = 1 / brickMeters;
    const bricksX = staticVolume.bricksX;
    const bricksY = staticVolume.bricksY;
    const bricksZ = staticVolume.bricksZ;
    const maxBx = bricksX - 1;
    const maxBy = bricksY - 1;
    const maxBz = bricksZ - 1;
    const pad = 2.4;

    for (const rec of bodies) {
      const [minX, minY, minZ, maxX, maxY, maxZ] = rec.publicBody.worldAabb;
      const bx0 = Math.max(0, Math.floor((minX - pad) * invBrickMeters));
      const by0 = Math.max(0, Math.floor((minY - pad) * invBrickMeters));
      const bz0 = Math.max(0, Math.floor((minZ - pad) * invBrickMeters));
      const bx1 = Math.min(maxBx, Math.floor((maxX + pad) * invBrickMeters));
      const by1 = Math.min(maxBy, Math.floor((maxY + pad) * invBrickMeters));
      const bz1 = Math.min(maxBz, Math.floor((maxZ + pad) * invBrickMeters));
      if (bx0 > bx1 || by0 > by1 || bz0 > bz1) continue;

      for (let bz = bz0; bz <= bz1; bz++) {
        const zBase = bz * bricksY;
        for (let by = by0; by <= by1; by++) {
          let bIdx = bx0 + bricksX * (by + zBase);
          for (let bx = bx0; bx <= bx1; bx++, bIdx++) {
            keepBits[bIdx >>> 5] |= 1 << (bIdx & 31);
          }
        }
      }
    }

    for (const [bIdx, handles] of this.staticBrickColliders) {
      if ((keepBits[bIdx >>> 5] & (1 << (bIdx & 31))) !== 0) continue;
      for (const h of handles) {
        const col = physicsWorld.getCollider(h);
        if (col) physicsWorld.removeCollider(col, false);
      }
      this.staticBrickColliders.delete(bIdx);
    }
  }

  invalidateForPieces(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    bodies: Iterable<InternalBodyRecord>,
    pieces: readonly MicroDebrisPiece[],
  ): void {
    let mMinX = Number.POSITIVE_INFINITY;
    let mMinY = Number.POSITIVE_INFINITY;
    let mMinZ = Number.POSITIVE_INFINITY;
    let mMaxX = Number.NEGATIVE_INFINITY;
    let mMaxY = Number.NEGATIVE_INFINITY;
    let mMaxZ = Number.NEGATIVE_INFINITY;
    for (const piece of pieces) {
      if (piece.voxelX < mMinX) mMinX = piece.voxelX;
      if (piece.voxelY < mMinY) mMinY = piece.voxelY;
      if (piece.voxelZ < mMinZ) mMinZ = piece.voxelZ;
      if (piece.voxelX > mMaxX) mMaxX = piece.voxelX;
      if (piece.voxelY > mMaxY) mMaxY = piece.voxelY;
      if (piece.voxelZ > mMaxZ) mMaxZ = piece.voxelZ;
    }
    if (Number.isFinite(mMinX)) {
      this.invalidateInBounds(staticVolume, physicsWorld, bodies, [
        mMinX,
        mMinY,
        mMinZ,
        mMaxX,
        mMaxY,
        mMaxZ,
      ]);
    }
  }

  invalidateInBounds(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    bodies: Iterable<InternalBodyRecord>,
    boundsVoxel: [number, number, number, number, number, number],
  ): void {
    const bx0 = Math.max(0, boundsVoxel[0] >> 3);
    const by0 = Math.max(0, boundsVoxel[1] >> 3);
    const bz0 = Math.max(0, boundsVoxel[2] >> 3);
    const bx1 = Math.min(staticVolume.bricksX - 1, boundsVoxel[3] >> 3);
    const by1 = Math.min(staticVolume.bricksY - 1, boundsVoxel[4] >> 3);
    const bz1 = Math.min(staticVolume.bricksZ - 1, boundsVoxel[5] >> 3);

    for (let bz = bz0; bz <= bz1; bz++) {
      for (let by = by0; by <= by1; by++) {
        for (let bx = bx0; bx <= bx1; bx++) {
          const bIdx = staticVolume.brickIndex(bx, by, bz);
          const handles = this.staticBrickColliders.get(bIdx);
          if (handles) {
            for (const h of handles) {
              const col = physicsWorld.getCollider(h);
              if (col) physicsWorld.removeCollider(col, false);
            }
            this.staticBrickColliders.delete(bIdx);
          }
        }
      }
    }

    // Wake up resting dynamic bodies within 1.0m of the modified region so unsupported objects drop immediately
    const wakePad = 1.0;
    const wMinX = boundsVoxel[0] * VOXEL_SIZE_METERS - wakePad;
    const wMinY = boundsVoxel[1] * VOXEL_SIZE_METERS - wakePad;
    const wMinZ = boundsVoxel[2] * VOXEL_SIZE_METERS - wakePad;
    const wMaxX = (boundsVoxel[3] + 1) * VOXEL_SIZE_METERS + wakePad;
    const wMaxY = (boundsVoxel[4] + 1) * VOXEL_SIZE_METERS + wakePad;
    const wMaxZ = (boundsVoxel[5] + 1) * VOXEL_SIZE_METERS + wakePad;
    for (const rec of bodies) {
      const [bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ] = rec.publicBody.worldAabb;
      if (
        bMaxX < wMinX ||
        bMinX > wMaxX ||
        bMaxY < wMinY ||
        bMinY > wMaxY ||
        bMaxZ < wMinZ ||
        bMinZ > wMaxZ
      ) {
        continue;
      }
      rec.rigidBody.wakeUp();
    }
  }
}
