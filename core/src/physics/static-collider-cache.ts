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

export interface StaticColliderBodyLike {
  readonly rigidBody: RAPIER.RigidBody;
  readonly publicBody: {
    readonly worldAabb: readonly [number, number, number, number, number, number];
  };
}

const BRICK_METERS = BRICK_SIZE * VOXEL_SIZE_METERS; // 0.8m
const INV_BRICK_METERS = 1 / BRICK_METERS;

const BRICK_STATE_UNKNOWN = 0;
const BRICK_STATE_BUILT = 1;

export class StaticColliderCache {
  private readonly staticBrickColliders = new Map<number, number[]>();
  private readonly brickOccupancyScratch = new Uint8Array(BRICK_VOXEL_COUNT);
  private brickState: Uint8Array | null = null;
  private solidBrickDesc: RAPIER.ColliderDesc | null = null;
  evictDirty = false;
  private evictionKeepBitset: Uint32Array | null = null;

  private ensureBrickState(brickCount: number): Uint8Array {
    if (!this.brickState || this.brickState.length !== brickCount) {
      this.brickState = new Uint8Array(brickCount);
      for (const bIdx of this.staticBrickColliders.keys()) {
        if (bIdx >= 0 && bIdx < brickCount) {
          this.brickState[bIdx] = BRICK_STATE_BUILT;
        }
      }
    }
    return this.brickState;
  }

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
    if (this.brickState) this.brickState.fill(BRICK_STATE_UNKNOWN);
    for (const [bIdx, handles] of entries) {
      this.staticBrickColliders.set(bIdx, [...handles]);
      if (this.brickState && bIdx >= 0 && bIdx < this.brickState.length) {
        this.brickState[bIdx] = BRICK_STATE_BUILT;
      }
    }
    this.evictDirty = true;
  }

  clear(): void {
    this.staticBrickColliders.clear();
    if (this.brickState) this.brickState.fill(BRICK_STATE_UNKNOWN);
    this.evictionKeepBitset = null;
    this.evictDirty = false;
  }

  /**
   * Generates static Rapier cuboids ONLY for surface-exposed non-empty 8^3 world bricks near
   * occupied bricks of awake DynamicVoxelBodies.
   */
  syncOnDemand(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    fixedAnchorBody: RAPIER.RigidBody,
    bodies: Iterable<StaticColliderBodyLike>,
  ): void {
    const indirection = staticVolume.indirection;
    const bricksX = staticVolume.bricksX;
    const bricksY = staticVolume.bricksY;
    const bricksZ = staticVolume.bricksZ;
    let state: Uint8Array | null = null;

    for (const rec of bodies) {
      if (rec.rigidBody.isSleeping()) continue;
      state ??= this.ensureBrickState(indirection.length);
      const bAabb = rec.publicBody.worldAabb;
      const pad = 0.8;
      const bx0 = Math.max(0, Math.floor((bAabb[0] - pad) * INV_BRICK_METERS));
      const by0 = Math.max(0, Math.floor((bAabb[1] - pad) * INV_BRICK_METERS));
      const bz0 = Math.max(0, Math.floor((bAabb[2] - pad) * INV_BRICK_METERS));
      const bx1 = Math.min(bricksX - 1, Math.floor((bAabb[3] + pad) * INV_BRICK_METERS));
      const by1 = Math.min(bricksY - 1, Math.floor((bAabb[4] + pad) * INV_BRICK_METERS));
      const bz1 = Math.min(bricksZ - 1, Math.floor((bAabb[5] + pad) * INV_BRICK_METERS));

      for (let bz = bz0; bz <= bz1; bz++) {
        for (let by = by0; by <= by1; by++) {
          const rowBase = bricksX * (by + bricksY * bz);
          for (let bx = bx0; bx <= bx1; bx++) {
            const bIdx = rowBase + bx;
            if (state[bIdx] !== BRICK_STATE_UNKNOWN) continue;
            const entry = indirection[bIdx];
            if (entry === CELL_EMPTY) continue;

            this.buildBrickCollider(
              staticVolume,
              physicsWorld,
              fixedAnchorBody,
              bx,
              by,
              bz,
              bIdx,
              state,
            );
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
    state: Uint8Array,
  ): void {
    const entry = staticVolume.indirection[bIdx];
    if (entry === CELL_EMPTY) return;

    const ox = bx * BRICK_METERS;
    const oy = by * BRICK_METERS;
    const oz = bz * BRICK_METERS;
    const kind = decodeCellKind(entry);

    if (kind === CELL_SOLID) {
      const half = BRICK_METERS * 0.5;
      let desc = this.solidBrickDesc;
      if (!desc) {
        desc = RAPIER.ColliderDesc.cuboid(half, half, half).setFriction(0.8).setRestitution(0.1);
        this.solidBrickDesc = desc;
      }
      desc.setTranslation(ox + half, oy + half, oz + half);
      const col = physicsWorld.createCollider(desc, fixedAnchorBody);
      this.staticBrickColliders.set(bIdx, [col.handle]);
      state[bIdx] = BRICK_STATE_BUILT;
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
    state[bIdx] = BRICK_STATE_BUILT;
  }

  evictFar(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    bodies: Iterable<StaticColliderBodyLike>,
  ): void {
    const brickCount = staticVolume.indirection.length;
    const neededWords = (brickCount + 31) >>> 5;
    if (!this.evictionKeepBitset || this.evictionKeepBitset.length < neededWords) {
      this.evictionKeepBitset = new Uint32Array(neededWords);
    }
    const keepBits = this.evictionKeepBitset;
    keepBits.fill(0);

    const bricksX = staticVolume.bricksX;
    const bricksY = staticVolume.bricksY;
    const bricksZ = staticVolume.bricksZ;
    const maxBx = bricksX - 1;
    const maxBy = bricksY - 1;
    const maxBz = bricksZ - 1;
    const pad = 2.4;

    for (const rec of bodies) {
      const [minX, minY, minZ, maxX, maxY, maxZ] = rec.publicBody.worldAabb;
      const bx0 = Math.max(0, Math.floor((minX - pad) * INV_BRICK_METERS));
      const by0 = Math.max(0, Math.floor((minY - pad) * INV_BRICK_METERS));
      const bz0 = Math.max(0, Math.floor((minZ - pad) * INV_BRICK_METERS));
      const bx1 = Math.min(maxBx, Math.floor((maxX + pad) * INV_BRICK_METERS));
      const by1 = Math.min(maxBy, Math.floor((maxY + pad) * INV_BRICK_METERS));
      const bz1 = Math.min(maxBz, Math.floor((maxZ + pad) * INV_BRICK_METERS));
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
      if (this.brickState) this.brickState[bIdx] = BRICK_STATE_UNKNOWN;
    }
  }

  invalidateBrickIndices(
    _staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    bodies: Iterable<StaticColliderBodyLike>,
    brickIndices: Iterable<number>,
    boundsVoxel: [number, number, number, number, number, number],
  ): void {
    const state = this.brickState;
    if (this.staticBrickColliders.size > 0) {
      for (const bIdx of brickIndices) {
        const handles = this.staticBrickColliders.get(bIdx);
        if (handles) {
          for (const h of handles) {
            const col = physicsWorld.getCollider(h);
            if (col) physicsWorld.removeCollider(col, false);
          }
          this.staticBrickColliders.delete(bIdx);
          if (state) state[bIdx] = BRICK_STATE_UNKNOWN;
        }
      }
    }
    this.wakeBodiesNearBounds(bodies, boundsVoxel);
  }

  invalidateForPieces(
    staticVolume: VoxelVolume,
    physicsWorld: RAPIER.World,
    bodies: Iterable<StaticColliderBodyLike>,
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
    bodies: Iterable<StaticColliderBodyLike>,
    boundsVoxel: [number, number, number, number, number, number],
  ): void {
    if (this.staticBrickColliders.size > 0) {
      const state = this.brickState;
      const bricksX = staticVolume.bricksX;
      const bricksY = staticVolume.bricksY;
      const bricksZ = staticVolume.bricksZ;
      const bx0 = Math.max(0, boundsVoxel[0] >> 3);
      const by0 = Math.max(0, boundsVoxel[1] >> 3);
      const bz0 = Math.max(0, boundsVoxel[2] >> 3);
      const bx1 = Math.min(bricksX - 1, boundsVoxel[3] >> 3);
      const by1 = Math.min(bricksY - 1, boundsVoxel[4] >> 3);
      const bz1 = Math.min(bricksZ - 1, boundsVoxel[5] >> 3);

      for (let bz = bz0; bz <= bz1; bz++) {
        for (let by = by0; by <= by1; by++) {
          const rowBase = bricksX * (by + bricksY * bz);
          for (let bx = bx0; bx <= bx1; bx++) {
            const bIdx = rowBase + bx;
            const handles = this.staticBrickColliders.get(bIdx);
            if (handles) {
              for (const h of handles) {
                const col = physicsWorld.getCollider(h);
                if (col) physicsWorld.removeCollider(col, false);
              }
              this.staticBrickColliders.delete(bIdx);
              if (state) state[bIdx] = BRICK_STATE_UNKNOWN;
            }
          }
        }
      }
    }

    this.wakeBodiesNearBounds(bodies, boundsVoxel);
  }

  private wakeBodiesNearBounds(
    bodies: Iterable<StaticColliderBodyLike>,
    boundsVoxel: [number, number, number, number, number, number],
  ): void {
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
