import RAPIER from '@dimforge/rapier3d-simd-compat';
import { FIXED_TIMESTEP_SEC, VOXEL_SIZE_METERS } from '../constants.ts';
import type { DetachedIslandVolume } from '../destruction/connectivity.ts';
import { type CarveSphereOptions, carveDestructionSphere } from '../destruction/destruction.ts';
import { MaterialRegistry } from '../materials/material-registry.ts';
import {
  type PenetrationRaycastResult,
  type PenetrationSegment,
  raycastPenetration,
  raycastVolume,
} from '../raycast/dda.ts';
import type { AABBBox, SweptMoveOptions, SweptMoveResult } from '../raycast/sweep-collision.ts';
import { mergeSolidCuboids } from '../voxel/cuboid-merger.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import {
  bodyLocalToWorld,
  computeBodyWorldAabb,
  computeDominantAlbedo,
  rayReachesAabb,
  rotateByQuat,
  traceLightVisibility,
  worldToBodyLocal,
} from './body-math.ts';
import { moveCharacterInWorld, overlapsSolidWithBodyList } from './character-mover.ts';
import {
  removeMatchingDebrisParticles,
  spawnDebrisFromSamples,
  stepDebrisParticles,
} from './debris-system.ts';
import type {
  DebrisParticle,
  DynamicVoxelBody,
  InternalBodyRecord,
  LightVisibility,
  SimulationEvent,
  SimulationWorldOptions,
  WorldRaycastHit,
  WorldStateSnapshot,
} from './physics-types.ts';
import { StaticColliderCache } from './static-collider-cache.ts';
import { restoreSimulationSnapshot, takeSimulationSnapshot } from './world-snapshot.ts';

export { bodyLocalToWorld, traceLightVisibility, worldToBodyLocal } from './body-math.ts';
export type {
  DebrisParticle,
  DynamicBodySnapshot,
  DynamicVoxelBody,
  LightVisibility,
  SimulationEvent,
  SimulationWorldOptions,
  WorldRaycastHit,
  WorldStateSnapshot,
} from './physics-types.ts';

let rapierInitPromise: Promise<void> | null = null;

/** Initializes Rapier SIMD WASM module once per process/worker. */
export function initPhysicsEngine(): Promise<void> {
  if (!rapierInitPromise) {
    rapierInitPromise = RAPIER.init();
  }
  return rapierInitPromise;
}

export class SimulationWorld {
  readonly staticVolume: VoxelVolume;
  readonly materials: MaterialRegistry;
  physicsWorld: RAPIER.World;

  private readonly bodies = new Map<number, InternalBodyRecord>();
  private dynamicBodiesCache: DynamicVoxelBody[] | null = null;
  private readonly staticColliders = new StaticColliderCache();
  private readonly restoreTouchedBricks = new Set<number>();
  private readonly boundOverlapsSolid: (
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ) => boolean;
  private fixedAnchorBody: RAPIER.RigidBody;

  readonly debrisParticles: DebrisParticle[] = [];
  private readonly maxDebrisParticles: number;

  private nextEntityId = 1;
  private nextMeshRevision = 1;
  private currentTick = 0;
  private accumulatorSec = 0;
  private interpolationAlpha = 0;
  private readonly pendingEvents: SimulationEvent[] = [];

  constructor(options: SimulationWorldOptions) {
    this.staticVolume = options.staticVolume;
    this.materials = options.materials ?? new MaterialRegistry(true);
    this.maxDebrisParticles = options.maxDebrisParticles ?? 512;

    this.physicsWorld = new RAPIER.World({ x: 0, y: options.gravityY ?? -9.81, z: 0 });
    this.physicsWorld.integrationParameters.dt = FIXED_TIMESTEP_SEC;

    this.fixedAnchorBody = this.physicsWorld.createRigidBody(RAPIER.RigidBodyDesc.fixed());
    this.boundOverlapsSolid = (minX, minY, minZ, maxX, maxY, maxZ) =>
      this.overlapsSolid(minX, minY, minZ, maxX, maxY, maxZ);
  }

  get tick(): number {
    return this.currentTick;
  }

  get alpha(): number {
    return this.interpolationAlpha;
  }

  /**
   * Sets the sub-tick render interpolation factor [0..1] when the caller drives `stepFixed()`
   * directly with its own fixed-timestep accumulator instead of calling `update()`.
   */
  setInterpolationAlpha(alpha: number): void {
    this.interpolationAlpha = Math.max(0, Math.min(1, alpha));
  }

  private getDynamicBodiesView(): readonly DynamicVoxelBody[] {
    if (!this.dynamicBodiesCache) {
      this.dynamicBodiesCache = Array.from(this.bodies.values(), (r) => r.publicBody);
    }
    return this.dynamicBodiesCache;
  }

  getDynamicBodies(): DynamicVoxelBody[] {
    return this.getDynamicBodiesView().slice();
  }

  getDynamicBody(entityId: number): DynamicVoxelBody | undefined {
    return this.bodies.get(entityId)?.publicBody;
  }

  consumeEvents(): SimulationEvent[] {
    if (this.pendingEvents.length === 0) return [];
    return this.pendingEvents.splice(0, this.pendingEvents.length);
  }

  /**
   * Advances simulation using a fixed 60 Hz accumulator for frame-rate independence.
   * Returns number of fixed ticks executed.
   */
  update(frameDeltaSec: number, maxSubSteps = 4): number {
    const clamped = Math.min(0.25, Math.max(0, frameDeltaSec));
    this.accumulatorSec += clamped;
    let steps = 0;
    while (this.accumulatorSec >= FIXED_TIMESTEP_SEC && steps < maxSubSteps) {
      this.stepFixed();
      this.accumulatorSec -= FIXED_TIMESTEP_SEC;
      steps++;
    }
    // Drop excess backlog when hitting the catch-up cap so low-FPS periods never cause fast-forward bursts later
    if (steps >= maxSubSteps && this.accumulatorSec >= FIXED_TIMESTEP_SEC) {
      this.accumulatorSec = 0;
    }
    this.interpolationAlpha = Math.min(1, this.accumulatorSec / FIXED_TIMESTEP_SEC);
    return steps;
  }

  /** Executes exactly one deterministic 60 Hz simulation step (ideal for server & unit tests). */
  stepFixed(): void {
    for (const rec of this.bodies.values()) {
      const b = rec.publicBody;
      b.prevPosition[0] = b.position[0];
      b.prevPosition[1] = b.position[1];
      b.prevPosition[2] = b.position[2];
      b.prevRotation[0] = b.rotation[0];
      b.prevRotation[1] = b.rotation[1];
      b.prevRotation[2] = b.rotation[2];
      b.prevRotation[3] = b.rotation[3];
    }

    this.staticColliders.syncOnDemand(
      this.staticVolume,
      this.physicsWorld,
      this.fixedAnchorBody,
      this.bodies.values(),
    );
    this.physicsWorld.step();
    this.currentTick++;

    for (const rec of this.bodies.values()) {
      const b = rec.publicBody;
      const wasSleeping = b.sleeping;
      const nowSleeping = rec.rigidBody.isSleeping();
      b.sleeping = nowSleeping;
      if (wasSleeping && nowSleeping) {
        continue;
      }
      const pos = rec.rigidBody.translation();
      const rot = rec.rigidBody.rotation();
      b.position[0] = pos.x;
      b.position[1] = pos.y;
      b.position[2] = pos.z;
      b.rotation[0] = rot.x;
      b.rotation[1] = rot.y;
      b.rotation[2] = rot.z;
      b.rotation[3] = rot.w;
      if (!nowSleeping) this.staticColliders.evictDirty = true;
      b.worldAabb = computeBodyWorldAabb(b);
    }

    if (
      this.staticColliders.evictDirty &&
      this.currentTick % 60 === 0 &&
      this.staticColliders.size > 256
    ) {
      this.staticColliders.evictFar(this.staticVolume, this.physicsWorld, this.bodies.values());
      this.staticColliders.evictDirty = false;
    }

    stepDebrisParticles(this.debrisParticles, this.staticVolume, FIXED_TIMESTEP_SEC);
  }

  /** Spawns an independent dynamic voxel rigid body from a VoxelVolume. */
  spawnDynamicVolume(
    volume: VoxelVolume,
    worldPosMeters: [number, number, number],
    worldQuat: [number, number, number, number] = [0, 0, 0, 1],
    initialLinVel: [number, number, number] = [0, 0, 0],
    initialAngVel: [number, number, number] = [0, 0, 0],
  ): DynamicVoxelBody | null {
    const cuboids = mergeSolidCuboids(volume, this.materials, 1);
    if (cuboids.length === 0) return null;

    const entityId = this.nextEntityId++;
    const rbDesc = RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(worldPosMeters[0], worldPosMeters[1], worldPosMeters[2])
      .setRotation({ x: worldQuat[0], y: worldQuat[1], z: worldQuat[2], w: worldQuat[3] })
      .setLinvel(initialLinVel[0], initialLinVel[1], initialLinVel[2])
      .setAngvel({ x: initialAngVel[0], y: initialAngVel[1], z: initialAngVel[2] })
      .setLinearDamping(0.15)
      .setAngularDamping(0.25)
      .setCanSleep(true);

    const rigidBody = this.physicsWorld.createRigidBody(rbDesc);
    const colliderHandles: number[] = [];

    for (const c of cuboids) {
      const colDesc = RAPIER.ColliderDesc.cuboid(c.halfX, c.halfY, c.halfZ)
        .setTranslation(c.centerX, c.centerY, c.centerZ)
        .setMass(Math.max(0.05, c.massKg))
        .setFriction(0.75)
        .setRestitution(0.12);
      const col = this.physicsWorld.createCollider(colDesc, rigidBody);
      colliderHandles.push(col.handle);
    }

    const publicBody: DynamicVoxelBody = {
      entityId,
      volume,
      position: [...worldPosMeters],
      rotation: [...worldQuat],
      prevPosition: [...worldPosMeters],
      prevRotation: [...worldQuat],
      dominantAlbedo: computeDominantAlbedo(volume, this.materials),
      meshRevision: 1,
      sleeping: false,
      worldAabb: [0, 0, 0, 0, 0, 0],
    };
    publicBody.worldAabb = computeBodyWorldAabb(publicBody);

    this.bodies.set(entityId, {
      publicBody,
      rigidBody,
      colliderHandles,
    });
    this.dynamicBodiesCache = null;
    this.staticColliders.evictDirty = true;

    this.pendingEvents.push({
      type: 'body_spawned',
      tick: this.currentTick,
      entityId,
      position: [...worldPosMeters],
      rotation: [...worldQuat],
      sizeVoxels: [volume.sizeX, volume.sizeY, volume.sizeZ],
    });

    return publicBody;
  }

  /**
   * Light ray across the static world and all dynamic bodies: stops only at opaque voxels and is tinted by the
   * see-through ones it crosses (see `traceLightVisibility`). Use `raycastAll` for physical rays such as bullets,
   * which glass does stop.
   */
  traceLight(
    originX: number,
    originY: number,
    originZ: number,
    dirX: number,
    dirY: number,
    dirZ: number,
    maxDistanceMeters = 512,
  ): LightVisibility {
    const len = Math.hypot(dirX, dirY, dirZ);
    if (len < 1e-9) return { blocked: false, transmittance: [1, 1, 1] };
    return traceLightVisibility(
      this.staticVolume,
      this.getDynamicBodiesView(),
      this.materials.getTransmissionLut(),
      originX,
      originY,
      originZ,
      dirX / len,
      dirY / len,
      dirZ / len,
      maxDistanceMeters,
    );
  }

  /**
   * Traces a penetrating bullet ray through both static voxel geometry and dynamic rigid voxel bodies
   * in strict distance order, returning every solid segment traversed with exact entry/exit points,
   * thickness, and remaining energy ratios.
   */
  raycastPenetration(
    originX: number,
    originY: number,
    originZ: number,
    dirX: number,
    dirY: number,
    dirZ: number,
    initialEnergy: number,
    maxDistanceMeters = 256,
  ): PenetrationRaycastResult {
    const staticRes = raycastPenetration(
      this.staticVolume,
      this.materials,
      originX,
      originY,
      originZ,
      dirX,
      dirY,
      dirZ,
      initialEnergy,
      maxDistanceMeters,
    );
    for (const seg of staticRes.segments) {
      seg.entityId = 0;
    }
    if (this.bodies.size === 0 || initialEnergy <= 0) {
      return staticRes;
    }

    const len = Math.hypot(dirX, dirY, dirZ);
    if (len < 1e-9) return staticRes;
    const ndx = dirX / len;
    const ndy = dirY / len;
    const ndz = dirZ / len;

    const maxDynamicDist = staticRes.stopped
      ? Math.hypot(
          staticRes.stopPointMeters[0] - originX,
          staticRes.stopPointMeters[1] - originY,
          staticRes.stopPointMeters[2] - originZ,
        )
      : maxDistanceMeters;

    const dynSegments: PenetrationSegment[] = [];
    for (const { publicBody } of this.bodies.values()) {
      if (
        !rayReachesAabb(
          originX,
          originY,
          originZ,
          ndx,
          ndy,
          ndz,
          maxDynamicDist,
          publicBody.worldAabb,
        )
      ) {
        continue;
      }

      const rot = publicBody.rotation;
      const qx = rot[0];
      const qy = rot[1];
      const qz = rot[2];
      const qw = rot[3];
      const iqx = -qx;
      const iqy = -qy;
      const iqz = -qz;

      const pos = publicBody.position;
      const dx0 = originX - pos[0];
      const dy0 = originY - pos[1];
      const dz0 = originZ - pos[2];
      const tx0 = 2 * (iqy * dz0 - iqz * dy0);
      const ty0 = 2 * (iqz * dx0 - iqx * dz0);
      const tz0 = 2 * (iqx * dy0 - iqy * dx0);
      const lx = dx0 + qw * tx0 + (iqy * tz0 - iqz * ty0);
      const ly = dy0 + qw * ty0 + (iqz * tx0 - iqx * tz0);
      const lz = dz0 + qw * tz0 + (iqx * ty0 - iqy * tx0);

      const tx1 = 2 * (iqy * ndz - iqz * ndy);
      const ty1 = 2 * (iqz * ndx - iqx * ndz);
      const tz1 = 2 * (iqx * ndy - iqy * ndx);
      const ldx = ndx + qw * tx1 + (iqy * tz1 - iqz * ty1);
      const ldy = ndy + qw * ty1 + (iqz * tx1 - iqx * tz1);
      const ldz = ndz + qw * tz1 + (iqx * ty1 - iqy * tx1);

      const dynRes = raycastPenetration(
        publicBody.volume,
        this.materials,
        lx,
        ly,
        lz,
        ldx,
        ldy,
        ldz,
        initialEnergy,
        maxDynamicDist,
      );
      for (const seg of dynRes.segments) {
        const [wnx, wny, wnz] = rotateByQuat(
          seg.entryNormal[0],
          seg.entryNormal[1],
          seg.entryNormal[2],
          qx,
          qy,
          qz,
          qw,
        );
        const exitDist = seg.entryDistanceMeters + seg.thicknessMeters;
        dynSegments.push({
          ...seg,
          entityId: publicBody.entityId,
          entryNormal: [wnx, wny, wnz],
          entryPointMeters: [
            originX + ndx * seg.entryDistanceMeters,
            originY + ndy * seg.entryDistanceMeters,
            originZ + ndz * seg.entryDistanceMeters,
          ],
          exitPointMeters: [
            originX + ndx * exitDist,
            originY + ndy * exitDist,
            originZ + ndz * exitDist,
          ],
        });
      }
    }

    if (dynSegments.length === 0) {
      return staticRes;
    }

    // Merge static and dynamic segments in strict distance order and recompute cumulative energy decay
    const merged = [...staticRes.segments, ...dynSegments].sort(
      (a, b) => a.entryDistanceMeters - b.entryDistanceMeters,
    );
    const decayLut = this.materials.getCpuTables().penetrationDecay;
    let energy = initialEnergy;
    const outSegments: PenetrationSegment[] = [];

    for (const seg of merged) {
      const entryRatio = Math.max(0, Math.min(1, energy / initialEnergy));
      const decayPerVoxel =
        seg.materialId < decayLut.length
          ? decayLut[seg.materialId]
          : (this.materials.get(seg.materialId)?.penetrationDecay ?? 15);
      const chordVoxels = seg.thicknessMeters / VOXEL_SIZE_METERS;
      const cost =
        !Number.isFinite(decayPerVoxel) || (seg.thicknessMeters === 0 && seg.exitEnergyRatio === 0)
          ? Number.POSITIVE_INFINITY
          : decayPerVoxel * chordVoxels;

      if (energy <= cost) {
        const frac = Number.isFinite(cost) && cost > 0 ? energy / cost : 0;
        const penThick = seg.thicknessMeters * frac;
        const stopDist = seg.entryDistanceMeters + penThick;
        const stopPt: [number, number, number] = [
          originX + ndx * stopDist,
          originY + ndy * stopDist,
          originZ + ndz * stopDist,
        ];
        outSegments.push({
          ...seg,
          thicknessMeters: penThick,
          exitPointMeters: stopPt,
          entryEnergyRatio: entryRatio,
          exitEnergyRatio: 0,
        });
        return {
          initialEnergy,
          remainingEnergy: 0,
          stopped: true,
          stopPointMeters: stopPt,
          segments: outSegments,
        };
      }

      energy -= cost;
      outSegments.push({
        ...seg,
        entryEnergyRatio: entryRatio,
        exitEnergyRatio: Math.max(0, Math.min(1, energy / initialEnergy)),
      });
    }

    return {
      initialEnergy,
      remainingEnergy: energy,
      stopped: false,
      stopPointMeters: staticRes.stopPointMeters,
      segments: outSegments,
    };
  }

  /**
   * Raycasts against both the static world VoxelVolume and all tilted/fallen DynamicVoxelBody volumes.
   */
  raycastAll(
    originX: number,
    originY: number,
    originZ: number,
    dirX: number,
    dirY: number,
    dirZ: number,
    maxDistanceMeters = 512,
  ): WorldRaycastHit | null {
    const len = Math.hypot(dirX, dirY, dirZ);
    if (len < 1e-9) return null;
    const ndx = dirX / len;
    const ndy = dirY / len;
    const ndz = dirZ / len;

    let bestHit: WorldRaycastHit | null = null;
    let bestDist = maxDistanceMeters;

    const staticHit = raycastVolume(
      this.staticVolume,
      originX,
      originY,
      originZ,
      ndx,
      ndy,
      ndz,
      bestDist,
    );
    if (staticHit) {
      bestDist = staticHit.distanceMeters;
      bestHit = { ...staticHit, entityId: 0 };
    }

    for (const { publicBody } of this.bodies.values()) {
      if (
        !rayReachesAabb(originX, originY, originZ, ndx, ndy, ndz, bestDist, publicBody.worldAabb)
      ) {
        continue;
      }

      const rot = publicBody.rotation;
      const qx = rot[0];
      const qy = rot[1];
      const qz = rot[2];
      const qw = rot[3];
      const iqx = -qx;
      const iqy = -qy;
      const iqz = -qz;

      const pos = publicBody.position;
      const dx0 = originX - pos[0];
      const dy0 = originY - pos[1];
      const dz0 = originZ - pos[2];
      const tx0 = 2 * (iqy * dz0 - iqz * dy0);
      const ty0 = 2 * (iqz * dx0 - iqx * dz0);
      const tz0 = 2 * (iqx * dy0 - iqy * dx0);
      const lx = dx0 + qw * tx0 + (iqy * tz0 - iqz * ty0);
      const ly = dy0 + qw * ty0 + (iqz * tx0 - iqx * tz0);
      const lz = dz0 + qw * tz0 + (iqx * ty0 - iqy * tx0);

      const tx1 = 2 * (iqy * ndz - iqz * ndy);
      const ty1 = 2 * (iqz * ndx - iqx * ndz);
      const tz1 = 2 * (iqx * ndy - iqy * ndx);
      const ldx = ndx + qw * tx1 + (iqy * tz1 - iqz * ty1);
      const ldy = ndy + qw * ty1 + (iqz * tx1 - iqx * tz1);
      const ldz = ndz + qw * tz1 + (iqx * ty1 - iqy * tx1);

      const dynHit = raycastVolume(publicBody.volume, lx, ly, lz, ldx, ldy, ldz, bestDist);
      if (dynHit && dynHit.distanceMeters < bestDist) {
        bestDist = dynHit.distanceMeters;
        const [wnx, wny, wnz] = rotateByQuat(
          dynHit.normalX,
          dynHit.normalY,
          dynHit.normalZ,
          qx,
          qy,
          qz,
          qw,
        );
        const [whx, why, whz] = bodyLocalToWorld(
          dynHit.hitPointMeters[0],
          dynHit.hitPointMeters[1],
          dynHit.hitPointMeters[2],
          publicBody,
        );
        bestHit = {
          ...dynHit,
          normalX: wnx,
          normalY: wny,
          normalZ: wnz,
          hitPointMeters: [whx, why, whz],
          entityId: publicBody.entityId,
        };
      }
    }

    return bestHit;
  }

  /**
   * Applies spherical destruction at a world-space point against the static world AND all nearby DynamicVoxelBodies,
   * automatically detaching floating islands into falling Rapier rigid bodies and supporting secondary destruction!
   */
  applyExplosionOrImpact(
    worldX: number,
    worldY: number,
    worldZ: number,
    radiusMeters: number,
    options: CarveSphereOptions & { impulseStrength?: number } = {},
  ): {
    totalCarved: number;
    /** Each material removed from the static world or any dynamic body, once. */
    carvedMaterials: number[];
    spawnedBodyIds: number[];
    staticBoundsVoxel: [number, number, number, number, number, number] | null;
  } {
    const impulseStrength = options.impulseStrength ?? radiusMeters * 18;
    let totalCarved = 0;
    const spawnedBodyIds: number[] = [];
    // Snapshot pre-existing dynamic bodies BEFORE static island detachment so islands spawned by this very
    // blast (which already get their own spawn kick) do not receive a second radial blast impulse.
    const existingRecords = Array.from(this.bodies.values());

    // 1. Carve static world
    const staticRes = carveDestructionSphere(
      this.staticVolume,
      this.materials,
      worldX,
      worldY,
      worldZ,
      radiusMeters,
      { ...options, groundAnchorAtYZero: true },
    );

    const carvedMaterials = [...staticRes.carvedMaterials];
    if (staticRes.carvedCount > 0) {
      totalCarved += staticRes.carvedCount;
      const bounds = staticRes.boundsVoxel!;
      // Invalidate static colliders across ALL modified bricks: crater, detached islands, and micro-debris!
      this.staticColliders.invalidateInBounds(
        this.staticVolume,
        this.physicsWorld,
        this.bodies.values(),
        bounds,
      );
      for (const island of staticRes.detachedIslands) {
        this.staticColliders.invalidateInBounds(
          this.staticVolume,
          this.physicsWorld,
          this.bodies.values(),
          [
            island.originVoxelX,
            island.originVoxelY,
            island.originVoxelZ,
            island.originVoxelX + island.volume.sizeX - 1,
            island.originVoxelY + island.volume.sizeY - 1,
            island.originVoxelZ + island.volume.sizeZ - 1,
          ],
        );
      }
      if (staticRes.microDebris.length > 0) {
        this.staticColliders.invalidateForPieces(
          this.staticVolume,
          this.physicsWorld,
          this.bodies.values(),
          staticRes.microDebris,
        );
      }
      this.pendingEvents.push({
        type: 'voxel_carved',
        tick: this.currentTick,
        targetEntityId: 0,
        centerMeters: [worldX, worldY, worldZ],
        radiusMeters,
        carvedCount: staticRes.carvedCount,
      });

      spawnDebrisFromSamples(
        this.debrisParticles,
        this.maxDebrisParticles,
        staticRes.removedSamples,
        [0, 0, 0],
        [0, 0, 0, 1],
        [worldX, worldY, worldZ],
        impulseStrength,
      );
      spawnDebrisFromSamples(
        this.debrisParticles,
        this.maxDebrisParticles,
        staticRes.microDebris,
        [0, 0, 0],
        [0, 0, 0, 1],
        [worldX, worldY, worldZ],
        impulseStrength * 0.5,
      );

      for (const island of staticRes.detachedIslands) {
        const spawned = this.spawnDetachedIsland(
          island,
          [0, 0, 0],
          [0, 0, 0, 1],
          [0, 0, 0],
          [worldX, worldY, worldZ],
          impulseStrength * 0.35,
        );
        if (spawned) spawnedBodyIds.push(spawned.entityId);
      }
    }

    // 2. Secondary destruction & impulse on pre-existing DynamicVoxelBodies!
    for (const rec of existingRecords) {
      const b = rec.publicBody;
      const [minX, minY, minZ, maxX, maxY, maxZ] = b.worldAabb;
      // A ragged blast reaches up to `roughness` past its radius (see `carveDestructionSphere`)
      const pad = radiusMeters * (1 + Math.max(0, Math.min(0.8, options.roughness ?? 0))) + 0.4;
      if (
        worldX < minX - pad ||
        worldX > maxX + pad ||
        worldY < minY - pad ||
        worldY > maxY + pad ||
        worldZ < minZ - pad ||
        worldZ > maxZ + pad
      ) {
        continue;
      }

      const [lx, ly, lz] = worldToBodyLocal(worldX, worldY, worldZ, b);
      const dynRes = carveDestructionSphere(b.volume, this.materials, lx, ly, lz, radiusMeters, {
        ...options,
        groundAnchorAtYZero: false,
      });

      if (dynRes.carvedCount > 0) {
        totalCarved += dynRes.carvedCount;
        for (const m of dynRes.carvedMaterials) {
          if (!carvedMaterials.includes(m)) carvedMaterials.push(m);
        }
        b.meshRevision = ++this.nextMeshRevision;
        b.dominantAlbedo = computeDominantAlbedo(b.volume, this.materials);
        this.pendingEvents.push({
          type: 'voxel_carved',
          tick: this.currentTick,
          targetEntityId: b.entityId,
          centerMeters: [worldX, worldY, worldZ],
          radiusMeters,
          carvedCount: dynRes.carvedCount,
        });

        spawnDebrisFromSamples(
          this.debrisParticles,
          this.maxDebrisParticles,
          dynRes.removedSamples,
          b.position,
          b.rotation,
          [worldX, worldY, worldZ],
          impulseStrength,
        );
        spawnDebrisFromSamples(
          this.debrisParticles,
          this.maxDebrisParticles,
          dynRes.microDebris,
          b.position,
          b.rotation,
          [worldX, worldY, worldZ],
          impulseStrength * 0.5,
        );

        const linVel = rec.rigidBody.linvel();
        for (const island of dynRes.detachedIslands) {
          const spawned = this.spawnDetachedIsland(
            island,
            b.position,
            b.rotation,
            [linVel.x, linVel.y, linVel.z],
            [worldX, worldY, worldZ],
            impulseStrength * 0.6,
          );
          if (spawned) spawnedBodyIds.push(spawned.entityId);
        }

        // Rebuild colliders or remove body if completely pulverized
        if (!this.rebuildDynamicBodyColliders(rec)) {
          this.removeDynamicBody(b.entityId);
          continue;
        }
      }

      // Apply radial blast impulse to nearby dynamic rigid body
      this.applyRadialBlastImpulseToRecord(
        rec,
        worldX,
        worldY,
        worldZ,
        radiusMeters,
        impulseStrength,
      );
    }

    return {
      totalCarved,
      carvedMaterials,
      spawnedBodyIds,
      staticBoundsVoxel: staticRes.boundsVoxel,
    };
  }

  /**
   * Batch-writes restored voxels back into the static world and invalidates cached static Rapier colliders
   * across the touched region (waking nearby dynamic bodies).
   */
  restoreStaticVoxelsBatch(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    zs: ArrayLike<number>,
    mats: ArrayLike<number>,
    length: number,
  ): void {
    if (length <= 0) return;
    this.staticVolume.populateVoxelsBatch(xs, ys, zs, mats, length);

    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;
    const touchedBricks = this.restoreTouchedBricks;
    touchedBricks.clear();
    const sizeX = this.staticVolume.sizeX;
    const sizeY = this.staticVolume.sizeY;
    const sizeZ = this.staticVolume.sizeZ;
    const bricksX = this.staticVolume.bricksX;
    const bricksY = this.staticVolume.bricksY;
    let lastBIdx = -1;

    for (let i = 0; i < length; i++) {
      const x = xs[i] | 0;
      const y = ys[i] | 0;
      const z = zs[i] | 0;
      if (x < 0 || y < 0 || z < 0 || x >= sizeX || y >= sizeY || z >= sizeZ) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
      const bIdx = (x >>> 3) + bricksX * ((y >>> 3) + bricksY * (z >>> 3));
      if (bIdx !== lastBIdx) {
        touchedBricks.add(bIdx);
        lastBIdx = bIdx;
      }
    }
    if (Number.isFinite(minX)) {
      const boundsVoxel: [number, number, number, number, number, number] = [
        minX,
        minY,
        minZ,
        maxX,
        maxY,
        maxZ,
      ];
      this.staticColliders.invalidateBrickIndices(
        this.staticVolume,
        this.physicsWorld,
        this.bodies.values(),
        touchedBricks,
        boundsVoxel,
      );
      this.pendingEvents.push({
        type: 'voxel_restored',
        tick: this.currentTick,
        boundsVoxel,
        restoredCount: length,
      });
    }
  }

  /** Removes a dynamic rigid body from physics and emits a `body_destroyed` event. */
  removeDynamicBody(entityId: number): boolean {
    const rec = this.bodies.get(entityId);
    if (!rec) return false;
    this.physicsWorld.removeRigidBody(rec.rigidBody);
    this.bodies.delete(entityId);
    this.dynamicBodiesCache = null;
    this.staticColliders.evictDirty = true;
    this.pendingEvents.push({
      type: 'body_destroyed',
      tick: this.currentTick,
      entityId,
    });
    return true;
  }

  /** Removes debris particles matching `predicate` in place and returns how many were removed. */
  removeDebrisParticles(predicate: (particle: DebrisParticle) => boolean): number {
    return removeMatchingDebrisParticles(this.debrisParticles, predicate);
  }

  private applyRadialBlastImpulseToRecord(
    rec: InternalBodyRecord,
    worldX: number,
    worldY: number,
    worldZ: number,
    radiusMeters: number,
    impulseStrength: number,
  ): void {
    const com = rec.rigidBody.worldCom();
    const dx = com.x - worldX;
    const dy = com.y - worldY + 0.15;
    const dz = com.z - worldZ;
    const dist = Math.max(0.25, Math.hypot(dx, dy, dz));
    if (dist <= radiusMeters * 2.5 + 0.5) {
      const scale =
        (impulseStrength / (dist * dist)) * Math.min(20, rec.rigidBody.mass() * 0.25 + 1);
      rec.rigidBody.wakeUp();
      rec.rigidBody.applyImpulseAtPoint(
        { x: (dx / dist) * scale, y: (dy / dist) * scale, z: (dz / dist) * scale },
        { x: worldX, y: worldY, z: worldZ },
        true,
      );
    }
  }

  /**
   * Tests whether an axis-aligned world-space box overlaps either the static voxel world
   * or any active DynamicVoxelBody (matching `moveCharacter` collision semantics).
   */
  overlapsSolid(
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ): boolean {
    return overlapsSolidWithBodyList(
      this.staticVolume,
      this.getDynamicBodiesView(),
      minX,
      minY,
      minZ,
      maxX,
      maxY,
      maxZ,
    );
  }

  /**
   * Sweeps a character AABB against BOTH the static voxel world AND fallen/tilted DynamicVoxelBodies,
   * allowing players to walk up tilted fallen wall slabs as ramps onto upper floors!
   */
  moveCharacter(
    box: AABBBox,
    velX: number,
    velY: number,
    velZ: number,
    dt: number,
    options: SweptMoveOptions = {},
  ): SweptMoveResult {
    return moveCharacterInWorld(this.boundOverlapsSolid, box, velX, velY, velZ, dt, options);
  }

  /**
   * Packs up to `maxBoxes` active DynamicVoxelBody OBBs into a flat Float32Array for GPU Lumen Compute GI!
   * Layout per OBB (16 floats = 4 x vec4):
   * - vec4[0]: (posX, posY, posZ, activeFlag=1.0)
   * - vec4[1]: inverseRotationQuaternion (-qx, -qy, -qz, qw)
   * - vec4[2]: localSizeMeters (sizeX, sizeY, sizeZ, 0)
   * - vec4[3]: dominantAlbedo (r, g, b, 0)
   */
  packDynamicGiObbs(maxBoxes = 32): { count: number; data: Float32Array } {
    const data = new Float32Array(maxBoxes * 16);
    let count = 0;
    for (const { publicBody } of this.bodies.values()) {
      if (count >= maxBoxes) break;
      const base = count * 16;
      data[base + 0] = publicBody.position[0];
      data[base + 1] = publicBody.position[1];
      data[base + 2] = publicBody.position[2];
      data[base + 3] = 1.0;

      data[base + 4] = -publicBody.rotation[0];
      data[base + 5] = -publicBody.rotation[1];
      data[base + 6] = -publicBody.rotation[2];
      data[base + 7] = publicBody.rotation[3];

      data[base + 8] = publicBody.volume.sizeX * VOXEL_SIZE_METERS;
      data[base + 9] = publicBody.volume.sizeY * VOXEL_SIZE_METERS;
      data[base + 10] = publicBody.volume.sizeZ * VOXEL_SIZE_METERS;
      data[base + 11] = 0;

      data[base + 12] = publicBody.dominantAlbedo[0];
      data[base + 13] = publicBody.dominantAlbedo[1];
      data[base + 14] = publicBody.dominantAlbedo[2];
      data[base + 15] = 0;

      count++;
    }
    return { count, data };
  }

  takeSnapshot(): WorldStateSnapshot {
    return takeSimulationSnapshot({
      staticVolume: this.staticVolume,
      physicsWorld: this.physicsWorld,
      fixedAnchorBody: this.fixedAnchorBody,
      bodies: this.bodies,
      staticColliders: this.staticColliders,
      debrisParticles: this.debrisParticles,
      pendingEvents: this.pendingEvents,
      currentTick: this.currentTick,
      nextEntityId: this.nextEntityId,
      accumulatorSec: this.accumulatorSec,
      interpolationAlpha: this.interpolationAlpha,
    });
  }

  /**
   * Restores the full simulation state (static voxels, dynamic volumes, Rapier physics world,
   * entity ID counter, sub-tick accumulator, pending events, static collider cache, and debris particles)
   * in place, so renderer / GPU references to `staticVolume` stay valid.
   */
  restoreSnapshot(snapshot: WorldStateSnapshot): void {
    const res = restoreSimulationSnapshot(
      snapshot,
      this.staticVolume,
      this.bodies,
      this.staticColliders,
      this.debrisParticles,
      this.pendingEvents,
      this.nextMeshRevision,
    );
    const oldPhysicsWorld = this.physicsWorld;
    this.physicsWorld = res.physicsWorld;
    oldPhysicsWorld.free();
    this.fixedAnchorBody = res.fixedAnchorBody;
    this.nextMeshRevision = res.nextMeshRevision;
    this.currentTick = res.currentTick;
    this.nextEntityId = res.nextEntityId;
    this.accumulatorSec = res.accumulatorSec;
    this.interpolationAlpha = res.interpolationAlpha;
    this.dynamicBodiesCache = null;
  }

  dispose(): void {
    this.physicsWorld.free();
    this.bodies.clear();
    this.dynamicBodiesCache = null;
    this.staticColliders.clear();
  }

  private spawnDetachedIsland(
    island: DetachedIslandVolume,
    parentPos: [number, number, number],
    parentRot: [number, number, number, number],
    parentLinVel: [number, number, number],
    blastCenter: [number, number, number],
    kickStrength: number,
  ): DynamicVoxelBody | null {
    const [wx, wy, wz] = bodyLocalToWorld(
      island.originMetersX,
      island.originMetersY,
      island.originMetersZ,
      { position: parentPos, rotation: parentRot },
    );
    const dx = wx - blastCenter[0];
    const dy = wy - blastCenter[1] + 0.1;
    const dz = wz - blastCenter[2];
    const dist = Math.max(0.3, Math.hypot(dx, dy, dz));
    const vKick = Math.min(3.5, kickStrength / (dist * 8 + 1));

    return this.spawnDynamicVolume(
      island.volume,
      [wx, wy, wz],
      parentRot,
      [
        parentLinVel[0] + (dx / dist) * vKick,
        parentLinVel[1] + Math.max(0, (dy / dist) * vKick * 0.5),
        parentLinVel[2] + (dz / dist) * vKick,
      ],
      [(dz / dist) * 0.4, 0, -(dx / dist) * 0.4],
    );
  }

  private rebuildDynamicBodyColliders(rec: InternalBodyRecord): boolean {
    for (const h of rec.colliderHandles) {
      const col = this.physicsWorld.getCollider(h);
      if (col) this.physicsWorld.removeCollider(col, false);
    }
    rec.colliderHandles.length = 0;

    const cuboids = mergeSolidCuboids(rec.publicBody.volume, this.materials, 1);
    if (cuboids.length === 0) return false;

    for (const c of cuboids) {
      const colDesc = RAPIER.ColliderDesc.cuboid(c.halfX, c.halfY, c.halfZ)
        .setTranslation(c.centerX, c.centerY, c.centerZ)
        .setMass(Math.max(0.05, c.massKg))
        .setFriction(0.75)
        .setRestitution(0.12);
      const col = this.physicsWorld.createCollider(colDesc, rec.rigidBody);
      rec.colliderHandles.push(col.handle);
    }
    return true;
  }
}
