import RAPIER from '@dimforge/rapier3d-simd-compat';
import { FIXED_TIMESTEP_SEC } from '../constants.ts';
import { deserializeVolumeBinary, serializeVolumeBinary } from '../importers/glb-parser.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import { computeBodyWorldAabb } from './body-math.ts';
import type {
  DebrisParticle,
  DynamicBodySnapshot,
  DynamicVoxelBody,
  InternalBodyRecord,
  SimulationEvent,
  WorldStateSnapshot,
} from './physics-types.ts';
import type { StaticColliderCache } from './static-collider-cache.ts';

export interface SnapshotReadState {
  staticVolume: VoxelVolume;
  physicsWorld: RAPIER.World;
  fixedAnchorBody: RAPIER.RigidBody;
  bodies: Map<number, InternalBodyRecord>;
  staticColliders: StaticColliderCache;
  debrisParticles: DebrisParticle[];
  pendingEvents: SimulationEvent[];
  currentTick: number;
  nextEntityId: number;
  accumulatorSec: number;
  interpolationAlpha: number;
}

export interface SnapshotRestoreResult {
  physicsWorld: RAPIER.World;
  fixedAnchorBody: RAPIER.RigidBody;
  nextMeshRevision: number;
  currentTick: number;
  nextEntityId: number;
  accumulatorSec: number;
  interpolationAlpha: number;
}

export function takeSimulationSnapshot(state: SnapshotReadState): WorldStateSnapshot {
  const bodies: DynamicBodySnapshot[] = [];
  for (const rec of state.bodies.values()) {
    const lin = rec.rigidBody.linvel();
    const ang = rec.rigidBody.angvel();
    const b = rec.publicBody;
    bodies.push({
      entityId: b.entityId,
      rigidBodyHandle: rec.rigidBody.handle,
      colliderHandles: [...rec.colliderHandles],
      position: [...b.position],
      rotation: [...b.rotation],
      prevPosition: [...b.prevPosition],
      prevRotation: [...b.prevRotation],
      linvel: [lin.x, lin.y, lin.z],
      angvel: [ang.x, ang.y, ang.z],
      dominantAlbedo: [...b.dominantAlbedo],
      meshRevision: b.meshRevision,
      sleeping: b.sleeping,
      volumeVmap: serializeVolumeBinary(b.volume),
    });
  }

  return {
    tick: state.currentTick,
    nextEntityId: state.nextEntityId,
    accumulatorSec: state.accumulatorSec,
    interpolationAlpha: state.interpolationAlpha,
    fixedAnchorHandle: state.fixedAnchorBody.handle,
    staticVolumeVmap: serializeVolumeBinary(state.staticVolume),
    staticBrickColliderEntries: state.staticColliders.exportEntries(),
    bodies,
    debrisParticles: state.debrisParticles.map((p) => ({ ...p })),
    pendingEvents: state.pendingEvents.map((e) => ({ ...e })),
    rapierSnapshot: state.physicsWorld.takeSnapshot(),
  };
}

export function restoreSimulationSnapshot(
  snapshot: WorldStateSnapshot,
  staticVolume: VoxelVolume,
  bodies: Map<number, InternalBodyRecord>,
  staticColliders: StaticColliderCache,
  debrisParticles: DebrisParticle[],
  pendingEvents: SimulationEvent[],
  currentNextMeshRevision: number,
): SnapshotRestoreResult {
  const restoredStatic = deserializeVolumeBinary(snapshot.staticVolumeVmap);
  const restoredBodyVolumes = snapshot.bodies.map((bs) => deserializeVolumeBinary(bs.volumeVmap));
  const physicsWorld = RAPIER.World.restoreSnapshot(snapshot.rapierSnapshot);
  if (!physicsWorld) {
    throw new Error('Failed to restore Rapier physics world from snapshot');
  }

  let fixedAnchorBody: RAPIER.RigidBody;
  let nextMeshRevision = currentNextMeshRevision;
  const nextBodies: InternalBodyRecord[] = [];
  let nextColliderEntries: Array<[number, number[]]>;
  let nextDebris: DebrisParticle[];
  let nextEvents: SimulationEvent[];

  try {
    physicsWorld.integrationParameters.dt = FIXED_TIMESTEP_SEC;

    const anchor = physicsWorld.getRigidBody(snapshot.fixedAnchorHandle);
    fixedAnchorBody = anchor ?? physicsWorld.createRigidBody(RAPIER.RigidBodyDesc.fixed());

    nextColliderEntries = snapshot.staticBrickColliderEntries.map(([bIdx, handles]) => [
      bIdx,
      [...handles],
    ]);

    for (let i = 0; i < snapshot.bodies.length; i++) {
      const bs = snapshot.bodies[i];
      const rb = physicsWorld.getRigidBody(bs.rigidBodyHandle);
      if (!rb) continue;
      const vol = restoredBodyVolumes[i];
      // Allocate a strictly fresh monotonic meshRevision so mesh & GI caches never collide with post-snapshot edits
      nextMeshRevision = Math.max(nextMeshRevision, bs.meshRevision) + 1;
      const publicBody: DynamicVoxelBody = {
        entityId: bs.entityId,
        volume: vol,
        position: [...bs.position],
        rotation: [...bs.rotation],
        prevPosition: [...bs.prevPosition],
        prevRotation: [...bs.prevRotation],
        dominantAlbedo: [...bs.dominantAlbedo],
        meshRevision: nextMeshRevision,
        sleeping: bs.sleeping,
        worldAabb: [0, 0, 0, 0, 0, 0],
      };
      publicBody.worldAabb = computeBodyWorldAabb(publicBody);
      nextBodies.push({
        publicBody,
        rigidBody: rb,
        colliderHandles: [...bs.colliderHandles],
      });
    }

    nextDebris = snapshot.debrisParticles.map((p) => ({ ...p }));
    nextEvents = snapshot.pendingEvents.map((ev) => ({ ...ev }));

    // Final fallible check: replaceContentsFrom validates dimensions before mutating staticVolume.
    staticVolume.replaceContentsFrom(restoredStatic);
  } catch (err) {
    physicsWorld.free();
    throw err;
  }

  staticColliders.restoreEntries(nextColliderEntries);

  bodies.clear();
  for (const rec of nextBodies) {
    bodies.set(rec.publicBody.entityId, rec);
  }

  debrisParticles.length = 0;
  for (const p of nextDebris) {
    debrisParticles.push(p);
  }

  pendingEvents.length = 0;
  for (const ev of nextEvents) {
    pendingEvents.push(ev);
  }

  return {
    physicsWorld,
    fixedAnchorBody,
    nextMeshRevision,
    currentTick: snapshot.tick,
    nextEntityId: snapshot.nextEntityId,
    accumulatorSec: snapshot.accumulatorSec,
    interpolationAlpha: snapshot.interpolationAlpha,
  };
}
