import type RAPIER from '@dimforge/rapier3d-simd-compat';
import type { MaterialRegistry } from '../materials/material-registry.ts';
import type { VoxelRaycastHit } from '../raycast/dda.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';

export interface DynamicVoxelBody {
  readonly entityId: number;
  readonly volume: VoxelVolume;
  position: [number, number, number];
  rotation: [number, number, number, number];
  prevPosition: [number, number, number];
  prevRotation: [number, number, number, number];
  dominantAlbedo: [number, number, number];
  meshRevision: number;
  sleeping: boolean;
  /** World-space AABB [minX, minY, minZ, maxX, maxY, maxZ] in meters. */
  worldAabb: [number, number, number, number, number, number];
}

export interface DebrisParticle {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  materialId: number;
  ageSec: number;
  lifetimeSec: number;
}

export type SimulationEvent =
  | {
      type: 'voxel_carved';
      tick: number;
      targetEntityId: number; // 0 = static world, >0 = DynamicVoxelBody
      centerMeters: [number, number, number];
      radiusMeters: number;
      carvedCount: number;
    }
  | {
      type: 'voxel_restored';
      tick: number;
      boundsVoxel: [number, number, number, number, number, number];
      restoredCount: number;
    }
  | {
      type: 'body_spawned';
      tick: number;
      entityId: number;
      position: [number, number, number];
      rotation: [number, number, number, number];
      sizeVoxels: [number, number, number];
    }
  | {
      type: 'body_destroyed';
      tick: number;
      entityId: number;
    };

export interface DynamicBodySnapshot {
  entityId: number;
  rigidBodyHandle: number;
  colliderHandles: number[];
  position: [number, number, number];
  rotation: [number, number, number, number];
  prevPosition: [number, number, number];
  prevRotation: [number, number, number, number];
  linvel: [number, number, number];
  angvel: [number, number, number];
  dominantAlbedo: [number, number, number];
  meshRevision: number;
  sleeping: boolean;
  volumeVmap: Uint8Array;
}

export interface WorldStateSnapshot {
  tick: number;
  nextEntityId: number;
  accumulatorSec: number;
  interpolationAlpha: number;
  fixedAnchorHandle: number;
  staticVolumeVmap: Uint8Array;
  staticBrickColliderEntries: Array<[number, number[]]>;
  bodies: DynamicBodySnapshot[];
  debrisParticles: DebrisParticle[];
  pendingEvents: SimulationEvent[];
  rapierSnapshot: Uint8Array;
}

export interface WorldRaycastHit extends VoxelRaycastHit {
  /** 0 for static world, >0 for DynamicVoxelBody.entityId. */
  entityId: number;
}

export interface LightVisibility {
  /** True when an opaque voxel lies within the traced distance. */
  blocked: boolean;
  /** Share of light per colour channel left after the see-through voxels crossed; all zero when blocked. */
  transmittance: [number, number, number];
}

export interface SimulationWorldOptions {
  staticVolume: VoxelVolume;
  materials?: MaterialRegistry;
  gravityY?: number;
  maxDebrisParticles?: number;
}

export interface InternalBodyRecord {
  publicBody: DynamicVoxelBody;
  rigidBody: RAPIER.RigidBody;
  colliderHandles: number[];
}
