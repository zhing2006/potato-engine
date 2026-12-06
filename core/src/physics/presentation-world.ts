import RAPIER from '@dimforge/rapier3d-simd-compat';
import { FIXED_TIMESTEP_SEC } from '../constants.ts';
import { MaterialRegistry } from '../materials/material-registry.ts';
import { mergeSolidCuboids } from '../voxel/cuboid-merger.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import type { DynamicVoxelBody } from './physics-types.ts';
import { StaticColliderCache } from './static-collider-cache.ts';

export interface PresentationBoxCollider {
  /** Local-space center offset from the rigid body origin, in meters. Defaults to [0, 0, 0]. */
  offset?: readonly [number, number, number];
  /** Box half-extents [hx, hy, hz] in meters. */
  halfExtents: readonly [number, number, number];
}

export interface PresentationBodyDesc {
  position: readonly [number, number, number];
  /** Quaternion [x, y, z, w]. Defaults to identity. */
  rotation?: readonly [number, number, number, number];
  /** Single box half-extents (shorthand when `colliders` is not supplied). */
  halfExtents?: readonly [number, number, number];
  /** Optional compound box colliders attached to this rigid body. */
  colliders?: readonly PresentationBoxCollider[];
  /** Optional explicit mass in kg (otherwise derived from `density`). */
  mass?: number;
  /** Material density in kg/m^3 when `mass` is omitted. Defaults to 800. */
  density?: number;
  friction?: number;
  restitution?: number;
  linearDamping?: number;
  angularDamping?: number;
  /** Enables continuous collision detection to prevent thin-surface tunneling. Defaults to true. */
  ccd?: boolean;
  /** Rapier 32-bit interaction group mask `(membership << 16) | filter`. */
  collisionGroups?: number;
  linearVelocity?: readonly [number, number, number];
  angularVelocity?: readonly [number, number, number];
}

export interface PresentationJointBase {
  bodyA: number;
  bodyB: number;
  anchorA: readonly [number, number, number];
  anchorB: readonly [number, number, number];
  /** Whether the two linked bodies can collide with each other. Defaults to false. */
  contactsEnabled?: boolean;
}

export interface PresentationSphericalJointDesc extends PresentationJointBase {
  type: 'spherical';
}

export interface PresentationRevoluteJointDesc extends PresentationJointBase {
  type: 'revolute';
  axis: readonly [number, number, number];
  /** Optional angular limits [minRad, maxRad]. */
  limits?: readonly [number, number];
  damping?: number;
  maxTorque?: number;
}

export interface PresentationFixedJointDesc extends PresentationJointBase {
  type: 'fixed';
  frameA?: readonly [number, number, number, number];
  frameB?: readonly [number, number, number, number];
}

export type PresentationJointDesc =
  | PresentationSphericalJointDesc
  | PresentationRevoluteJointDesc
  | PresentationFixedJointDesc;

export interface PresentationWorldOptions {
  staticVolume: VoxelVolume;
  materials?: MaterialRegistry;
  gravityY?: number;
  /** Rapier velocity solver iterations (higher values stiffen joint chains). Defaults to 8. */
  solverIterations?: number;
}

interface DynamicBodyEntry {
  readonly id: number;
  readonly rigidBody: RAPIER.RigidBody;
  readonly colliderHandles: number[];
  readonly localRadius: number;
  readonly jointIds: Set<number>;
  readonly publicBody: {
    worldAabb: [number, number, number, number, number, number];
  };
}

interface JointEntry {
  readonly id: number;
  readonly bodyA: number;
  readonly bodyB: number;
  readonly joint: RAPIER.ImpulseJoint;
}

interface MirrorBodyEntry {
  readonly entityId: number;
  readonly rigidBody: RAPIER.RigidBody;
  colliderHandles: number[];
  meshRevision: number;
  lastPos: [number, number, number];
  lastRot: [number, number, number, number];
  pendingKinematic: boolean;
}

const MAX_STEPS_PER_UPDATE = 4;
const EVICT_INTERVAL_STEPS = 60;

/**
 * Standalone client-only Rapier3D physics world for visual-only rigid bodies and articulated joint chains.
 *
 * Completely decoupled from `SimulationWorld` snapshots and deterministic multiplayer state:
 * - Static voxel terrain colliders are generated on demand around awake dynamic bodies and evicted when unused.
 * - Dynamic voxel bodies from `SimulationWorld` can be mirrored as kinematic rigid bodies so falling structures
 *   push and pin presentation bodies without receiving reaction impulses back.
 * - When no presentation body is awake, `step()` skips the Rapier solver completely.
 */
export class PresentationPhysicsWorld {
  readonly staticVolume: VoxelVolume;
  readonly materials: MaterialRegistry;
  readonly physicsWorld: RAPIER.World;

  private readonly fixedAnchorBody: RAPIER.RigidBody;
  private readonly staticColliders = new StaticColliderCache();
  private readonly bodies = new Map<number, DynamicBodyEntry>();
  private readonly joints = new Map<number, JointEntry>();
  private readonly mirrors = new Map<number, MirrorBodyEntry>();

  private nextBodyId = 1;
  private nextJointId = 1;
  private accumulatorSec = 0;
  private stepCount = 0;
  private disposed = false;

  constructor(options: PresentationWorldOptions) {
    this.staticVolume = options.staticVolume;
    this.materials = options.materials ?? new MaterialRegistry(true);
    this.physicsWorld = new RAPIER.World({ x: 0, y: options.gravityY ?? -9.81, z: 0 });
    this.physicsWorld.integrationParameters.dt = FIXED_TIMESTEP_SEC;
    if (options.solverIterations !== undefined) {
      this.physicsWorld.integrationParameters.numSolverIterations = options.solverIterations;
    }
    this.fixedAnchorBody = this.physicsWorld.createRigidBody(RAPIER.RigidBodyDesc.fixed());
  }

  get bodyCount(): number {
    return this.bodies.size;
  }

  get jointCount(): number {
    return this.joints.size;
  }

  get mirrorBodyCount(): number {
    return this.mirrors.size;
  }

  get staticColliderBrickCount(): number {
    return this.staticColliders.size;
  }

  get awakeBodyCount(): number {
    let count = 0;
    for (const rec of this.bodies.values()) {
      if (!rec.rigidBody.isSleeping()) count++;
    }
    return count;
  }

  createBody(desc: PresentationBodyDesc): number {
    const rot = desc.rotation ?? [0, 0, 0, 1];
    const rbDesc = RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(desc.position[0], desc.position[1], desc.position[2])
      .setRotation({ x: rot[0], y: rot[1], z: rot[2], w: rot[3] })
      .setLinearDamping(desc.linearDamping ?? 0.35)
      .setAngularDamping(desc.angularDamping ?? 0.85)
      .setCcdEnabled(desc.ccd ?? true)
      .setCanSleep(true);
    if (desc.linearVelocity) {
      rbDesc.setLinvel(desc.linearVelocity[0], desc.linearVelocity[1], desc.linearVelocity[2]);
    }
    if (desc.angularVelocity) {
      rbDesc.setAngvel({
        x: desc.angularVelocity[0],
        y: desc.angularVelocity[1],
        z: desc.angularVelocity[2],
      });
    }

    const rigidBody = this.physicsWorld.createRigidBody(rbDesc);
    const shapes: readonly PresentationBoxCollider[] = desc.colliders?.length
      ? desc.colliders
      : [{ halfExtents: desc.halfExtents ?? [0.1, 0.1, 0.1] }];

    const friction = desc.friction ?? 0.75;
    const restitution = desc.restitution ?? 0.08;
    const density = desc.density ?? 800;
    const perColliderMass =
      desc.mass !== undefined && shapes.length > 0 ? desc.mass / shapes.length : undefined;

    const colliderHandles: number[] = [];
    let localRadius = 0.05;
    for (const shape of shapes) {
      const hx = Math.max(0.015, shape.halfExtents[0]);
      const hy = Math.max(0.015, shape.halfExtents[1]);
      const hz = Math.max(0.015, shape.halfExtents[2]);
      const ox = shape.offset?.[0] ?? 0;
      const oy = shape.offset?.[1] ?? 0;
      const oz = shape.offset?.[2] ?? 0;

      const colDesc = RAPIER.ColliderDesc.cuboid(hx, hy, hz)
        .setTranslation(ox, oy, oz)
        .setFriction(friction)
        .setRestitution(restitution);
      if (perColliderMass !== undefined) {
        colDesc.setMass(perColliderMass);
      } else {
        colDesc.setDensity(density);
      }
      if (desc.collisionGroups !== undefined) {
        colDesc.setCollisionGroups(desc.collisionGroups);
      }
      const col = this.physicsWorld.createCollider(colDesc, rigidBody);
      colliderHandles.push(col.handle);
      const r = Math.hypot(ox, oy, oz) + Math.hypot(hx, hy, hz);
      if (r > localRadius) localRadius = r;
    }

    const id = this.nextBodyId++;
    const entry: DynamicBodyEntry = {
      id,
      rigidBody,
      colliderHandles,
      localRadius,
      jointIds: new Set(),
      publicBody: {
        worldAabb: [
          desc.position[0] - localRadius,
          desc.position[1] - localRadius,
          desc.position[2] - localRadius,
          desc.position[0] + localRadius,
          desc.position[1] + localRadius,
          desc.position[2] + localRadius,
        ],
      },
    };
    this.bodies.set(id, entry);
    return id;
  }

  createJoint(desc: PresentationJointDesc): number | null {
    const a = this.bodies.get(desc.bodyA);
    const b = this.bodies.get(desc.bodyB);
    if (!a || !b) return null;

    const anchorA = { x: desc.anchorA[0], y: desc.anchorA[1], z: desc.anchorA[2] };
    const anchorB = { x: desc.anchorB[0], y: desc.anchorB[1], z: desc.anchorB[2] };

    let jointData: RAPIER.JointData;
    if (desc.type === 'revolute') {
      jointData = RAPIER.JointData.revolute(anchorA, anchorB, {
        x: desc.axis[0],
        y: desc.axis[1],
        z: desc.axis[2],
      });
      if (desc.limits) {
        jointData.limitsEnabled = true;
        jointData.limits = [desc.limits[0], desc.limits[1]];
      }
    } else if (desc.type === 'fixed') {
      const fa = desc.frameA ?? [0, 0, 0, 1];
      const fb = desc.frameB ?? [0, 0, 0, 1];
      jointData = RAPIER.JointData.fixed(
        anchorA,
        { x: fa[0], y: fa[1], z: fa[2], w: fa[3] },
        anchorB,
        { x: fb[0], y: fb[1], z: fb[2], w: fb[3] },
      );
    } else {
      jointData = RAPIER.JointData.spherical(anchorA, anchorB);
    }

    const joint = this.physicsWorld.createImpulseJoint(jointData, a.rigidBody, b.rigidBody, true);
    joint.setContactsEnabled(desc.contactsEnabled ?? false);

    if (desc.type === 'revolute') {
      const rev = joint as RAPIER.RevoluteImpulseJoint;
      if (desc.limits) {
        rev.setLimits(desc.limits[0], desc.limits[1]);
      }
      if (desc.damping !== undefined && desc.damping > 0) {
        rev.configureMotorVelocity(0, desc.damping);
        if (desc.maxTorque !== undefined) rev.setMotorMaxForce(desc.maxTorque);
      }
    }

    const id = this.nextJointId++;
    this.joints.set(id, { id, bodyA: desc.bodyA, bodyB: desc.bodyB, joint });
    a.jointIds.add(id);
    b.jointIds.add(id);
    return id;
  }

  applyImpulse(
    bodyId: number,
    impulse: readonly [number, number, number],
    worldPoint?: readonly [number, number, number],
  ): void {
    const rec = this.bodies.get(bodyId);
    if (!rec) return;
    const imp = { x: impulse[0], y: impulse[1], z: impulse[2] };
    if (worldPoint) {
      rec.rigidBody.applyImpulseAtPoint(
        imp,
        { x: worldPoint[0], y: worldPoint[1], z: worldPoint[2] },
        true,
      );
    } else {
      rec.rigidBody.applyImpulse(imp, true);
    }
  }

  getBodyTransform(
    bodyId: number,
    outPosition: [number, number, number],
    outRotation: [number, number, number, number],
  ): boolean {
    const rec = this.bodies.get(bodyId);
    if (!rec) return false;
    const t = rec.rigidBody.translation();
    const r = rec.rigidBody.rotation();
    outPosition[0] = t.x;
    outPosition[1] = t.y;
    outPosition[2] = t.z;
    outRotation[0] = r.x;
    outRotation[1] = r.y;
    outRotation[2] = r.z;
    outRotation[3] = r.w;
    return true;
  }

  getBodySpeed(bodyId: number): { linear: number; angular: number; sleeping: boolean } | null {
    const rec = this.bodies.get(bodyId);
    if (!rec) return null;
    const lv = rec.rigidBody.linvel();
    const av = rec.rigidBody.angvel();
    return {
      linear: Math.hypot(lv.x, lv.y, lv.z),
      angular: Math.hypot(av.x, av.y, av.z),
      sleeping: rec.rigidBody.isSleeping(),
    };
  }

  removeJoint(jointId: number): void {
    const entry = this.joints.get(jointId);
    if (!entry) return;
    this.joints.delete(jointId);
    this.bodies.get(entry.bodyA)?.jointIds.delete(jointId);
    this.bodies.get(entry.bodyB)?.jointIds.delete(jointId);
    if (entry.joint.isValid()) {
      this.physicsWorld.removeImpulseJoint(entry.joint, true);
    }
  }

  removeBody(bodyId: number): void {
    const rec = this.bodies.get(bodyId);
    if (!rec) return;
    for (const jointId of [...rec.jointIds]) {
      this.removeJoint(jointId);
    }
    this.bodies.delete(bodyId);
    this.physicsWorld.removeRigidBody(rec.rigidBody);
    this.staticColliders.evictDirty = true;
  }

  /**
   * Mirrors `SimulationWorld` dynamic voxel bodies as kinematic rigid bodies so falling walls push and pin
   * presentation bodies without being pushed back.
   */
  syncDynamicVoxelBodies(dynamicBodies: readonly DynamicVoxelBody[]): void {
    if (this.disposed) return;

    const seen = new Set<number>();
    for (const body of dynamicBodies) {
      seen.add(body.entityId);
      let mirror = this.mirrors.get(body.entityId);
      if (!mirror) {
        const rbDesc = RAPIER.RigidBodyDesc.kinematicPositionBased()
          .setTranslation(body.position[0], body.position[1], body.position[2])
          .setRotation({
            x: body.rotation[0],
            y: body.rotation[1],
            z: body.rotation[2],
            w: body.rotation[3],
          });
        const rigidBody = this.physicsWorld.createRigidBody(rbDesc);
        mirror = {
          entityId: body.entityId,
          rigidBody,
          colliderHandles: this.buildMirrorColliders(body.volume, rigidBody),
          meshRevision: body.meshRevision,
          lastPos: [...body.position],
          lastRot: [...body.rotation],
          pendingKinematic: false,
        };
        this.mirrors.set(body.entityId, mirror);
        this.wakeBodiesInWorldAabb(body.worldAabb);
        continue;
      }

      if (mirror.meshRevision !== body.meshRevision) {
        for (const h of mirror.colliderHandles) {
          const col = this.physicsWorld.getCollider(h);
          if (col) this.physicsWorld.removeCollider(col, false);
        }
        mirror.colliderHandles = this.buildMirrorColliders(body.volume, mirror.rigidBody);
        mirror.meshRevision = body.meshRevision;
      }

      const moved =
        Math.abs(body.position[0] - mirror.lastPos[0]) > 1e-4 ||
        Math.abs(body.position[1] - mirror.lastPos[1]) > 1e-4 ||
        Math.abs(body.position[2] - mirror.lastPos[2]) > 1e-4 ||
        Math.abs(body.rotation[0] - mirror.lastRot[0]) > 1e-4 ||
        Math.abs(body.rotation[1] - mirror.lastRot[1]) > 1e-4 ||
        Math.abs(body.rotation[2] - mirror.lastRot[2]) > 1e-4 ||
        Math.abs(body.rotation[3] - mirror.lastRot[3]) > 1e-4;

      if (moved) {
        mirror.lastPos[0] = body.position[0];
        mirror.lastPos[1] = body.position[1];
        mirror.lastPos[2] = body.position[2];
        mirror.lastRot[0] = body.rotation[0];
        mirror.lastRot[1] = body.rotation[1];
        mirror.lastRot[2] = body.rotation[2];
        mirror.lastRot[3] = body.rotation[3];
        this.wakeBodiesInWorldAabb(body.worldAabb);

        const pos = { x: body.position[0], y: body.position[1], z: body.position[2] };
        const rot = {
          x: body.rotation[0],
          y: body.rotation[1],
          z: body.rotation[2],
          w: body.rotation[3],
        };
        if (this.hasAwakeBodies()) {
          mirror.rigidBody.setNextKinematicTranslation(pos);
          mirror.rigidBody.setNextKinematicRotation(rot);
          mirror.pendingKinematic = true;
        } else {
          // No dynamic bodies will step this frame: teleport immediately so a later spawn does not
          // inherit a large synthetic kinematic velocity leap across the idle gap.
          mirror.rigidBody.setTranslation(pos, false);
          mirror.rigidBody.setRotation(rot, false);
          mirror.pendingKinematic = false;
        }
      }
    }

    for (const [entityId, mirror] of this.mirrors) {
      if (seen.has(entityId)) continue;
      this.physicsWorld.removeRigidBody(mirror.rigidBody);
      this.mirrors.delete(entityId);
    }
  }

  /** Invalidates cached static voxel colliders inside a carved voxel AABB and wakes nearby bodies. */
  invalidateStaticBounds(boundsVoxel: [number, number, number, number, number, number]): void {
    if (this.disposed) return;
    this.staticColliders.invalidateInBounds(
      this.staticVolume,
      this.physicsWorld,
      this.bodies.values(),
      boundsVoxel,
    );
  }

  /**
   * Advances the presentation physics world by `dtSec` in fixed 60Hz steps.
   * Returns false and skips the solver completely when no dynamic body is awake.
   */
  step(dtSec: number): boolean {
    if (this.disposed || this.bodies.size === 0 || !this.hasAwakeBodies()) {
      this.accumulatorSec = 0;
      this.flushPendingMirrors();
      if (this.staticColliders.evictDirty && this.staticColliders.size > 0) {
        this.staticColliders.evictFar(this.staticVolume, this.physicsWorld, this.bodies.values());
        this.staticColliders.evictDirty = false;
      }
      return false;
    }

    this.accumulatorSec = Math.min(
      this.accumulatorSec + Math.max(0, dtSec),
      FIXED_TIMESTEP_SEC * MAX_STEPS_PER_UPDATE,
    );

    let stepped = false;
    while (this.accumulatorSec >= FIXED_TIMESTEP_SEC) {
      this.accumulatorSec -= FIXED_TIMESTEP_SEC;
      if (!this.stepFixed()) break;
      stepped = true;
    }
    return stepped;
  }

  /** Advances exactly one 60Hz physics step if at least one dynamic body is awake. */
  stepFixed(): boolean {
    if (this.disposed || this.bodies.size === 0 || !this.hasAwakeBodies()) {
      this.flushPendingMirrors();
      return false;
    }

    this.refreshBodyAabbs();
    this.staticColliders.syncOnDemand(
      this.staticVolume,
      this.physicsWorld,
      this.fixedAnchorBody,
      this.bodies.values(),
    );

    this.physicsWorld.step();
    for (const mirror of this.mirrors.values()) {
      mirror.pendingKinematic = false;
    }
    this.refreshBodyAabbs();
    this.stepCount++;

    if (this.staticColliders.evictDirty || this.stepCount % EVICT_INTERVAL_STEPS === 0) {
      this.staticColliders.evictFar(this.staticVolume, this.physicsWorld, this.bodies.values());
      this.staticColliders.evictDirty = false;
    }
    return true;
  }

  private flushPendingMirrors(): void {
    for (const mirror of this.mirrors.values()) {
      if (!mirror.pendingKinematic) continue;
      mirror.rigidBody.setTranslation(
        { x: mirror.lastPos[0], y: mirror.lastPos[1], z: mirror.lastPos[2] },
        false,
      );
      mirror.rigidBody.setRotation(
        {
          x: mirror.lastRot[0],
          y: mirror.lastRot[1],
          z: mirror.lastRot[2],
          w: mirror.lastRot[3],
        },
        false,
      );
      mirror.pendingKinematic = false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.bodies.clear();
    this.joints.clear();
    this.mirrors.clear();
    this.staticColliders.clear();
    this.physicsWorld.free();
  }

  private hasAwakeBodies(): boolean {
    for (const rec of this.bodies.values()) {
      if (!rec.rigidBody.isSleeping()) return true;
    }
    return false;
  }

  private refreshBodyAabbs(): void {
    for (const rec of this.bodies.values()) {
      if (rec.rigidBody.isSleeping()) continue;
      const t = rec.rigidBody.translation();
      const r = rec.localRadius;
      const aabb = rec.publicBody.worldAabb;
      aabb[0] = t.x - r;
      aabb[1] = t.y - r;
      aabb[2] = t.z - r;
      aabb[3] = t.x + r;
      aabb[4] = t.y + r;
      aabb[5] = t.z + r;
    }
  }

  private buildMirrorColliders(volume: VoxelVolume, rigidBody: RAPIER.RigidBody): number[] {
    const cuboids = mergeSolidCuboids(volume, this.materials);
    const handles: number[] = [];
    for (const c of cuboids) {
      const desc = RAPIER.ColliderDesc.cuboid(c.halfX, c.halfY, c.halfZ)
        .setTranslation(c.centerX, c.centerY, c.centerZ)
        .setFriction(0.8)
        .setRestitution(0.1);
      const col = this.physicsWorld.createCollider(desc, rigidBody);
      handles.push(col.handle);
    }
    return handles;
  }

  private wakeBodiesInWorldAabb(
    aabb: readonly [number, number, number, number, number, number],
  ): void {
    const pad = 0.6;
    const minX = aabb[0] - pad;
    const minY = aabb[1] - pad;
    const minZ = aabb[2] - pad;
    const maxX = aabb[3] + pad;
    const maxY = aabb[4] + pad;
    const maxZ = aabb[5] + pad;
    for (const rec of this.bodies.values()) {
      const b = rec.publicBody.worldAabb;
      if (b[3] < minX || b[0] > maxX || b[4] < minY || b[1] > maxY || b[5] < minZ || b[2] > maxZ) {
        continue;
      }
      rec.rigidBody.wakeUp();
    }
  }
}
