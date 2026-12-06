import { beforeAll, describe, expect, it } from 'vitest';
import {
  carveDestructionSphere,
  fillBox,
  initPhysicsEngine,
  MaterialRegistry,
  PresentationPhysicsWorld,
  SimulationWorld,
  VoxelVolume,
} from '../src/index.ts';

const INDESTRUCTIBLE_WALL_ID = 200;

function createTestRegistry(): MaterialRegistry {
  const reg = new MaterialRegistry(true);
  reg.register({
    id: INDESTRUCTIBLE_WALL_ID,
    name: 'reinforced_concrete',
    textureLayer: 0,
    uvScaleMeters: 1,
    albedo: [0.5, 0.5, 0.5],
    roughness: 0.9,
    metallic: 0,
    emissive: [0, 0, 0],
    density: 2600,
    durability: 1000,
    penetrationDecay: Number.POSITIVE_INFINITY,
    destructible: false,
  });
  return reg;
}

describe('ignoreDestructible carving and PresentationPhysicsWorld', () => {
  beforeAll(async () => {
    await initPhysicsEngine();
  });

  it('keeps non-destructible wall intact by default and breaches + detaches severed pieces with ignoreDestructible', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32 });
    const reg = createTestRegistry();
    // Floor at y=0..1 and vertical reinforced pillar x=12..19, y=2..26, z=12..19
    fillBox(vol, 0, 0, 0, 31, 1, 31, INDESTRUCTIBLE_WALL_ID);
    fillBox(vol, 12, 2, 12, 19, 26, 19, INDESTRUCTIBLE_WALL_ID);

    const normal = carveDestructionSphere(vol, reg, 1.6, 1.4, 1.6, 0.85, {
      power: 200,
      groundAnchorAtYZero: true,
    });
    expect(normal.carvedCount).toBe(0);
    expect(vol.getVoxel(16, 14, 16)).toBe(INDESTRUCTIBLE_WALL_ID);

    const forced = carveDestructionSphere(vol, reg, 1.6, 1.4, 1.6, 0.85, {
      power: 100,
      groundAnchorAtYZero: true,
      ignoreDestructible: true,
    });
    expect(forced.carvedCount).toBeGreaterThan(0);
    expect(vol.getVoxel(16, 14, 16)).toBe(0);
    // Upper section severed from y=0 detaches as a dynamic island while the base stays anchored
    expect(forced.detachedIslands.length).toBeGreaterThanOrEqual(1);
    expect(vol.getVoxel(16, 2, 16)).toBe(INDESTRUCTIBLE_WALL_ID);
  });

  it('skips solver steps when empty and stops bodies on voxel floor and stepped ramp without tunneling', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 24, sizeZ: 32 });
    // Floor at y=0..1 (0..0.2m) and stepped ramp rising along +Z
    fillBox(vol, 0, 0, 0, 31, 1, 31, 1);
    for (let step = 0; step < 8; step++) {
      fillBox(vol, 8, 2, 10 + step, 22, 2 + step, 10 + step, 1);
    }

    const pres = new PresentationPhysicsWorld({ staticVolume: vol });
    try {
      expect(pres.step(1 / 60)).toBe(false);

      const bodyId = pres.createBody({
        position: [1.5, 1.4, 1.4],
        halfExtents: [0.12, 0.12, 0.12],
        linearVelocity: [0, -6, 0],
      });
      expect(pres.bodyCount).toBe(1);
      expect(pres.stepFixed()).toBe(true);
      expect(pres.staticColliderBrickCount).toBeGreaterThan(0);

      for (let i = 0; i < 120; i++) {
        pres.stepFixed();
      }

      const pos: [number, number, number] = [0, 0, 0];
      const rot: [number, number, number, number] = [0, 0, 0, 1];
      expect(pres.getBodyTransform(bodyId, pos, rot)).toBe(true);
      // Must rest above the floor (y=0.2m) and ramp without tunneling below y=0.2m
      expect(pos[1]).toBeGreaterThan(0.25);

      pres.removeBody(bodyId);
      expect(pres.bodyCount).toBe(0);
      expect(pres.step(1 / 60)).toBe(false);
    } finally {
      pres.dispose();
    }
  });

  it('maintains articulated joint distance under impulse and mirrors falling SimulationWorld bodies', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32 });
    const reg = new MaterialRegistry(true);
    fillBox(vol, 0, 0, 0, 31, 1, 31, 1);

    const sim = new SimulationWorld({ staticVolume: vol, materials: reg });
    const pres = new PresentationPhysicsWorld({ staticVolume: vol });
    try {
      const upper = pres.createBody({
        position: [1.6, 1.1, 1.6],
        halfExtents: [0.15, 0.2, 0.12],
        mass: 15,
      });
      const lower = pres.createBody({
        position: [1.6, 0.65, 1.6],
        halfExtents: [0.09, 0.2, 0.09],
        mass: 6,
      });
      const head = pres.createBody({
        position: [1.6, 1.52, 1.6],
        halfExtents: [0.14, 0.14, 0.14],
        mass: 5,
      });
      const neckJoint = pres.createJoint({
        type: 'spherical',
        bodyA: upper,
        bodyB: head,
        anchorA: [0, 0.22, 0],
        anchorB: [0, -0.2, 0],
      });
      expect(neckJoint).not.toBeNull();
      const jointId = pres.createJoint({
        type: 'revolute',
        bodyA: upper,
        bodyB: lower,
        anchorA: [0, -0.22, 0],
        anchorB: [0, 0.22, 0],
        axis: [1, 0, 0],
        limits: [-1.4, 0.1],
        damping: 2,
      });
      expect(jointId).not.toBeNull();

      pres.applyImpulse(upper, [0, 0, -25]);
      for (let i = 0; i < 60; i++) {
        pres.stepFixed();
      }

      const pA: [number, number, number] = [0, 0, 0];
      const rA: [number, number, number, number] = [0, 0, 0, 1];
      const pB: [number, number, number] = [0, 0, 0];
      const rB: [number, number, number, number] = [0, 0, 0, 1];
      pres.getBodyTransform(upper, pA, rA);
      pres.getBodyTransform(lower, pB, rB);
      const dist = Math.hypot(pA[0] - pB[0], pA[1] - pB[1], pA[2] - pB[2]);
      // Anchors are 0.22 + 0.22 = 0.44m apart; joint must keep bodies connected
      expect(dist).toBeLessThan(0.65);

      // Spawn a falling dynamic voxel slab directly above a resting presentation body
      const resting = pres.createBody({
        position: [2.4, 0.35, 2.4],
        halfExtents: [0.1, 0.1, 0.1],
        mass: 2,
      });
      const slabVol = new VoxelVolume({ sizeX: 8, sizeY: 4, sizeZ: 8 });
      fillBox(slabVol, 0, 0, 0, 7, 3, 7, 1);
      const dyn = sim.spawnDynamicVolume(slabVol, [2.0, 1.2, 2.0]);
      expect(dyn).not.toBeNull();

      for (let i = 0; i < 45; i++) {
        sim.stepFixed();
        pres.syncDynamicVoxelBodies(sim.getDynamicBodies());
        pres.stepFixed();
      }
      expect(pres.mirrorBodyCount).toBe(1);
      const beforeMirror = pres.getBodyTransform(resting, pA, rA);
      expect(beforeMirror).toBe(true);
      expect(pA[1]).toBeGreaterThan(0.15);
    } finally {
      pres.dispose();
      sim.dispose();
    }
  });

  it('teleports kinematic mirrors while idle so a later spawn in the cleared path is not launched', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32 });
    const reg = new MaterialRegistry(true);
    fillBox(vol, 0, 0, 0, 31, 1, 31, 1);

    const sim = new SimulationWorld({ staticVolume: vol, materials: reg });
    const pres = new PresentationPhysicsWorld({ staticVolume: vol });
    try {
      // Spawn a falling wall slab high above the floor while PresentationPhysicsWorld is idle (0 bodies)
      const slabVol = new VoxelVolume({ sizeX: 8, sizeY: 4, sizeZ: 8 });
      fillBox(slabVol, 0, 0, 0, 7, 3, 7, 1);
      const dyn = sim.spawnDynamicVolume(slabVol, [1.2, 2.2, 1.2]);
      expect(dyn).not.toBeNull();

      for (let i = 0; i < 60; i++) {
        sim.stepFixed();
        pres.syncDynamicVoxelBodies(sim.getDynamicBodies());
        expect(pres.step(1 / 60)).toBe(false);
      }
      expect(pres.mirrorBodyCount).toBe(1);

      // Now spawn a presentation body in the upper space the wall vacated (y=2.2m)
      const spawned = pres.createBody({
        position: [1.6, 2.2, 1.6],
        halfExtents: [0.12, 0.12, 0.12],
        mass: 5,
      });
      expect(pres.stepFixed()).toBe(true);

      const pos: [number, number, number] = [0, 0, 0];
      const rot: [number, number, number, number] = [0, 0, 0, 1];
      expect(pres.getBodyTransform(spawned, pos, rot)).toBe(true);
      // Should only experience gentle gravity (~0.003m drop in 1 step), never a kinematic sweep launch
      expect(Math.abs(pos[0] - 1.6)).toBeLessThan(0.05);
      expect(Math.abs(pos[2] - 1.6)).toBeLessThan(0.05);
      expect(pos[1]).toBeGreaterThan(2.0);
      expect(pos[1]).toBeLessThan(2.25);
    } finally {
      pres.dispose();
      sim.dispose();
    }
  });
});
