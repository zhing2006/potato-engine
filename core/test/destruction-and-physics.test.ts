import { beforeAll, describe, expect, test } from 'vitest';
import {
  BUILTIN_MATERIAL_IDS,
  carveDestructionSphere,
  extractDisconnectedIslands,
  fillBox,
  initPhysicsEngine,
  MaterialRegistry,
  mergeBrickOccupancyCuboids,
  SimulationWorld,
  serializeVolumeBinary,
  VOXEL_SIZE_METERS,
  VoxelVolume,
} from '../src/index.ts';

function countSolidVoxels(vol: VoxelVolume): number {
  let n = 0;
  for (let z = 0; z < vol.sizeZ; z++) {
    for (let y = 0; y < vol.sizeY; y++) {
      for (let x = 0; x < vol.sizeX; x++) {
        if (vol.getVoxel(x, y, z) !== BUILTIN_MATERIAL_IDS.AIR) n++;
      }
    }
  }
  return n;
}

beforeAll(async () => {
  await initPhysicsEngine();
});

describe.concurrent('Teardown connectivity island splitting & Rapier rigid-body simulation', () => {
  test('keeps structure anchored while 1 pillar remains, then detaches into falling rigid body when last pillar breaks', () => {
    const vol = new VoxelVolume({ sizeX: 48, sizeY: 48, sizeZ: 32, chunkSize: 16 });
    // Bedrock floor y = 0..3 (top at 0.4m)
    fillBox(vol, 0, 0, 0, 47, 3, 31, BUILTIN_MATERIAL_IDS.CONCRETE);

    // Two slender 2x2-voxel pillars supporting an overhead slab at y = 16..18
    fillBox(vol, 12, 4, 14, 13, 15, 15, BUILTIN_MATERIAL_IDS.WOOD_PLANK); // Left pillar
    fillBox(vol, 28, 4, 14, 29, 15, 15, BUILTIN_MATERIAL_IDS.WOOD_PLANK); // Right pillar
    fillBox(vol, 10, 16, 12, 31, 18, 17, BUILTIN_MATERIAL_IDS.RED_BRICK); // Roof slab (396 voxels)

    const sim = new SimulationWorld({ staticVolume: vol });
    try {
      // 1. Sever ONLY the left pillar around (1.3m, 0.9m, 1.5m) -> right pillar still connects roof to bedrock!
      const firstHit = sim.applyExplosionOrImpact(1.3, 0.9, 1.5, 0.35, { power: 200 });
      expect(firstHit.totalCarved).toBeGreaterThan(0);
      expect(firstHit.spawnedBodyIds.length).toBe(0);
      expect(sim.getDynamicBodies().length).toBe(0);

      // 2. Sever the remaining right pillar around (2.9m, 0.9m, 1.5m) -> entire roof slab detaches!
      const secondHit = sim.applyExplosionOrImpact(2.9, 0.9, 1.5, 0.35, { power: 200 });
      expect(secondHit.spawnedBodyIds.length).toBe(1);
      expect(sim.getDynamicBodies().length).toBe(1);

      const detached = sim.getDynamicBodies()[0];
      // Roof voxels were cut out of static world
      expect(vol.getVoxel(20, 17, 14)).toBe(BUILTIN_MATERIAL_IDS.AIR);
      const initialY = detached.position[1];

      // 3. Advance deterministic 60Hz steps -> slab falls under gravity and collides with static floor!
      for (let i = 0; i < 60; i++) {
        sim.stepFixed();
      }
      expect(detached.position[1]).toBeLessThan(initialY - 0.5);
      expect(detached.position[1]).toBeGreaterThan(0.15); // Stopped by on-demand static floor collider!

      // 4. Unified raycastAll hits the fallen DynamicVoxelBody in world space
      const bodyCenterX = (detached.worldAabb[0] + detached.worldAabb[3]) * 0.5;
      const bodyCenterZ = (detached.worldAabb[2] + detached.worldAabb[5]) * 0.5;
      const rayHit = sim.raycastAll(bodyCenterX, 4.0, bodyCenterZ, 0, -1, 0, 10);
      expect(rayHit).not.toBeNull();
      expect(rayHit!.entityId).toBe(detached.entityId);

      // 5. Secondary blast on fallen slab carves voxels and records deterministic snapshot
      const prevRev = detached.meshRevision;
      const secondary = sim.applyExplosionOrImpact(
        rayHit!.hitPointMeters[0],
        rayHit!.hitPointMeters[1],
        rayHit!.hitPointMeters[2],
        0.3,
        { power: 220 },
      );
      expect(secondary.totalCarved).toBeGreaterThan(0);
      expect(detached.meshRevision).toBeGreaterThan(prevRev);

      const snap = sim.takeSnapshot();
      expect(snap.tick).toBe(60);
      expect(snap.rapierSnapshot.byteLength).toBeGreaterThan(0);

      // Verify sub-tick accumulator + pendingEvents + monotonic meshRevision survive snapshot rollback
      sim.update(0.01, 4); // +10ms (< 16.67ms, 0 steps)
      const snapWithSubTick = sim.takeSnapshot();
      expect(snapWithSubTick.pendingEvents.length).toBeGreaterThan(0);

      // Mutate dynamic body & static world further, advancing meshRevision past the snapshot value
      const idBeforeMut = sim.spawnDynamicVolume(
        (() => {
          const tiny = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8, chunkSize: 16 });
          fillBox(tiny, 0, 0, 0, 1, 1, 1, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
          return tiny;
        })(),
        [0.5, 3.0, 0.5],
      )!.entityId;
      sim.applyExplosionOrImpact(0.5, 0.3, 0.5, 0.35, { power: 240 });
      const revAfterPostSnapEdit = detached.meshRevision;
      expect(vol.getVoxel(5, 3, 5)).toBe(BUILTIN_MATERIAL_IDS.AIR);
      sim.consumeEvents();

      sim.restoreSnapshot(snapWithSubTick);
      expect(sim.tick).toBe(60);
      expect(sim.getDynamicBodies().length).toBe(1);
      expect(sim.getDynamicBodies()[0].meshRevision).toBeGreaterThan(revAfterPostSnapEdit);
      expect(sim.consumeEvents().length).toBe(snapWithSubTick.pendingEvents.length);
      expect(vol.getVoxel(5, 3, 5)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE); // static crater rolled back!
      expect(vol.getVoxel(20, 17, 14)).toBe(BUILTIN_MATERIAL_IDS.AIR); // original roof cut preserved!

      // Adding another 10ms after restoring a 10ms accumulator must advance exactly 1 tick!
      expect(sim.update(0.01, 4)).toBe(1);
      expect(sim.tick).toBe(61);

      const idAfterRestore = sim.spawnDynamicVolume(
        (() => {
          const tiny = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8, chunkSize: 16 });
          fillBox(tiny, 0, 0, 0, 1, 1, 1, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
          return tiny;
        })(),
        [0.5, 3.0, 0.5],
      )!.entityId;
      expect(idAfterRestore).toBe(idBeforeMut);
    } finally {
      sim.dispose();
    }
  });

  test('moveCharacter converges to contact surface at low FPS so grounded stays true and dynamic micro-debris spawns particles', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 24, sizeZ: 32, chunkSize: 16 });
    // Floor top at y = 0.4m
    fillBox(vol, 0, 0, 0, 31, 3, 31, BUILTIN_MATERIAL_IDS.CONCRETE);

    const sim = new SimulationWorld({ staticVolume: vol });
    try {
      // Character bottom starts 2cm above floor (0.42m), falling at -0.9m/s over 20 FPS dt=0.05s (-4.5cm)
      const move = sim.moveCharacter(
        { centerX: 1.5, centerY: 1.22, centerZ: 1.5, halfX: 0.25, halfY: 0.8, halfZ: 0.25 },
        0,
        -0.9,
        0,
        0.05,
      );
      expect(move.grounded).toBe(true);
      expect(move.centerY - 0.8).toBeCloseTo(0.4, 2);

      // Dynamic body with tiny detachable tip (<= 8 voxels) must spawn micro-debris particles on secondary carve
      const bar = new VoxelVolume({ sizeX: 16, sizeY: 8, sizeZ: 8, chunkSize: 16 });
      fillBox(bar, 0, 0, 0, 9, 2, 2, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
      fillBox(bar, 10, 1, 1, 11, 1, 1, BUILTIN_MATERIAL_IDS.RED_BRICK); // 2-voxel micro tip
      sim.spawnDynamicVolume(bar, [1.0, 1.5, 1.0]);

      const beforeDebris = sim.debrisParticles.length;
      sim.applyExplosionOrImpact(1.9, 1.65, 1.15, 0.22, { power: 220 });
      expect(sim.debrisParticles.length).toBeGreaterThan(beforeDebris);
    } finally {
      sim.dispose();
    }
  });

  test('invalidates cached static colliders of detached roofs and drops excess fixed-step backlog', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 40, sizeZ: 32, chunkSize: 16 });
    fillBox(vol, 0, 0, 0, 31, 3, 31, BUILTIN_MATERIAL_IDS.CONCRETE);
    // Single pillar y=4..21 supporting an elevated roof at y=22..24
    fillBox(vol, 14, 4, 14, 15, 21, 15, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    fillBox(vol, 10, 22, 10, 21, 24, 21, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const sim = new SimulationWorld({ staticVolume: vol });
    try {
      // Spawn a nearby dynamic crate at roof height so syncOnDemandStaticColliders caches the roof's static colliders beforehand!
      const crate = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8, chunkSize: 16 });
      fillBox(crate, 0, 0, 0, 2, 2, 2, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
      sim.spawnDynamicVolume(crate, [1.5, 2.6, 1.5]);
      for (let i = 0; i < 6; i++) sim.stepFixed();

      // Sever pillar cleanly near mid-height -> roof detaches into a dynamic rigid body; its former static colliders MUST be cleared
      const res = sim.applyExplosionOrImpact(1.5, 1.2, 1.5, 0.4, { power: 220 });
      expect(res.spawnedBodyIds.length).toBe(1);
      const roof = sim.getDynamicBody(res.spawnedBodyIds[0])!;
      const startY = roof.position[1];

      for (let i = 0; i < 45; i++) sim.stepFixed();
      expect(roof.position[1]).toBeLessThan(startY - 0.6);

      // Sustained 10 FPS frames must not accumulate unbounded backlog
      for (let f = 0; f < 10; f++) {
        expect(sim.update(0.1, 4)).toBe(4);
      }
      // Once back to 60 FPS, a single 1/60s frame must run at most 1 step (no fast-forward burst!)
      expect(sim.update(1 / 60, 4)).toBeLessThanOrEqual(1);
    } finally {
      sim.dispose();
    }
  });

  test('dynamic body splitting into an oversized chunk and a smaller chunk still detaches the smaller chunk', () => {
    const dynVol = new VoxelVolume({ sizeX: 24, sizeY: 8, sizeZ: 8, chunkSize: 16 });
    // Large chunk (10x6x6 = 360 voxels > maxIslandVoxels=100) + small chunk (3x3x3 = 27 voxels) separated at x=12
    fillBox(dynVol, 0, 0, 0, 9, 5, 5, BUILTIN_MATERIAL_IDS.CONCRETE);
    fillBox(dynVol, 13, 1, 1, 15, 3, 3, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const split = extractDisconnectedIslands(dynVol, 9, 0, 0, 13, 5, 5, {
      groundAnchorAtYZero: false,
      maxIslandVoxels: 100,
      microDebrisThreshold: 4,
    });

    expect(split.islands.length).toBe(1);
    expect(split.islands[0].voxelCount).toBe(27);
    expect(dynVol.getVoxel(14, 2, 2)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(dynVol.getVoxel(4, 2, 2)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
  });

  test('beam cut again right after losing its support splits into two bodies, each blast using its own debris threshold', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 16, chunkSize: 16 });
    fillBox(vol, 0, 0, 0, 31, 1, 15, BUILTIN_MATERIAL_IDS.CONCRETE);
    // Single 1-voxel pillar (y = 2..9) under the middle-left of a 9-voxel beam (x = 8..16, y = 10)
    fillBox(vol, 10, 2, 8, 10, 9, 8, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    fillBox(vol, 8, 10, 8, 16, 10, 8, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const sim = new SimulationWorld({ staticVolume: vol });
    try {
      // 1. Remove only the pillar voxel right under the beam; the whole 9-voxel beam (> threshold 8) becomes one body
      const first = sim.applyExplosionOrImpact(1.05, 0.95, 0.85, 0.05, {
        power: 1e6,
        microDebrisThreshold: 8,
        exposeDamagedCrust: false,
      });
      expect(first.spawnedBodyIds.length).toBe(1);
      const beam = sim.getDynamicBody(first.spawnedBodyIds[0])!;
      expect(countSolidVoxels(beam.volume)).toBe(9);

      // 2. Immediately cut the beam's centre voxel with threshold 2: the larger half stays in the original body,
      // the other 4-voxel half (> 2) becomes a second body instead of dissolving under the first blast's threshold
      const second = sim.applyExplosionOrImpact(
        beam.position[0] + 0.45,
        beam.position[1] + 0.05,
        beam.position[2] + 0.05,
        0.05,
        { power: 1e6, microDebrisThreshold: 2, exposeDamagedCrust: false },
      );
      expect(second.totalCarved).toBe(1);
      expect(second.spawnedBodyIds.length).toBe(1);
      expect(sim.getDynamicBodies().length).toBe(2);
      expect(countSolidVoxels(beam.volume)).toBe(4);
      expect(countSolidVoxels(sim.getDynamicBody(second.spawnedBodyIds[0])!.volume)).toBe(4);
    } finally {
      sim.dispose();
    }
  });

  test('batchEdit yields the same voxels as per-voxel edits and still reclaims fully cleared bricks', () => {
    const build = () => {
      const v = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 16, chunkSize: 16 });
      fillBox(v, 0, 0, 0, 31, 7, 15, BUILTIN_MATERIAL_IDS.CONCRETE);
      fillBox(v, 3, 8, 3, 20, 11, 9, BUILTIN_MATERIAL_IDS.RED_BRICK);
      return v;
    };
    const edit = (v: VoxelVolume) => {
      // Clears brick (1,0,0) completely, half of brick (2,0,0), and repaints part of the brick slab above
      for (let z = 0; z < 8; z++) {
        for (let y = 0; y < 8; y++) {
          for (let x = 8; x < 20; x++) v.setVoxel(x, y, z, BUILTIN_MATERIAL_IDS.AIR);
        }
      }
      for (let x = 3; x <= 20; x++) v.setVoxel(x, 9, 5, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    };

    const plain = build();
    edit(plain);
    const batched = build();
    batched.batchEdit(() => edit(batched));

    expect(serializeVolumeBinary(batched)).toEqual(serializeVolumeBinary(plain));
    expect(batched.estimateMemoryBytes()).toBe(plain.estimateMemoryBytes());
    expect(batched.isMacroNonEmpty(0, 0, 0)).toBe(plain.isMacroNonEmpty(0, 0, 0));
  });

  test('a ragged carve reaches past and falls short of its radius within the roughness, the same way for a seed', () => {
    const registry = new MaterialRegistry(true);
    const radiusVox = 12;
    const roughness = 0.4;
    const carve = (seed: number) => {
      const v = new VoxelVolume({ sizeX: 48, sizeY: 48, sizeZ: 48, chunkSize: 16 });
      fillBox(v, 0, 0, 0, 47, 47, 47, BUILTIN_MATERIAL_IDS.RED_BRICK);
      carveDestructionSphere(v, registry, 2.4, 2.4, 2.4, radiusVox * VOXEL_SIZE_METERS, {
        power: 1e6,
        exposeDamagedCrust: false,
        checkConnectivity: false,
        roughness,
        roughnessSeed: seed,
      });
      return v;
    };
    const a = carve(7);
    let farthestCarved = 0;
    let nearestKept = Number.POSITIVE_INFINITY;
    for (let z = 0; z < 48; z++) {
      for (let y = 0; y < 48; y++) {
        for (let x = 0; x < 48; x++) {
          const d = Math.hypot(x + 0.5 - 24, y + 0.5 - 24, z + 0.5 - 24);
          if (a.getVoxel(x, y, z) === BUILTIN_MATERIAL_IDS.AIR)
            farthestCarved = Math.max(farthestCarved, d);
          else nearestKept = Math.min(nearestKept, d);
        }
      }
    }
    // Bulges beyond the clean sphere and bites inside it, never past the roughness either way
    expect(farthestCarved).toBeGreaterThan(radiusVox * 1.15);
    expect(farthestCarved).toBeLessThanOrEqual(radiusVox * (1 + roughness));
    expect(nearestKept).toBeLessThan(radiusVox * 0.85);
    expect(nearestKept).toBeGreaterThanOrEqual(radiusVox * (1 - roughness));
    expect(serializeVolumeBinary(carve(7))).toEqual(serializeVolumeBinary(a));
    expect(serializeVolumeBinary(carve(8))).not.toEqual(serializeVolumeBinary(a));
  });

  test('a carve reports each material it removed, once, and none it only came near', () => {
    const registry = new MaterialRegistry(true);
    const v = new VoxelVolume({ sizeX: 48, sizeY: 48, sizeZ: 48, chunkSize: 16 });
    fillBox(v, 0, 0, 0, 47, 47, 47, BUILTIN_MATERIAL_IDS.RED_BRICK);
    // A plank inside the 1.2 m sphere at the centre, concrete well outside it
    fillBox(v, 22, 22, 22, 25, 25, 25, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    fillBox(v, 0, 0, 0, 3, 3, 3, BUILTIN_MATERIAL_IDS.CONCRETE);
    const res = carveDestructionSphere(v, registry, 2.4, 2.4, 2.4, 1.2, {
      power: 1e6,
      exposeDamagedCrust: false,
      checkConnectivity: false,
    });
    expect([...res.carvedMaterials].sort((x, y) => x - y)).toEqual(
      [BUILTIN_MATERIAL_IDS.RED_BRICK, BUILTIN_MATERIAL_IDS.WOOD_PLANK].sort((x, y) => x - y),
    );
  });

  test('mergeBrickOccupancyCuboids produces non-overlapping cuboids whose union exactly equals the 8x8x8 occupancy mask', () => {
    const occ = new Uint8Array(512);
    // Construct a cratered L-shape + floating corner voxel + thin 1-voxel floor slab
    for (let z = 0; z < 8; z++) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          const isFloor = y === 0;
          const isWallX = x <= 1 && y <= 5 && z <= 6;
          const isWallZ = z <= 1 && y <= 4 && x <= 5;
          const isCrater = (x - 1) ** 2 + (y - 3) ** 2 + (z - 2) ** 2 <= 2;
          const isIsolated = x === 7 && y === 7 && z === 7;
          if (((isFloor || isWallX || isWallZ) && !isCrater) || isIsolated) {
            occ[x | (y << 3) | (z << 6)] = 1;
          }
        }
      }
    }
    const inputCopy = occ.slice();
    const cuboids = mergeBrickOccupancyCuboids(occ);
    expect(occ).toEqual(inputCopy); // must not mutate caller input
    expect(cuboids.length).toBeGreaterThan(0);

    const covered = new Uint8Array(512);
    for (const c of cuboids) {
      const x0 = Math.round((c.centerX - c.halfX) / VOXEL_SIZE_METERS);
      const x1 = Math.round((c.centerX + c.halfX) / VOXEL_SIZE_METERS);
      const y0 = Math.round((c.centerY - c.halfY) / VOXEL_SIZE_METERS);
      const y1 = Math.round((c.centerY + c.halfY) / VOXEL_SIZE_METERS);
      const z0 = Math.round((c.centerZ - c.halfZ) / VOXEL_SIZE_METERS);
      const z1 = Math.round((c.centerZ + c.halfZ) / VOXEL_SIZE_METERS);
      expect(x0).toBeGreaterThanOrEqual(0);
      expect(x1).toBeLessThanOrEqual(8);
      expect(y0).toBeGreaterThanOrEqual(0);
      expect(y1).toBeLessThanOrEqual(8);
      expect(z0).toBeGreaterThanOrEqual(0);
      expect(z1).toBeLessThanOrEqual(8);
      for (let z = z0; z < z1; z++) {
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const idx = x | (y << 3) | (z << 6);
            expect(covered[idx]).toBe(0); // strictly non-overlapping
            covered[idx] = 1;
          }
        }
      }
    }
    expect(covered).toEqual(occ);
  });

  test('clearVoxelsBatch and populateVoxelsBatch match per-voxel setVoxel across voxels, macroMask, dirty chunks, and GPU sync state', () => {
    const sortNums = (arr: number[]) => [...arr].sort((a, b) => a - b);
    const makeBase = () => {
      const v = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32, chunkSize: 16 });
      // Solid brick (0,0,0), solid brick (1,0,0), mixed brick across chunk boundary x=15..16, and upper slab
      fillBox(v, 0, 0, 0, 15, 7, 15, BUILTIN_MATERIAL_IDS.CONCRETE);
      fillBox(v, 12, 8, 12, 23, 17, 23, BUILTIN_MATERIAL_IDS.RED_BRICK);
      v.consumeDirtyChunks();
      v.consumeGpuSyncDirty();
      return v;
    };

    // 1. clearVoxelsBatch: clear full solid brick (0,0,0), partial solid brick (1,0,0), and chunk-boundary voxels x=15,16
    const clearXs: number[] = [];
    const clearYs: number[] = [];
    const clearZs: number[] = [];
    for (let z = 0; z < 8; z++) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 11; x++) {
          clearXs.push(x);
          clearYs.push(y);
          clearZs.push(z);
        }
      }
    }
    for (let y = 8; y <= 17; y++) {
      clearXs.push(15, 16, 16); // includes duplicate coordinate
      clearYs.push(y, y, y);
      clearZs.push(15, 16, 16);
    }

    const refClear = makeBase();
    refClear.batchEdit(() => {
      for (let i = 0; i < clearXs.length; i++) {
        refClear.setVoxel(clearXs[i], clearYs[i], clearZs[i], BUILTIN_MATERIAL_IDS.AIR);
      }
    });
    const batchClear = makeBase();
    batchClear.clearVoxelsBatch(clearXs, clearYs, clearZs, clearXs.length);

    expect(serializeVolumeBinary(batchClear)).toEqual(serializeVolumeBinary(refClear));
    expect(batchClear.macroMask).toEqual(refClear.macroMask);
    expect(sortNums(batchClear.consumeDirtyChunks())).toEqual(
      sortNums(refClear.consumeDirtyChunks()),
    );
    const refClearGpu = refClear.consumeGpuSyncDirty();
    const batchClearGpu = batchClear.consumeGpuSyncDirty();
    expect(sortNums(batchClearGpu.dirtyBrickIndices)).toEqual(
      sortNums(refClearGpu.dirtyBrickIndices),
    );
    expect(sortNums(batchClearGpu.dirtyBrickSlots)).toEqual(sortNums(refClearGpu.dirtyBrickSlots));
    expect(sortNums(batchClearGpu.dirtyMacroIndices)).toEqual(
      sortNums(refClearGpu.dirtyMacroIndices),
    );

    // 2. populateVoxelsBatch: build an island with uniform solid brick collapse + mixed boundary bricks + offset
    const popXs: number[] = [];
    const popYs: number[] = [];
    const popZs: number[] = [];
    const popMats: number[] = [];
    const offX = 10;
    const offY = 5;
    const offZ = 7;
    // Full uniform brick [0..7, 0..7, 0..7] -> must collapse to CELL_SOLID
    for (let z = 0; z < 8; z++) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          popXs.push(x + offX);
          popYs.push(y + offY);
          popZs.push(z + offZ);
          popMats.push(BUILTIN_MATERIAL_IDS.CONCRETE);
        }
      }
    }
    // Mixed brick straddling chunk boundary x=15..16
    for (let x = 8; x <= 18; x++) {
      popXs.push(x + offX);
      popYs.push(3 + offY);
      popZs.push(15 + offZ);
      popMats.push(x % 2 === 0 ? BUILTIN_MATERIAL_IDS.RED_BRICK : BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    }

    const refPop = new VoxelVolume({ sizeX: 24, sizeY: 16, sizeZ: 24, chunkSize: 16 });
    refPop.batchEdit(() => {
      for (let i = 0; i < popXs.length; i++) {
        refPop.setVoxel(popXs[i] - offX, popYs[i] - offY, popZs[i] - offZ, popMats[i]);
      }
    });
    const batchPop = new VoxelVolume({ sizeX: 24, sizeY: 16, sizeZ: 24, chunkSize: 16 });
    batchPop.populateVoxelsBatch(popXs, popYs, popZs, popMats, popXs.length, -offX, -offY, -offZ);

    expect(serializeVolumeBinary(batchPop)).toEqual(serializeVolumeBinary(refPop));
    expect(batchPop.macroMask).toEqual(refPop.macroMask);
    expect(sortNums(batchPop.consumeDirtyChunks())).toEqual(sortNums(refPop.consumeDirtyChunks()));
    const refPopGpu = refPop.consumeGpuSyncDirty();
    const batchPopGpu = batchPop.consumeGpuSyncDirty();
    expect(sortNums(batchPopGpu.dirtyBrickIndices)).toEqual(sortNums(refPopGpu.dirtyBrickIndices));
    expect(sortNums(batchPopGpu.dirtyBrickSlots)).toEqual(sortNums(refPopGpu.dirtyBrickSlots));
    expect(sortNums(batchPopGpu.dirtyMacroIndices)).toEqual(sortNums(refPopGpu.dirtyMacroIndices));
  });

  test('evicts far static brick colliders via bitset sweep while retaining bricks near bodies and preserving snapshot determinism', () => {
    const makeStaticFloor = () => {
      const vol = new VoxelVolume({ sizeX: 160, sizeY: 8, sizeZ: 160, chunkSize: 32 });
      fillBox(vol, 0, 0, 0, 159, 7, 159, BUILTIN_MATERIAL_IDS.CONCRETE);
      return vol;
    };

    const simA = new SimulationWorld({ staticVolume: makeStaticFloor(), gravityY: 0 });
    const simB = new SimulationWorld({ staticVolume: makeStaticFloor(), gravityY: 0 });
    try {
      // Spawn upward-moving bodies across the floor so tick 1 caches >256 floor bricks,
      // plus one stationary anchor body near (1.6, 1.2, 1.6) whose surrounding bricks must be retained.
      const coords = [1.6, 4.4, 7.2, 10.0, 12.8, 15.2];
      for (const z of coords) {
        for (const x of coords) {
          const tiny = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8, chunkSize: 16 });
          tiny.setVoxel(0, 0, 0, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
          const velY = x === 1.6 && z === 1.6 ? 0 : 20;
          simA.spawnDynamicVolume(tiny, [x, 1.2, z], [0, 0, 0, 1], [0, velY, 0]);
        }
      }

      for (let t = 0; t < 59; t++) {
        simA.stepFixed();
      }
      const beforeEvict = simA.takeSnapshot();
      expect(beforeEvict.staticBrickColliderEntries.length).toBeGreaterThan(256);

      // Snapshot right before tick 60 and verify both paths perform identical single-tick bitset eviction
      simB.restoreSnapshot(beforeEvict);
      simA.stepFixed();
      simB.stepFixed();

      const afterA = simA.takeSnapshot();
      const afterB = simB.takeSnapshot();
      expect(afterA.staticBrickColliderEntries.length).toBeGreaterThan(0);
      expect(afterA.staticBrickColliderEntries.length).toBeLessThan(80);
      expect(afterB.staticBrickColliderEntries).toEqual(afterA.staticBrickColliderEntries);
      expect(afterB.rapierSnapshot).toEqual(afterA.rapierSnapshot);
    } finally {
      simA.dispose();
      simB.dispose();
    }
  });

  test('protects indestructible structural skeletons from carving/crust replacement and anchors attached wall panels', () => {
    const registry = new MaterialRegistry(true);
    const INDESTRUCTIBLE_BEAM = 101;
    registry.register({
      id: INDESTRUCTIBLE_BEAM,
      name: 'indestructible_beam',
      textureLayer: 4,
      uvScaleMeters: 1.0,
      albedo: [0.3, 0.32, 0.35],
      roughness: 0.4,
      metallic: 0.8,
      emissive: [0, 0, 0],
      density: 7800,
      durability: 10, // Low durability proves destructible:false overrides durability checks
      penetrationDecay: Number.POSITIVE_INFINITY,
      destructible: false,
      damagedMaterialId: BUILTIN_MATERIAL_IDS.DAMAGED_CORE,
    });

    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 16, chunkSize: 16 });
    // Indestructible floating steel beam at y = 16 (not touching y = 0!)
    fillBox(vol, 4, 16, 7, 24, 17, 8, INDESTRUCTIBLE_BEAM);
    // Destructible brick wall hanging from the beam (y = 6..15)
    fillBox(vol, 8, 6, 7, 20, 15, 8, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const sim = new SimulationWorld({ staticVolume: vol, materials: registry });
    try {
      // 1. High-power blast centered right on the beam & upper wall: beam must stay 100% intact with no crust swap
      const blast1 = sim.applyExplosionOrImpact(1.4, 1.65, 0.75, 0.45, {
        power: 1e6,
        exposeDamagedCrust: true,
      });
      expect(blast1.totalCarved).toBeGreaterThan(0);
      for (let x = 4; x <= 24; x++) {
        expect(vol.getVoxel(x, 16, 7)).toBe(INDESTRUCTIBLE_BEAM);
        expect(vol.getVoxel(x, 17, 7)).toBe(INDESTRUCTIBLE_BEAM);
      }
      // Remaining brick still connected to the indestructible beam must stay anchored (no detached body yet)
      expect(sim.getDynamicBodies().length).toBe(0);

      // 2. Slice a horizontal cut across the entire wall at y = 11..13 (passing a custom anchor callback
      // to verify destructible:false beams remain anchored in union with custom anchors)
      for (let x = 8; x <= 20; x += 2) {
        sim.applyExplosionOrImpact((x + 0.5) * VOXEL_SIZE_METERS, 1.2, 0.75, 0.22, {
          power: 1e6,
          exposeDamagedCrust: false,
          isAnchoredMaterial: () => false,
        });
      }
      expect(sim.getDynamicBodies().length).toBeGreaterThanOrEqual(1);
      // Top bricks touching beam at x=8..9, y=15 remain anchored in static world (chipped or intact, never detached)
      expect(vol.getVoxel(8, 15, 7)).not.toBe(BUILTIN_MATERIAL_IDS.AIR);
      expect(vol.getVoxel(20, 15, 7)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
      // Indestructible beam still completely untouched (never carved or converted to damaged crust)
      expect(vol.getVoxel(14, 16, 7)).toBe(INDESTRUCTIBLE_BEAM);

      // 3. Batch-restore carved voxels and verify raycast, voxel_restored event, interpolation alpha & body removal
      sim.consumeEvents();
      const restoreXs = [14, 14];
      const restoreYs = [12, 13];
      const restoreZs = [7, 7];
      const restoreMats = [BUILTIN_MATERIAL_IDS.RED_BRICK, BUILTIN_MATERIAL_IDS.RED_BRICK];
      sim.restoreStaticVoxelsBatch(restoreXs, restoreYs, restoreZs, restoreMats, 2);
      expect(vol.getVoxel(14, 12, 7)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
      const restoreEvents = sim.consumeEvents();
      expect(restoreEvents).toContainEqual({
        type: 'voxel_restored',
        tick: sim.tick,
        boundsVoxel: [14, 12, 7, 14, 13, 7],
        restoredCount: 2,
      });
      sim.setInterpolationAlpha(0.45);
      expect(sim.alpha).toBeCloseTo(0.45, 5);
      const hit = sim.raycastAll(1.45, 1.25, 0.1, 0, 0, 1, 5);
      expect(hit).not.toBeNull();
      expect(hit!.entityId).toBe(0);
      expect(hit!.materialId).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);

      for (const body of sim.getDynamicBodies()) {
        expect(sim.removeDynamicBody(body.entityId)).toBe(true);
      }
      expect(sim.getDynamicBodies().length).toBe(0);
    } finally {
      sim.dispose();
    }
  });

  test('raycastPenetration orders static and dynamic voxel bodies along the ray and decays energy across both', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 48, chunkSize: 16 });
    // Thin 2-voxel (20cm) wood plank wall at z = 10..11 (1.0m..1.2m), WOOD_PLANK penetrationDecay = 5/voxel
    fillBox(vol, 4, 2, 10, 12, 10, 11, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    // Backstop concrete wall at z = 34..35 (3.4m..3.6m), CONCRETE penetrationDecay = 22/voxel
    fillBox(vol, 4, 2, 34, 12, 10, 35, BUILTIN_MATERIAL_IDS.CONCRETE);

    const sim = new SimulationWorld({ staticVolume: vol, gravityY: 0 });
    try {
      // Spawn a 2-voxel-thick dynamic wood target chunk behind the static wood wall at z = 2.0m..2.2m
      const dynVol = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8, chunkSize: 16 });
      fillBox(dynVol, 0, 0, 0, 5, 5, 1, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
      const body = sim.spawnDynamicVolume(dynVol, [0.6, 0.4, 2.0], [0, 0, 0, 1])!;
      const bodyId = body.entityId;

      // Fire from z = 0.2m toward +Z with initialEnergy = 30, maxDistanceMeters = 10:
      // 1) Static wood wall (2 voxels * 5 = 10 energy spent) -> remaining 20
      // 2) Dynamic wood chunk (2 voxels * 5 = 10 energy spent) -> remaining 10
      // 3) Static concrete wall (penetrationDecay = 22/voxel -> 2 voxels = 44 > 10) -> stopped inside concrete
      const pen = sim.raycastPenetration(0.85, 0.65, 0.2, 0, 0, 1, 30, 10);
      expect(pen.segments.length).toBe(3);
      expect(pen.segments[0].entityId).toBe(0);
      expect(pen.segments[0].materialId).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
      expect(pen.segments[0].entryEnergyRatio).toBeCloseTo(1.0, 5);
      expect(pen.segments[0].exitEnergyRatio).toBeCloseTo(20 / 30, 4);

      expect(pen.segments[1].entityId).toBe(bodyId);
      expect(pen.segments[1].materialId).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
      expect(pen.segments[1].entryDistanceMeters).toBeGreaterThan(
        pen.segments[0].entryDistanceMeters + pen.segments[0].thicknessMeters,
      );
      expect(pen.segments[1].entryEnergyRatio).toBeCloseTo(20 / 30, 4);
      expect(pen.segments[1].exitEnergyRatio).toBeCloseTo(10 / 30, 4);

      expect(pen.segments[2].entityId).toBe(0);
      expect(pen.segments[2].materialId).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
      expect(pen.segments[2].entryDistanceMeters).toBeGreaterThan(
        pen.segments[1].entryDistanceMeters + pen.segments[1].thicknessMeters,
      );
      expect(pen.segments[2].entryEnergyRatio).toBeCloseTo(10 / 30, 4);
      expect(pen.segments[2].exitEnergyRatio).toBe(0);
      expect(pen.stopped).toBe(true);
    } finally {
      sim.dispose();
    }
  });
});
