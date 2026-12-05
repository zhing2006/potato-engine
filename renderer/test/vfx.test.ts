import { fillBox, VoxelVolume } from '@potato-engine/core';
import { describe, expect, test } from 'vitest';
import {
  compareLocalLights,
  LOCAL_LIGHT_FLOATS,
  type LocalLight,
  MAX_LOCAL_LIGHTS,
  packLocalLights,
} from '../src/gi/lumen-local-lights.ts';
import {
  brickMinimumDistances,
  CONNECTIVITY_UNITS_PER_CELL,
  CONNECTIVITY_UNREACHED,
  computeConnectivity,
} from '../src/vfx/connectivity.ts';
import { positionAt, selectDrawnVolumes, VfxSystem } from '../src/vfx/vfx-system.ts';
import { effectBoxOrigin, evaluateCurve, type VfxEffectDefinition } from '../src/vfx/vfx-types.ts';
import { slotSizeFor, VolumeAtlasAllocator } from '../src/vfx/volume-atlas.ts';
import { brickIntersectsShape, type VolumeRequest } from '../src/vfx/volume-renderer.ts';

function pack(lights: readonly LocalLight[]) {
  const data = new Float32Array(MAX_LOCAL_LIGHTS * LOCAL_LIGHT_FLOATS);
  const sources = new Int32Array(MAX_LOCAL_LIGHTS);
  const count = packLocalLights(lights, [0, 0, 0], data, sources);
  return { data, sources, count };
}

const fire = (gain: number, intensity = 2): LocalLight => ({
  type: 'point',
  positionMeters: [1, 1, 1],
  color: [1, 0.5, 0.2],
  intensity,
  rangeMeters: 5,
  gain,
});

describe.concurrent('Effect lights, volume atlas and effect paths', () => {
  test('a light whose gain alone changes is the same light to the GI, one whose intensity changes is not', () => {
    const before = pack([fire(1)]);
    expect(compareLocalLights(before, pack([fire(0.3)]))).toBe('same');
    expect(compareLocalLights(before, pack([fire(1, 3)]))).toBe('changed');
  });

  test('two flickering effect lights merged into one stay the same light to the GI from frame to frame', () => {
    const volume = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32 });
    const vfx = new VfxSystem();
    const torch = (color: [number, number, number]): VfxEffectDefinition => ({
      kind: 'volume',
      cellSize: 0.1,
      size: [8, 8, 8],
      origin: [0.5, 0, 0.5],
      shape: {
        type: 'sphere',
        center: [0, 0.4, 0],
        size: [0.3, 0, 0],
        up: [0, 1, 0],
        softness: 0.1,
      },
      extinction: 4,
      lifetime: { seconds: 4, loop: true, size: [], density: [], brightness: [] },
      light: { color, intensity: 2, rangeMeters: 4, flicker: { amplitude: 0.5, speed: 9 } },
    });
    // A metre apart, so they become one light, each flickering on its own
    vfx.play(torch([1, 0.5, 0.2]), { position: [1, 0.5, 1], startTime: 0, seed: 1 });
    vfx.play(torch([0.3, 0.5, 1]), { position: [2, 0.5, 1], startTime: 0, seed: 2 });
    const frame = (time: number) => {
      const { lights } = vfx.update(time, [0, 1, 0], { volume });
      expect(lights).toHaveLength(1);
      return { gain: lights[0].gain ?? 1, packed: pack(lights) };
    };
    const a = frame(1);
    const b = frame(1.37);
    expect(b.gain).not.toBeCloseTo(a.gain, 3);
    expect(compareLocalLights(a.packed, b.packed)).toBe('same');
    vfx.dispose();
  });

  test('the atlas splits large slots for small volumes and joins them back once all are free', () => {
    const atlas = new VolumeAtlasAllocator();
    const large = Array.from({ length: 8 }, () => atlas.allocate(64));
    expect(large.every((s) => s !== null)).toBe(true);
    expect(atlas.allocate(16)).toBeNull();

    // Free one 64-cell slot and fill it with 16-cell slots: exactly 64 of them fit
    atlas.release(large[3]!);
    const small = Array.from({ length: 65 }, () => atlas.allocate(16));
    expect(small.slice(0, 64).every((s) => s !== null)).toBe(true);
    expect(small[64]).toBeNull();
    const corners = new Set(small.slice(0, 64).map((s) => `${s!.x},${s!.y},${s!.z}`));
    expect(corners.size).toBe(64);

    // Once every small slot is free again the 64-cell slot is whole
    for (const s of small.slice(0, 64)) atlas.release(s!);
    expect(atlas.allocate(64)).toEqual(large[3]);
  });

  test('volumes that look largest get atlas room first, and the ones that no longer fit are left out', () => {
    const volume = (id: number, side: number, priority: number) => ({
      layer: {
        request: { id, dims: [side, side, side], growth: null } as unknown as VolumeRequest,
      },
      priority,
    });
    // Eight distant 64-cell fires fill the atlas on their own; played after them, a nearby explosion and a
    // small nearby puff must still be drawn
    const candidates = [
      ...Array.from({ length: 8 }, (_, i) => volume(i, 64, 0.1 + i * 0.01)),
      volume(100, 64, 2),
      volume(101, 32, 1.5),
    ];
    const ids = selectDrawnVolumes(candidates).map((r) => r.id);
    expect(ids.slice(0, 2)).toEqual([100, 101]);
    // The explosion and the puff leave room for six 64-cell fires (the puff takes one eighth of one)
    expect(ids.length).toBe(8);
    expect(ids).not.toContain(0);
    expect(ids).not.toContain(1);
  });

  test('a box takes the smallest slot its longest side fits', () => {
    expect(slotSizeFor([10, 16, 3])).toBe(16);
    expect(slotSizeFor([17, 2, 2])).toBe(32);
    expect(slotSizeFor([20, 64, 20])).toBe(64);
    expect(slotSizeFor([65, 1, 1])).toBeNull();
  });

  test('the closed-form path of a thrown block matches stepping its motion in small steps', () => {
    const start = { x0: 1, y0: 2, z0: 3, vx: 4, vy: 5, vz: -2 };
    for (const drag of [0, 1.5]) {
      const gravity = 9.8;
      let [x, y, z] = [start.x0, start.y0, start.z0];
      let [vx, vy, vz] = [start.vx, start.vy, start.vz];
      const dt = 1e-4;
      for (let t = 0; t < 0.8 - 1e-9; t += dt) {
        vx += -drag * vx * dt;
        vy += (-gravity - drag * vy) * dt;
        vz += -drag * vz * dt;
        x += vx * dt;
        y += vy * dt;
        z += vz * dt;
      }
      const out: [number, number, number] = [0, 0, 0];
      positionAt(start, 0.8, gravity, drag, out);
      expect(out[0]).toBeCloseTo(x, 2);
      expect(out[1]).toBeCloseTo(y, 2);
      expect(out[2]).toBeCloseTo(z, 2);
    }
  });

  test('curves hold their end values and interpolate between keys', () => {
    const curve = [
      [0.2, 1],
      [0.6, 3],
    ] as const;
    expect(evaluateCurve(curve, 0)).toBe(1);
    expect(evaluateCurve(curve, 0.4)).toBeCloseTo(2);
    expect(evaluateCurve(curve, 1)).toBe(3);
  });

  test('an effect box sits on whole cells of its own size around the point it is played at', () => {
    const big = effectBoxOrigin({ cellSize: 0.1, size: [40, 20, 40] }, [3.04, 1.0, -2.0]);
    expect(big).toEqual([10, 0, -40]);
    const small = effectBoxOrigin(
      { cellSize: 0.05, size: [10, 10, 10], origin: [0.5, 0, 0.5] },
      [1.0, 0.52, 1.0],
    );
    expect(small).toEqual([15, 10, 15]);
  });
});

describe.concurrent('Growth through connected air', () => {
  const box = (
    nx: number,
    ny: number,
    nz: number,
    isSolid: (x: number, y: number, z: number) => boolean,
  ) => {
    const solid = new Uint8Array(nx * ny * nz);
    for (let z = 0, i = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++, i++) solid[i] = isSolid(x, y, z) ? 1 : 0;
      }
    }
    return solid;
  };
  const at = (dims: readonly number[], x: number, y: number, z: number) =>
    x + dims[0] * (y + dims[1] * z);

  test('distances in open air stay within about a tenth of straight-line ones, so the front spreads round', () => {
    const dims = [24, 24, 24] as const;
    const dist = computeConnectivity({
      solid: box(24, 24, 24, () => false),
      dims,
      seed: [0, 0, 0],
      maxUnits: 5000,
    });
    for (const [x, y, z] of [
      [20, 0, 0],
      [14, 14, 0],
      [12, 12, 12],
      [20, 7, 3],
    ]) {
      const straight = Math.hypot(x, y, z) * CONNECTIVITY_UNITS_PER_CELL;
      expect(Math.abs(dist[at(dims, x, y, z)] - straight) / straight).toBeLessThan(0.12);
    }
  });

  test('a wall holds the growth back, a doorway lets it round, and a sealed room stays empty', () => {
    const dims = [30, 4, 30] as const;
    // Wall across x = 15 with a doorway at z 2..3; a sealed room in the far corner
    const solid = box(30, 4, 30, (x, _y, z) => {
      if (x === 15) return z < 2 || z > 3;
      const inRoomShell = x >= 22 && x <= 28 && z >= 22 && z <= 28;
      const inRoom = x >= 23 && x <= 27 && z >= 23 && z <= 27;
      return inRoomShell && !inRoom;
    });
    const dist = computeConnectivity({ solid, dims, seed: [5, 1, 20], maxUnits: 60000 });
    const behind = dist[at(dims, 20, 1, 20)];
    expect(behind).not.toBe(CONNECTIVITY_UNREACHED);
    // Round through the doorway, far longer than the 15 cells straight across
    expect(behind).toBeGreaterThan(30 * CONNECTIVITY_UNITS_PER_CELL);
    expect(dist[at(dims, 25, 1, 25)]).toBe(CONNECTIVITY_UNREACHED);
    expect(dist[at(dims, 15, 1, 20)]).toBe(CONNECTIVITY_UNREACHED);
  });

  test('nothing slips diagonally between voxels touching along an edge', () => {
    const dims = [12, 3, 12] as const;
    const dist = computeConnectivity({
      solid: box(12, 3, 12, (x, _y, z) => x === z),
      dims,
      seed: [8, 1, 2],
      maxUnits: 60000,
    });
    expect(dist[at(dims, 8, 1, 3)]).not.toBe(CONNECTIVITY_UNREACHED);
    expect(dist[at(dims, 2, 1, 8)]).toBe(CONNECTIVITY_UNREACHED);
  });

  test('the front stops at the limit, and each brick keeps its nearest cell', () => {
    const dims = [32, 8, 8] as const;
    const dist = computeConnectivity({
      solid: box(32, 8, 8, () => false),
      dims,
      seed: [0, 0, 0],
      maxUnits: 100,
    });
    expect(dist[at(dims, 10, 0, 0)]).toBe(100);
    expect(dist[at(dims, 11, 0, 0)]).toBe(CONNECTIVITY_UNREACHED);
    const bricks = brickMinimumDistances(dist, dims);
    expect(Array.from(bricks)).toEqual([0, 80, CONNECTIVITY_UNREACHED, CONNECTIVITY_UNREACHED]);
  });

  test('a growing volume refills when its wall is blown open, and the cells it gains fade in from then', () => {
    const volume = new VoxelVolume({ sizeX: 64, sizeY: 32, sizeZ: 64 });
    // A wall at x = 32 between the seed and the far side, taller than the box
    fillBox(volume, 32, 0, 0, 32, 31, 63, 7);
    const vfx = new VfxSystem();
    const definition: VfxEffectDefinition = {
      kind: 'volume',
      cellSize: 0.1,
      size: [48, 16, 48],
      origin: [0.5, 0, 0.5],
      shape: { type: 'sphere', center: [0, 0, 0], size: [3, 0, 0], up: [0, 1, 0], softness: 0.2 },
      extinction: 4,
      lifetime: { seconds: 30, size: [], density: [], brightness: [] },
      growByConnectivity: { maxSteps: 40, growSeconds: 3, frontSoftness: 4, fadeInSeconds: 1 },
    };
    vfx.play(definition, { position: [2.4, 0.5, 3.2], startTime: 0 });
    const growth = () => vfx.update(2, [0, 1, 0], { volume }).volumes[0]?.growth ?? null;

    const first = growth();
    expect(first).not.toBeNull();
    // Box origin x is 24 - 24 = 0, so the wall's far side x = 33 is box cell 33
    const far = at(definition.size, 33, 5, 32);
    expect(first!.data.cells[far] & 0xffff).toBe(CONNECTIVITY_UNREACHED);
    const firstVersion = first!.data.version;

    // Blow a hole through the wall, outside the box's middle but inside the box
    fillBox(volume, 32, 0, 28, 32, 31, 36, 0);
    const second = vfx.update(2.5, [0, 1, 0], { volume }).volumes[0]!.growth!;
    expect(second.data.version).not.toBe(firstVersion);
    const cell = second.data.cells[far];
    expect(cell & 0xffff).not.toBe(CONNECTIVITY_UNREACHED);
    // Connected 2.5s in: tick 150, stored plus one
    expect(cell >>> 16).toBe(151);
    // A cell that was connected all along keeps "from the start"
    expect(second.data.cells[at(definition.size, 20, 5, 32)] >>> 16).toBe(0);
    vfx.dispose();
  });
});

describe.concurrent('Particle voxel collision, continuous streaming and brick culling', () => {
  test('bouncing particles ricochet above a solid floor with trails and settling particles come to rest', () => {
    const volume = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32 });
    fillBox(volume, 0, 0, 0, 31, 3, 31, 1); // Floor up to y = 0.4m
    const vfx = new VfxSystem();
    const def: VfxEffectDefinition = {
      kind: 'compound',
      layers: [
        {
          name: 'sparks',
          kind: 'particles',
          cellSize: 0.05,
          lifetime: { seconds: 1.0, size: [], density: [], brightness: [] },
          particles: {
            count: 6,
            speed: [4, 4],
            spreadDeg: 0,
            direction: [0.6, -0.8, 0],
            gravity: 9.8,
            drag: 0.5,
            collision: 'bounce',
            bounce: 0.6,
            friction: 0.8,
            trail: { length: 2, stepSeconds: 0.015, fade: 0.5 },
            life: [0.9, 0.9],
            color: [{ t: 0, color: [1, 0.8, 0.2] }],
            emissive: [[0, 10]],
          },
        },
        {
          name: 'chips',
          kind: 'particles',
          cellSize: 0.1,
          lifetime: { seconds: 2, size: [], density: [], brightness: [] },
          particles: {
            count: 4,
            speed: [0.5, 0.5],
            spreadDeg: 0,
            direction: [0, -1, 0],
            gravity: 12,
            drag: 0.4,
            collision: 'settle',
            bounce: 0.2,
            friction: 0.5,
            life: [1.8, 1.8],
            color: [{ t: 0, color: [0.3, 0.3, 0.3] }],
            emissive: [[0, 0]],
          },
        },
      ],
    };

    vfx.play(def, { position: [1.5, 0.55, 1.5], startTime: 0, seed: 42 });
    const early = vfx.update(0.25, [0, 1, 0], { volume });
    // 6 bouncing sparks survived floor impact and emitted velocity-streaked trails without tunneling
    expect(early.particles[1].length).toBeGreaterThan(6);
    for (const inst of early.particles[1]) {
      expect(inst.y).toBeGreaterThanOrEqual(0.4);
    }

    // Snapshot numeric coordinates before advancing again because VfxSystem reuses its particle lists
    const chipsAt1 = vfx
      .update(1.0, [0, 1, 0], { volume })
      .particles[0].map((p) => [p.x, p.y, p.z]);
    const chipsAt15 = vfx
      .update(1.5, [0, 1, 0], { volume })
      .particles[0].map((p) => [p.x, p.y, p.z]);
    expect(chipsAt1).toHaveLength(4);
    expect(chipsAt15).toHaveLength(4);
    for (let i = 0; i < 4; i++) {
      expect(chipsAt1[i][1]).toBeGreaterThanOrEqual(0.4);
      expect(chipsAt15[i]).toEqual(chipsAt1[i]);
    }

    // Fixed 120 Hz stepping produces the exact same positions at 144 Hz playback and on a direct jump
    // (sampled at 14/144s where variable-step integration would quantize to a different voxel cell)
    const stepped = new VfxSystem();
    const jumped = new VfxSystem();
    stepped.play(def, { position: [1.5, 0.55, 1.5], startTime: 0, seed: 42 });
    jumped.play(def, { position: [1.5, 0.55, 1.5], startTime: 0, seed: 42 });
    for (let f = 1; f <= 14; f++) stepped.update(f / 144, [0, 1, 0], { volume });
    const sampleTime = 14 / 144;
    const snapStepped = stepped
      .update(sampleTime, [0, 1, 0], { volume })
      .particles[1].map((p) => [p.x, p.y, p.z]);
    const snapJumped = jumped
      .update(sampleTime, [0, 1, 0], { volume })
      .particles[1].map((p) => [p.x, p.y, p.z]);
    expect(snapStepped).toEqual(snapJumped);
    stepped.dispose();
    jumped.dispose();

    // High-speed 20 m/s spark must not tunnel across a 1-voxel-thick wall occupying x in [0.1, 0.2)
    const thinWallVol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16 });
    fillBox(thinWallVol, 1, 0, 0, 1, 15, 15, 1);
    const fastVfx = new VfxSystem();
    const fastDef: VfxEffectDefinition = {
      kind: 'particles',
      cellSize: 0.05,
      size: [1, 1, 1],
      lifetime: { seconds: 0.5, size: [], density: [], brightness: [] },
      particles: {
        count: 1,
        speed: [20, 20],
        spreadDeg: 0,
        direction: [1, 0, 0],
        gravity: 0,
        drag: 0,
        collision: 'bounce',
        bounce: 0.8,
        friction: 1,
        life: [0.4, 0.4],
        color: [{ t: 0, color: [1, 0.9, 0.3] }],
        emissive: [[0, 10]],
      },
    };
    fastVfx.play(fastDef, { position: [0.08, 0.5, 0.5], startTime: 0, seed: 1 });
    const afterStep = fastVfx.update(1 / 120, [0, 1, 0], { volume: thinWallVol }).particles[1];
    expect(afterStep).toHaveLength(1);
    expect(afterStep[0].x).toBeLessThan(0.1);
    fastVfx.dispose();
    vfx.dispose();
  });

  test('stream emitters and looping compound effects replay deterministically past loop boundaries', () => {
    const volume = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32 });
    const def: VfxEffectDefinition = {
      kind: 'compound',
      loop: true,
      layers: [
        {
          name: 'delayed-burst',
          delay: 0.2,
          kind: 'particles',
          cellSize: 0.1,
          lifetime: { seconds: 0.8, size: [], density: [], brightness: [] },
          particles: {
            count: 3,
            speed: [2, 2],
            spreadDeg: 0,
            direction: [0, 1, 0],
            gravity: 9.8,
            drag: 0.5,
            collision: 'bounce',
            life: [0.6, 0.6],
            color: [{ t: 0, color: [1, 0.7, 0.2] }],
            emissive: [[0, 6]],
          },
        },
        {
          name: 'stream',
          kind: 'particles',
          cellSize: 0.05,
          lifetime: { seconds: 4, loop: true, size: [], density: [], brightness: [] },
          particles: {
            count: 0,
            rate: 10,
            speed: [0.5, 1.0],
            spreadDeg: 20,
            direction: [0, 1, 0],
            gravity: -1.2,
            drag: 1.2,
            turbulence: { amplitude: 2.0, frequency: 1.5 },
            life: [0.5, 1.0],
            color: [{ t: 0, color: [1, 0.5, 0.1] }],
            emissive: [[0, 8]],
          },
        },
      ],
    };

    const a = new VfxSystem();
    const b = new VfxSystem();
    a.play(def, { position: [1.5, 0.5, 1.5], startTime: 0, seed: 7 });
    b.play(def, { position: [1.5, 0.5, 1.5], startTime: 0, seed: 7 });

    // Cycle 1 vs cycle 2 of the finite delayed burst (cycleDuration = 0.2 + 0.8 = 1.0s)
    const burstCycle1 = a
      .update(0.45, [0, 1, 0], { volume })
      .particles[0].map((p) => [p.x, p.y, p.z]);
    const burstCycle2 = a
      .update(1.45, [0, 1, 0], { volume })
      .particles[0].map((p) => [p.x, p.y, p.z]);
    expect(burstCycle1).toHaveLength(3);
    expect(burstCycle2).toEqual(burstCycle1);

    // Continuous stream stays active and identical across independent stepped vs jumped clocks at t = 25s
    for (let t = 24.5; t < 25.0 - 1e-6; t += 1 / 60) a.update(t, [0, 1, 0], { volume });
    const streamA = a.update(25.0, [0, 1, 0], { volume }).particles[1].map((p) => [p.x, p.y, p.z]);
    const streamB = b.update(25.0, [0, 1, 0], { volume }).particles[1].map((p) => [p.x, p.y, p.z]);
    expect(streamA.length).toBeGreaterThanOrEqual(5);
    expect(streamB).toEqual(streamA);
    // Looping growing volume keeps connectivity fade-in on a continuous clock across cycle wrap
    const wallVol = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 32 });
    fillBox(wallVol, 16, 0, 0, 16, 15, 31, 1);
    const loopGrow = new VfxSystem();
    const growDef: VfxEffectDefinition = {
      kind: 'compound',
      loop: true,
      layers: [
        {
          name: 'smoke',
          kind: 'volume',
          cellSize: 0.1,
          size: [32, 16, 32],
          origin: [0.5, 0, 0.5],
          shape: {
            type: 'sphere',
            center: [0, 0.4, 0],
            size: [2, 0, 0],
            up: [0, 1, 0],
            softness: 0.2,
          },
          extinction: 4,
          lifetime: { seconds: 10, size: [], density: [], brightness: [] },
          growByConnectivity: { maxSteps: 20, growSeconds: 3, frontSoftness: 3, fadeInSeconds: 1 },
        },
      ],
    };
    loopGrow.play(growDef, { position: [1.2, 0.5, 1.6], startTime: 0 });
    // Box origin x is 12 - 16 = -4, so local x = 20 is the doorway wall at world x = 16
    const doorCellIdx = 20 + 32 * (5 + 16 * 16);
    const beforeOpen = loopGrow.update(2, [0, 1, 0], { volume: wallVol }).volumes[0]!.growth!;
    expect(beforeOpen.data.cells[doorCellIdx] & 0xffff).toBe(CONNECTIVITY_UNREACHED);
    // Open the wall 1s into cycle 2 (t = 11s): doorway cell is gained at t = 11s and fades in at t = 12s
    fillBox(wallVol, 16, 0, 14, 16, 15, 18, 0);
    loopGrow.update(11, [0, 1, 0], { volume: wallVol });
    const cycle2 = loopGrow.update(12, [0, 1, 0], { volume: wallVol }).volumes[0]!.growth!;
    const doorCell = cycle2.data.cells[doorCellIdx];
    const gainedAt = ((doorCell >>> 16) - 1) / 60;
    expect(doorCell & 0xffff).not.toBe(CONNECTIVITY_UNREACHED);
    expect(gainedAt).toBeCloseTo(11, 4);
    expect(cycle2.age - gainedAt).toBeGreaterThanOrEqual(0.99);
    loopGrow.dispose();
    a.dispose();
    b.dispose();
  });

  test('brick culling rejects empty regions of spheres, rings and plumes while padding for shapeWarp', () => {
    const baseReq = (shape: VolumeRequest['shape'], shapeWarp = 0): VolumeRequest => ({
      id: 1,
      cellSize: 0.1,
      originCell: [0, 0, 0],
      dims: [64, 64, 64],
      shape,
      noise: {
        frequency: 1,
        octaves: 1,
        strength: 0,
        offset: [0, 0, 0],
        warp: 0,
        shapeWarp,
        shapeWarpScale: 0.75,
        densityFloor: 0,
      },
      seed: 1,
      density: 1,
      extinction: 4,
      albedo: [0.5, 0.5, 0.5],
      glow: null,
      selfShadow: false,
    });

    const sphere = baseReq({
      type: 'sphere',
      center: [3.2, 3.2, 3.2],
      extent: [2.4, 0, 0],
      up: [0, 1, 0],
      softness: 0.2,
    });
    expect(brickIntersectsShape(sphere, 4, 4, 4)).toBe(true);
    expect(brickIntersectsShape(sphere, 0, 0, 0)).toBe(false);

    // Brick at x = 5.6..6.4m (brick x=7) is just outside a 2.4m sphere at 3.2m, but included once shapeWarp pads it
    const tightSphere = baseReq(
      {
        type: 'sphere',
        center: [3.2, 3.2, 3.2],
        extent: [2.0, 0, 0],
        up: [0, 1, 0],
        softness: 0.1,
      },
      0,
    );
    const warpedSphere = baseReq(
      {
        type: 'sphere',
        center: [3.2, 3.2, 3.2],
        extent: [2.0, 0, 0],
        up: [0, 1, 0],
        softness: 0.1,
      },
      0.8,
    );
    expect(brickIntersectsShape(tightSphere, 7, 4, 4)).toBe(false);
    expect(brickIntersectsShape(warpedSphere, 7, 4, 4)).toBe(true);

    const ring = baseReq({
      type: 'ring',
      center: [3.2, 1.2, 3.2],
      extent: [2.2, 0.35, 0.25],
      up: [0, 1, 0],
      softness: 0.1,
    });
    // Hollow centre rejected, perimeter accepted, above vertical tube height rejected
    expect(brickIntersectsShape(ring, 4, 1, 4)).toBe(false);
    expect(brickIntersectsShape(ring, 6, 1, 4)).toBe(true);
    expect(brickIntersectsShape(ring, 6, 4, 4)).toBe(false);

    const plume = baseReq(
      {
        type: 'plume',
        center: [3.2, 1.8, 3.2],
        extent: [1.8, 2.0, 0.9],
        up: [0, 1, 0],
        softness: 0.4,
      },
      0.6,
    );
    // Wide cap at y ~ 3.8m, x ~ 5.0m intersects; far lower corner outside stem is rejected
    expect(brickIntersectsShape(plume, 6, 4, 4)).toBe(true);
    expect(brickIntersectsShape(plume, 0, 0, 0)).toBe(false);

    // Tilted thin cylinder passing near a brick corner ([0.05, 0.75, 0.75] is 0.191m from axis < 0.2m)
    const invLen = 1 / Math.hypot(1, 3, 1);
    const tiltedCylinder = baseReq({
      type: 'cylinder',
      center: [-0.4, 0, 0.5],
      extent: [0.2, 2.0, 0.2],
      up: [invLen, 3 * invLen, invLen],
      softness: 0.05,
    });
    expect(brickIntersectsShape(tiltedCylinder, 0, 0, 0)).toBe(true);

    // Tilted ring whose outer tube enters brick [0, 0.8]^3 at [0.05, 0.25, 0.45]
    const tiltedRing = baseReq({
      type: 'ring',
      center: [-0.7, 0, 0.45],
      extent: [0.5, 0.1, 0.8],
      up: [0.5, Math.sqrt(3) * 0.5, 0],
      softness: 0.05,
    });
    expect(brickIntersectsShape(tiltedRing, 0, 0, 0)).toBe(true);

    // Flame crown includes leaping headroom up to 1.25x nominal height while culling far corners
    const flame = baseReq(
      {
        type: 'flame',
        center: [3.2, 0.4, 3.2],
        extent: [0.45, 1.6, 0.03],
        up: [0, 1, 0],
        softness: 0.2,
      },
      0.3,
    );
    expect(brickIntersectsShape(flame, 4, 1, 4)).toBe(true);
    expect(brickIntersectsShape(flame, 4, 3, 4)).toBe(true);
    expect(brickIntersectsShape(flame, 0, 0, 0)).toBe(false);
    expect(brickIntersectsShape(flame, 4, 7, 4)).toBe(false);
  });

  test('particles with flicker stay visible early in life and wink out intermittently near the end', () => {
    const volume = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16 });
    const vfx = new VfxSystem();
    const def: VfxEffectDefinition = {
      kind: 'compound',
      layers: [
        {
          name: 'embers',
          kind: 'particles',
          cellSize: 0.05,
          lifetime: { seconds: 2, size: [], density: [], brightness: [] },
          particles: {
            count: 1,
            speed: [0.2, 0.2],
            spreadDeg: 0,
            direction: [0, 1, 0],
            gravity: 0,
            drag: 0,
            flicker: true,
            life: [1.0, 1.0],
            color: [{ t: 0, color: [1, 0.6, 0.1] }],
            emissive: [[0, 10]],
          },
        },
      ],
    };
    vfx.play(def, { position: [0.8, 0.2, 0.8], startTime: 0, seed: 7 });

    // Early life (0.1..0.65s): always emitted with full glow
    for (let t = 0.1; t <= 0.65; t += 0.05) {
      const list = vfx.update(t, [0, 1, 0], { volume }).particles[1];
      expect(list).toHaveLength(1);
      expect(list[0].glow).toBeCloseTo(10, 4);
    }

    // Final 22% (0.79..0.99s): blinks between visible and culled across the high-frequency phase
    let visibleCount = 0;
    let hiddenCount = 0;
    for (let t = 0.79; t <= 0.99; t += 0.02) {
      const list = vfx.update(t, [0, 1, 0], { volume }).particles[1];
      if (list.length > 0) visibleCount++;
      else hiddenCount++;
    }
    expect(visibleCount).toBeGreaterThan(0);
    expect(hiddenCount).toBeGreaterThan(0);
    vfx.dispose();
  });

  test('alignToDirection orients offsets, spawn spread, volume boxes and dust jets to floor, wall and ceiling normals while keeping world gravity', () => {
    const impactDef: VfxEffectDefinition = {
      kind: 'compound',
      alignToDirection: true,
      layers: [
        {
          name: 'dust',
          kind: 'volume',
          cellSize: 0.05,
          size: [28, 28, 28],
          origin: [0.5, 0.06, 0.5],
          shape: {
            type: 'cone',
            center: [0, 0.02, 0],
            drift: [0, 0.3, 0],
            size: [0.16, 0.58, 0.38],
            up: [0, 1, 0],
            softness: 0.16,
          },
          noise: {
            frequency: 3,
            octaves: 2,
            strength: 1,
            scroll: [0, 0.6, 0],
          },
          color: { albedo: [0.3, 0.3, 0.3] },
          extinction: 8,
          lifetime: { seconds: 0.8, size: [], density: [], brightness: [] },
        },
        {
          name: 'chips',
          kind: 'particles',
          cellSize: 0.05,
          offset: [0, 0.08, 0],
          lifetime: { seconds: 1.0, size: [], density: [], brightness: [] },
          particles: {
            count: 20,
            spawnRadius: [0.06, 0.04, 0.06],
            speed: [2.4, 5.5],
            spreadDeg: 68,
            gravity: 12,
            drag: 0.8,
            collision: 'settle',
            bounce: 0.4,
            friction: 0.7,
            life: [0.8, 1.0],
            color: [{ t: 0, color: [0.3, 0.2, 0.1] }],
            emissive: [[0, 0]],
          },
        },
        {
          name: 'splinters',
          kind: 'particles',
          cellSize: 0.025,
          offset: [0, 0.06, 0],
          lifetime: { seconds: 0.8, size: [], density: [], brightness: [] },
          particles: {
            count: 10,
            spawnRadius: [0.04, 0.025, 0.04],
            speed: [2.0, 4.5],
            spreadDeg: 60,
            gravity: 10,
            drag: 1.4,
            collision: 'settle',
            bounce: 0.45,
            friction: 0.7,
            life: [0.6, 0.8],
            color: [{ t: 0, color: [0.45, 0.3, 0.15] }],
            emissive: [[0, 0]],
          },
        },
      ],
    };

    const cases: Array<{
      name: string;
      slab: [number, number, number, number, number, number];
      hit: [number, number, number];
      normal: [number, number, number];
      axis: 0 | 1 | 2;
      sign: 1 | -1;
    }> = [
      {
        name: 'floor',
        slab: [0, 0, 0, 47, 3, 47],
        hit: [2.4, 0.4, 2.4],
        normal: [0, 1, 0],
        axis: 1,
        sign: 1,
      },
      {
        name: 'wall',
        slab: [0, 0, 0, 3, 47, 47],
        hit: [0.4, 2.4, 2.4],
        normal: [1, 0, 0],
        axis: 0,
        sign: 1,
      },
      {
        name: 'ceiling',
        slab: [0, 44, 0, 47, 47, 47],
        hit: [2.4, 4.4, 2.4],
        normal: [0, -1, 0],
        axis: 1,
        sign: -1,
      },
    ];

    for (const c of cases) {
      const vol = new VoxelVolume({ sizeX: 48, sizeY: 48, sizeZ: 48 });
      fillBox(vol, ...c.slab, 1);
      const vfx = new VfxSystem();
      vfx.play(impactDef, { position: c.hit, direction: c.normal, startTime: 0, seed: 1 });

      let frame = vfx.update(0, [2.4, 2.4, 2.4], { volume: vol });
      for (let step = 1; step <= 6; step++) {
        frame = vfx.update(step / 60, [2.4, 2.4, 2.4], { volume: vol });
      }

      // All 20 medium chunks (0.05m) and 10 fine splinters (0.025m) stay alive and outside solid voxels
      const chips = frame.particles[1];
      const splinters = frame.particles[2];
      expect(chips.length, `${c.name}: chip count`).toBe(20);
      expect(splinters.length, `${c.name}: splinter count`).toBe(10);
      for (const p of [...chips, ...splinters]) {
        const vx = Math.floor(p.x * 10);
        const vy = Math.floor(p.y * 10);
        const vz = Math.floor(p.z * 10);
        expect(vol.getVoxel(vx, vy, vz), `${c.name}: particle inside solid`).toBe(0);
        // Must stay on the open-air side of the struck surface
        expect((p[(['x', 'y', 'z'] as const)[c.axis]] - c.hit[c.axis]) * c.sign).toBeGreaterThan(0);
      }

      // Volume box, cone up axis, drifted center and scroll all point outward into open air
      const dust = frame.volumes[0]!;
      expect(dust.dims).toEqual([28, 28, 28]);
      expect(dust.shape.up[c.axis]).toBeCloseTo(c.sign, 4);
      expect((dust.shape.center[c.axis] - c.hit[c.axis]) * c.sign).toBeGreaterThan(0.04);
      const boxMin = dust.originCell[c.axis] * dust.cellSize;
      const boxMax = (dust.originCell[c.axis] + dust.dims[c.axis]) * dust.cellSize;
      const openExtent = c.sign > 0 ? boxMax - c.hit[c.axis] : c.hit[c.axis] - boxMin;
      expect(openExtent).toBeGreaterThan(1.2);

      // Wall impact chips still arc downward under world -Y gravity over time
      if (c.name === 'wall') {
        const later = vfx.update(0.35, [2.4, 2.4, 2.4], { volume: vol }).particles[1];
        const meanY = later.reduce((acc, p) => acc + p.y, 0) / later.length;
        expect(meanY).toBeLessThan(c.hit[1] - 0.15);
      }
      vfx.dispose();
    }
  });
});
