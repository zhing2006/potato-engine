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
import { positionAt, VfxSystem } from '../src/vfx/vfx-system.ts';
import { effectBoxOrigin, evaluateCurve, type VfxEffectDefinition } from '../src/vfx/vfx-types.ts';
import { slotSizeFor, VolumeAtlasAllocator } from '../src/vfx/volume-atlas.ts';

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
