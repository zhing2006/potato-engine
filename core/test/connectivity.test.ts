import { describe, expect, test } from 'vitest';
import {
  BUILTIN_MATERIAL_IDS,
  extractDisconnectedIslands,
  fillBox,
  subtractBox,
  VoxelVolume,
} from '../src/index.ts';

const SIZE_X = 20;
const SIZE_Y = 14;
const SIZE_Z = 20;
const MICRO_DEBRIS_THRESHOLD = 3;

type Box = readonly [number, number, number, number, number, number];

function createRandom(seed: number): (limit: number) => number {
  let state = seed >>> 0;
  return (limit) => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return Math.floor((state / 4294967296) * limit);
  };
}

function voxelKey(x: number, y: number, z: number): number {
  return x + SIZE_X * (y + SIZE_Y * z);
}

function snapshot(volume: VoxelVolume): Uint16Array {
  const voxels = new Uint16Array(SIZE_X * SIZE_Y * SIZE_Z);
  for (let z = 0; z < SIZE_Z; z++) {
    for (let y = 0; y < SIZE_Y; y++) {
      for (let x = 0; x < SIZE_X; x++) voxels[voxelKey(x, y, z)] = volume.getVoxel(x, y, z);
    }
  }
  return voxels;
}

/** A few overlapping blocks and many thin beams, then one box carved out of them; returns the carved box. */
function buildRandomScene(volume: VoxelVolume, random: (limit: number) => number): Box {
  const randomBox = (spanX: number, spanY: number, spanZ: number): Box => {
    const x0 = random(SIZE_X);
    const y0 = random(SIZE_Y);
    const z0 = random(SIZE_Z);
    return [
      x0,
      y0,
      z0,
      Math.min(SIZE_X - 1, x0 + random(spanX)),
      Math.min(SIZE_Y - 1, y0 + random(spanY)),
      Math.min(SIZE_Z - 1, z0 + random(spanZ)),
    ];
  };
  for (let i = 0; i < 5; i++) fillBox(volume, ...randomBox(6, 6, 6), BUILTIN_MATERIAL_IDS.CONCRETE);
  for (let i = 0; i < 30; i++) {
    const axis = i % 3;
    const beam = randomBox(axis === 0 ? 14 : 2, axis === 1 ? 10 : 2, axis === 2 ? 14 : 2);
    fillBox(volume, ...beam, BUILTIN_MATERIAL_IDS.RED_BRICK);
  }
  const carved = randomBox(8, 6, 8);
  subtractBox(volume, ...carved);
  return carved;
}

/**
 * What a flood of every component from scratch leaves behind: the voxels that stay, and the sizes of the pieces
 * that break off. The pieces in question are the ones with a solid voxel within one cell of the carved box.
 */
function referenceSplit(
  before: Uint16Array,
  carved: Box,
  groundAnchor: boolean,
): { remaining: Uint16Array; detachedSizes: number[] } {
  const componentOf = new Int32Array(before.length).fill(-1);
  const components: Array<{ voxels: number[]; grounded: boolean }> = [];
  const [cx0, cy0, cz0, cx1, cy1, cz1] = carved;

  // Seeds are visited in the search's own order (z, then y, then x), which decides which of two equal pieces stays
  for (let z = Math.max(0, cz0 - 1); z <= Math.min(SIZE_Z - 1, cz1 + 1); z++) {
    for (let y = Math.max(0, cy0 - 1); y <= Math.min(SIZE_Y - 1, cy1 + 1); y++) {
      for (let x = Math.max(0, cx0 - 1); x <= Math.min(SIZE_X - 1, cx1 + 1); x++) {
        const seed = voxelKey(x, y, z);
        if (before[seed] === 0 || componentOf[seed] >= 0) continue;
        const component = { voxels: [seed], grounded: false };
        componentOf[seed] = components.length;
        for (let i = 0; i < component.voxels.length; i++) {
          const key = component.voxels[i];
          const vx = key % SIZE_X;
          const vy = Math.floor(key / SIZE_X) % SIZE_Y;
          const vz = Math.floor(key / (SIZE_X * SIZE_Y));
          if (vy === 0) component.grounded = true;
          const neighbors = [
            [vx + 1, vy, vz],
            [vx - 1, vy, vz],
            [vx, vy + 1, vz],
            [vx, vy - 1, vz],
            [vx, vy, vz + 1],
            [vx, vy, vz - 1],
          ];
          for (const [nx, ny, nz] of neighbors) {
            if (nx < 0 || ny < 0 || nz < 0 || nx >= SIZE_X || ny >= SIZE_Y || nz >= SIZE_Z)
              continue;
            const nKey = voxelKey(nx, ny, nz);
            if (before[nKey] === 0 || componentOf[nKey] >= 0) continue;
            componentOf[nKey] = components.length;
            component.voxels.push(nKey);
          }
        }
        components.push(component);
      }
    }
  }

  let detached: typeof components;
  if (groundAnchor) {
    detached = components.filter((component) => !component.grounded);
  } else {
    let largest = components[0];
    for (const component of components) {
      if (component.voxels.length > largest.voxels.length) largest = component;
    }
    detached = components.filter((component) => component !== largest);
  }

  const remaining = before.slice();
  for (const component of detached) {
    for (const key of component.voxels) remaining[key] = 0;
  }
  return { remaining, detachedSizes: detached.map((component) => component.voxels.length) };
}

function expectSplitMatchesReference(seed: number, groundAnchor: boolean): void {
  const random = createRandom(seed);
  const volume = new VoxelVolume({ sizeX: SIZE_X, sizeY: SIZE_Y, sizeZ: SIZE_Z, chunkSize: 16 });
  const carved = buildRandomScene(volume, random);
  const before = snapshot(volume);
  const expected = referenceSplit(before, carved, groundAnchor);

  const split = extractDisconnectedIslands(volume, ...carved, {
    groundAnchorAtYZero: groundAnchor,
    microDebrisThreshold: MICRO_DEBRIS_THRESHOLD,
  });

  const label = `seed ${seed}`;
  expect(snapshot(volume), label).toEqual(expected.remaining);
  const sortedSizes = (sizes: number[]) => sizes.sort((a, b) => a - b);
  expect(sortedSizes(split.islands.map((island) => island.voxelCount)), label).toEqual(
    sortedSizes(expected.detachedSizes.filter((size) => size > MICRO_DEBRIS_THRESHOLD)),
  );
  expect(split.microDebris.length, label).toBe(
    expected.detachedSizes
      .filter((size) => size <= MICRO_DEBRIS_THRESHOLD)
      .reduce((sum, size) => sum + size, 0),
  );
  // Every piece that broke off carries its voxels, at the place it was cut from
  for (const island of split.islands) {
    const { volume: piece, originVoxelX, originVoxelY, originVoxelZ } = island;
    let solid = 0;
    for (let z = 0; z < piece.sizeZ; z++) {
      for (let y = 0; y < piece.sizeY; y++) {
        for (let x = 0; x < piece.sizeX; x++) {
          const material = piece.getVoxel(x, y, z);
          if (material === 0) continue;
          solid++;
          expect(material, label).toBe(
            before[voxelKey(x + originVoxelX, y + originVoxelY, z + originVoxelZ)],
          );
        }
      }
    }
    expect(solid, label).toBe(island.voxelCount);
  }
}

describe.concurrent('Connectivity search after an edit', () => {
  test('on the static world, exactly the pieces no longer reaching the ground break off', () => {
    for (let seed = 1; seed <= 120; seed++) expectSplitMatchesReference(seed, true);
  });

  test('on a free body, every piece but the largest breaks off', () => {
    for (let seed = 1; seed <= 120; seed++) expectSplitMatchesReference(seed, false);
  });

  test('a room-sized roof falls in one piece once its last support is cut', () => {
    const volume = new VoxelVolume({ sizeX: 160, sizeY: 48, sizeZ: 160, chunkSize: 32 });
    fillBox(volume, 0, 0, 0, 159, 1, 159, BUILTIN_MATERIAL_IDS.CONCRETE);
    // 14.4m x 14.4m x 0.3m slab (62,208 voxels) on a single pillar
    fillBox(volume, 8, 32, 8, 151, 34, 151, BUILTIN_MATERIAL_IDS.WHITE_PLASTER);
    fillBox(volume, 78, 2, 78, 81, 31, 81, BUILTIN_MATERIAL_IDS.RED_BRICK);

    subtractBox(volume, 78, 10, 78, 81, 12, 81);
    const split = extractDisconnectedIslands(volume, 78, 10, 78, 81, 12, 81);

    // The slab comes down together with the pillar stub still hanging from it
    expect(split.islands.map((island) => island.voxelCount)).toEqual([144 * 144 * 3 + 4 * 4 * 19]);
    expect(volume.getVoxel(80, 33, 80)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(volume.getVoxel(80, 5, 80)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
  });
});
