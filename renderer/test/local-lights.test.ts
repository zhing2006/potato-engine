import { describe, expect, test } from 'vitest';
import {
  compareLocalLights,
  LOCAL_LIGHT_FLOATS,
  type LocalLight,
  MAX_LOCAL_LIGHTS,
  type PackedLocalLights,
  packLocalLights,
} from '../src/gi/lumen-local-lights.ts';

/** The cone factor the shaders take from a packed light, before it is squared. */
function coneAt(packed: Float32Array, light: number, toSurface: [number, number, number]): number {
  const o = light * LOCAL_LIGHT_FLOATS;
  const len = Math.hypot(...toSurface);
  const cosAxis =
    (toSurface[0] * packed[o + 8] + toSurface[1] * packed[o + 9] + toSurface[2] * packed[o + 10]) /
    len;
  return Math.min(1, Math.max(0, (cosAxis - packed[o + 11]) * packed[o + 12]));
}

function pointAt(x: number, range = 4): LocalLight {
  return {
    type: 'point',
    positionMeters: [x, 2, 0],
    color: [1, 1, 1],
    intensity: 2,
    rangeMeters: range,
  };
}

function spotDown(outerConeDeg: number, innerConeDeg?: number): LocalLight {
  return {
    type: 'spot',
    positionMeters: [0, 3, 0],
    direction: [0, -1, 0],
    color: [1, 1, 1],
    intensity: 1,
    rangeMeters: 5,
    outerConeDeg,
    innerConeDeg,
  };
}

/** Unit vector `deg` degrees off straight down. */
function offDown(deg: number): [number, number, number] {
  return [Math.sin((deg * Math.PI) / 180), -Math.cos((deg * Math.PI) / 180), 0];
}

function pack(lights: readonly LocalLight[], camera: [number, number, number]): PackedLocalLights {
  const data = new Float32Array(MAX_LOCAL_LIGHTS * LOCAL_LIGHT_FLOATS);
  const sources = new Int32Array(MAX_LOCAL_LIGHTS);
  const count = packLocalLights(lights, camera, data, sources);
  return { data, sources, count };
}

describe('local light packing', () => {
  test('a spot is full inside its inner cone, fades to nothing at its outer cone, and a point light has no cone', () => {
    const out = new Float32Array(MAX_LOCAL_LIGHTS * LOCAL_LIGHT_FLOATS);
    const count = packLocalLights(
      [
        {
          type: 'spot',
          positionMeters: [0, 3, 0],
          // Unnormalized on purpose
          direction: [0, -4, 0],
          color: [1, 0.5, 0.25],
          intensity: 3,
          rangeMeters: 5,
          innerConeDeg: 20,
          outerConeDeg: 40,
        },
        pointAt(1),
      ],
      [0, 0, 0],
      out,
    );
    expect(count).toBe(2);

    const deg = (a: number): [number, number, number] => [
      Math.sin((a * Math.PI) / 180),
      -Math.cos((a * Math.PI) / 180),
      0,
    ];
    expect(coneAt(out, 0, deg(0))).toBe(1);
    expect(coneAt(out, 0, deg(19))).toBe(1);
    expect(coneAt(out, 0, deg(30))).toBeGreaterThan(0);
    expect(coneAt(out, 0, deg(30))).toBeLessThan(1);
    expect(coneAt(out, 0, deg(41))).toBe(0);
    // Light behind the spot gets nothing either
    expect(coneAt(out, 0, [0, 1, 0])).toBe(0);
    // Colour is scaled by the intensity; the range is stored as 1 / range²
    expect(Array.from(out.subarray(4, 7))).toEqual([3, 1.5, 0.75]);
    expect(out[3]).toBeCloseTo(1 / 25);

    for (const dir of [deg(0), deg(90), deg(180), [1, 0, 0] as [number, number, number]]) {
      expect(coneAt(out, 1, dir)).toBe(1);
    }
  });

  test('keeps the inner cone of a very narrow spot, or of one with a hard edge, at full brightness', () => {
    const narrow = pack([spotDown(0.5)], [0, 0, 0]);
    expect(coneAt(narrow.data, 0, offDown(0))).toBe(1);
    expect(coneAt(narrow.data, 0, offDown(0.6))).toBe(0);

    const hardEdge = pack([spotDown(10, 10)], [0, 0, 0]);
    expect(coneAt(hardEdge.data, 0, offDown(0))).toBe(1);
    expect(coneAt(hardEdge.data, 0, offDown(9.9))).toBe(1);
    expect(coneAt(hardEdge.data, 0, offDown(10.1))).toBe(0);
  });

  test('over capacity, keeps the lights whose reach comes nearest the camera, in their own order', () => {
    // Lights along +x, all reaching 4m; the camera sits at x = 100
    const lights = Array.from({ length: MAX_LOCAL_LIGHTS + 8 }, (_, i) => pointAt(i * 10));
    const { data, sources, count } = pack(lights, [100, 2, 0]);
    expect(count).toBe(MAX_LOCAL_LIGHTS);

    // The 8 left out are the farthest from x = 100: x = 320..390. x = 0 is 100m away and stays.
    const packedX = Array.from({ length: count }, (_, i) => data[i * LOCAL_LIGHT_FLOATS]);
    expect(packedX).toEqual(Array.from({ length: MAX_LOCAL_LIGHTS }, (_, i) => i * 10));
    expect(Array.from(sources)).toEqual(Array.from({ length: MAX_LOCAL_LIGHTS }, (_, i) => i));

    // A camera that moves but keeps the same lights leaves the packing as it was
    expect(compareLocalLights(pack(lights, [150, 2, 0]), pack(lights, [100, 2, 0]))).toBe('same');
  });

  test('tells lights that only moved or turned from lights that changed', () => {
    const lamp = spotDown(30);
    const base = pack([pointAt(1), lamp], [0, 0, 0]);
    const compare = (lights: LocalLight[]) => compareLocalLights(base, pack(lights, [0, 0, 0]));

    expect(compare([pointAt(1), lamp])).toBe('same');
    expect(compare([pointAt(1), { ...lamp, positionMeters: [0.5, 3, 0] }])).toBe('moved');
    expect(compare([pointAt(1), { ...lamp, direction: [1, -1, 0] }])).toBe('moved');
    expect(compare([pointAt(2), { ...lamp, direction: [1, -1, 0] }])).toBe('moved');

    expect(compare([pointAt(1), { ...lamp, intensity: 2 }])).toBe('changed');
    expect(compare([pointAt(1), { ...lamp, color: [1, 0.5, 0.5] }])).toBe('changed');
    expect(compare([pointAt(1), { ...lamp, rangeMeters: 6 }])).toBe('changed');
    expect(compare([pointAt(1), { ...lamp, outerConeDeg: 40 }])).toBe('changed');
    expect(compare([pointAt(1), { ...lamp, castsShadows: false }])).toBe('changed');
    expect(compare([pointAt(1)])).toBe('changed');
    expect(compare([pointAt(1), lamp, pointAt(3)])).toBe('changed');
  });

  test('takes a light that jumps more than half its range for a different light', () => {
    // One light goes and a light just like it comes on elsewhere, at the same index
    const before = pack([pointAt(0)], [0, 0, 0]);
    expect(compareLocalLights(before, pack([pointAt(1.9)], [0, 0, 0]))).toBe('moved');
    expect(compareLocalLights(before, pack([pointAt(2.1)], [0, 0, 0]))).toBe('changed');
    expect(compareLocalLights(before, pack([pointAt(30)], [0, 0, 0]))).toBe('changed');
  });

  test('takes a different light in a slot for a change even when it looks the same', () => {
    // Over capacity, the camera walks along the row: the lights kept shift by one, and each slot now holds
    // a light of the same kind somewhere else
    const lights = Array.from({ length: MAX_LOCAL_LIGHTS + 1 }, (_, i) => pointAt(i * 10));
    const nearStart = pack(lights, [0, 2, 0]);
    const nearEnd = pack(lights, [MAX_LOCAL_LIGHTS * 10, 2, 0]);
    expect(nearStart.sources[0]).toBe(0);
    expect(nearEnd.sources[0]).toBe(1);
    expect(compareLocalLights(nearStart, nearEnd)).toBe('changed');
  });

  test('skips lights that cannot shine instead of packing them as zeros that use up slots', () => {
    const out = new Float32Array(MAX_LOCAL_LIGHTS * LOCAL_LIGHT_FLOATS);
    const count = packLocalLights(
      [
        { ...pointAt(0), rangeMeters: 0 },
        { ...pointAt(0), intensity: 0 },
        { ...pointAt(0), color: [0, 0, 0] },
        { ...pointAt(0), positionMeters: [Number.NaN, 0, 0] },
        { type: 'spot', positionMeters: [0, 0, 0], color: [1, 1, 1], intensity: 1, rangeMeters: 2 },
        pointAt(7),
      ],
      [0, 0, 0],
      out,
    );
    expect(count).toBe(1);
    expect(out[0]).toBe(7);
  });
});
