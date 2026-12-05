import { describe, expect, test } from 'vitest';
import {
  erfApprox,
  LOCAL_FOG_FLOATS,
  type LocalFogVolume,
  localFogOpticalDepth,
  localFogReach,
  packLocalFogVolumes,
} from '../src/gi/lumen-local-fog.ts';

/** Density of a bank at a point, straight from its definition: 5% of the peak at the radii. */
function densityAt(v: LocalFogVolume, p: readonly [number, number, number]): number {
  const dx = p[0] - v.center[0];
  const dy = p[1] - v.center[1];
  const dz = p[2] - v.center[2];
  const c = Math.cos(v.yawRad);
  const s = Math.sin(v.yawRad);
  const along = (c * dx + s * dz) / v.radii[0];
  const up = dy / v.radii[1];
  const across = (-s * dx + c * dz) / v.radii[2];
  return v.density * Math.exp(-3 * (along * along + up * up + across * across));
}

function numericDepth(
  v: LocalFogVolume,
  origin: readonly [number, number, number],
  dir: readonly [number, number, number],
  t0: number,
  t1: number,
): number {
  const steps = 20000;
  const dt = (t1 - t0) / steps;
  let sum = 0;
  for (let i = 0; i < steps; i++) {
    const t = t0 + (i + 0.5) * dt;
    sum += densityAt(v, [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t]);
  }
  return sum * dt;
}

const BANK: LocalFogVolume = {
  center: [12, 1.5, -30],
  radii: [14, 3, 5],
  yawRad: 0.7,
  density: 0.06,
};

describe('local fog banks', () => {
  test('closed-form optical depth matches numeric integration for a rotated, flattened bank', () => {
    const rays: Array<{ o: [number, number, number]; d: [number, number, number]; t1: number }> = [
      // Straight through the middle, along a skewed horizontal line
      { o: [-20, 2, -10], d: [0.85, 0, -0.5], t1: 80 },
      // Looking down into it from above, stopping on the ground inside it
      { o: [10, 12, -20], d: [0.1, -0.8, -0.6], t1: 13 },
      // Starting inside the bank
      { o: [13, 1, -31], d: [-0.3, 0.2, 0.9], t1: 40 },
    ];
    for (const { o, d, t1 } of rays) {
      const len = Math.hypot(...d);
      const dir: [number, number, number] = [d[0] / len, d[1] / len, d[2] / len];
      const expected = numericDepth(BANK, o, dir, 0, t1);
      expect(expected).toBeGreaterThan(0.01);
      expect(localFogOpticalDepth(BANK, o, dir, 0, t1)).toBeCloseTo(expected, 3);
    }
  });

  test('erf approximation stays within 2e-4 of the series value', () => {
    // Maclaurin series of erf, exact enough for |x| <= 2.5 with 60 terms
    const erfSeries = (x: number) => {
      let term = x;
      let sum = x;
      for (let n = 1; n < 60; n++) {
        term *= (-x * x) / n;
        sum += term / (2 * n + 1);
      }
      return (2 / Math.sqrt(Math.PI)) * sum;
    };
    for (let x = -2.5; x <= 2.5; x += 0.05) {
      expect(Math.abs(erfApprox(x) - erfSeries(x))).toBeLessThan(2e-4);
    }
  });

  test('a bank is negligible past its reach in every direction', () => {
    const reach = localFogReach(BANK);
    for (let a = 0; a < 16; a++) {
      const yaw = (a / 16) * Math.PI * 2;
      for (const pitch of [-1.2, 0, 0.6, 1.4]) {
        const p: [number, number, number] = [
          BANK.center[0] + Math.cos(pitch) * Math.cos(yaw) * reach,
          BANK.center[1] + Math.sin(pitch) * reach,
          BANK.center[2] + Math.cos(pitch) * Math.sin(yaw) * reach,
        ];
        expect(densityAt(BANK, p)).toBeLessThanOrEqual(BANK.density * Math.exp(-6) * 1.0001);
      }
    }
  });

  test('a bank keeps its noise offset when the banks before it are culled', () => {
    const other: LocalFogVolume = { ...BANK, center: [40, 1, 10] };
    const all = new Float32Array(LOCAL_FOG_FLOATS * 4);
    const culled = new Float32Array(LOCAL_FOG_FLOATS * 4);
    expect(packLocalFogVolumes([other, BANK], all)).toBe(2);
    expect(packLocalFogVolumes([other, BANK], culled, (_, i) => i === 1)).toBe(1);
    expect(culled.slice(0, LOCAL_FOG_FLOATS)).toEqual(
      all.slice(LOCAL_FOG_FLOATS, LOCAL_FOG_FLOATS * 2),
    );
  });
});
