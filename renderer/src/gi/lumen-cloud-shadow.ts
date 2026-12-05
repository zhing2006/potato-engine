import { float, floor, int, max, mix, smoothstep, uint, vec2 } from 'three/tsl';
import type { Node } from 'three/webgpu';
import type { LumenPassContext } from './lumen-types.ts';

/**
 * Shadows of a broken cloud deck drifting across the ground: a fractal noise pattern on a plane high above the
 * world, projected onto every lit point along the Sun's direction. Under a cloud the direct sunlight drops by
 * `density`; in the gaps it is full, so an overcast scene keeps patches of sun moving over it.
 */
export interface CloudShadowParams {
  enabled: boolean;
  /** Share of the sky the clouds cover: 0 is a clear sky, 1 a closed deck. */
  coverage: number;
  /** Share of the sunlight a cloud blocks (0..1). */
  density: number;
  /** Size of a typical cloud shadow on the ground, in meters. */
  scaleMeters: number;
  /** Width of a shadow's soft edge, as a share of the pattern's range (0..1). */
  softness: number;
  /** Height of the cloud deck above world height 0, in meters. */
  heightMeters: number;
  /** Drift of the cloud deck along world X and Z, in meters per second. */
  windMetersPerSecond: [number, number];
}

export const DEFAULT_CLOUD_SHADOW_PARAMS: CloudShadowParams = {
  enabled: false,
  coverage: 0.5,
  density: 0.8,
  scaleMeters: 60,
  softness: 0.35,
  heightMeters: 600,
  windMetersPerSecond: [3, 1],
};

/** Lowest Sun height (sine) the projection divides by, so a Sun on the horizon does not stretch it forever. */
const MIN_SUN_SINE = 0.08;

/** A value in 0..1 from a 2D lattice point and a salt; integer arithmetic only, so every GPU agrees on it. */
function latticeHash2(x: Node<'int'>, y: Node<'int'>, salt: number): Node<'float'> {
  const mixed = x
    .toUint()
    .mul(uint(0x8da6b343))
    .bitXor(y.toUint().mul(uint(0xd8163841)))
    .bitXor(uint((salt * 0x9e3779b9) >>> 0))
    .toVar();
  mixed.assign(mixed.bitXor(mixed.shiftRight(uint(15))).mul(uint(0x2c1b3c6d)));
  mixed.assign(mixed.bitXor(mixed.shiftRight(uint(12))).mul(uint(0x297a2d39)));
  mixed.assign(mixed.bitXor(mixed.shiftRight(uint(15))));
  return mixed.toFloat().mul(1 / 4294967295);
}

/** 2D value noise in 0..1: lattice hashes joined by a smooth bilinear blend. */
export function valueNoise2(p: Node<'vec2'>, salt: number): Node<'float'> {
  const cell = floor(p).toVar();
  const f = p.sub(cell).toVar();
  const u = f
    .mul(f)
    .mul(vec2(3.0).sub(f.mul(2.0)))
    .toVar();
  const ix = cell.x.toInt().toVar();
  const iy = cell.y.toInt().toVar();
  const a = latticeHash2(ix, iy, salt);
  const b = latticeHash2(ix.add(int(1)), iy, salt);
  const c = latticeHash2(ix, iy.add(int(1)), salt);
  const d = latticeHash2(ix.add(int(1)), iy.add(int(1)), salt);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/**
 * Three octaves of value noise, stretched back out to roughly 0..1: the plain sum bunches up around 0.5, which
 * would make `coverage` jump from almost no cloud to almost all cloud over a narrow range.
 */
export function cloudNoise2(p: Node<'vec2'>): Node<'float'> {
  const sum = valueNoise2(p, 11)
    .mul(0.57)
    .add(valueNoise2(p.mul(2.03).add(vec2(17.3, 5.1)), 23).mul(0.29))
    .add(valueNoise2(p.mul(4.11).add(vec2(3.7, 29.9)), 37).mul(0.14));
  return sum.sub(0.5).mul(2.6).add(0.5).clamp(0.0, 1.0);
}

/** Share of the direct sunlight the cloud deck lets through to `worldPos` (1 with cloud shadows off). */
export function cloudSunShadow(ctx: LumenPassContext, worldPos: Node<'vec3'>): Node<'float'> {
  const sunSine = max(ctx.uSunDir.y, float(MIN_SUN_SINE));
  const along = ctx.uCloudHeight.sub(worldPos.y).div(sunSine);
  const onDeck = vec2(worldPos.x, worldPos.z)
    .add(vec2(ctx.uSunDir.x, ctx.uSunDir.z).mul(along))
    .sub(ctx.uCloudWind.mul(ctx.uEnvTime));
  const n = cloudNoise2(onDeck.mul(ctx.uCloudInvScale));
  // The cloud's edge sweeps the whole noise range, soft margin included, so no cover is no cloud anywhere and
  // full cover is cloud everywhere
  const halfSoft = max(ctx.uCloudSoftness.mul(0.5), float(1e-3));
  const edge = float(1.0)
    .add(halfSoft)
    .sub(ctx.uCloudCoverage.mul(halfSoft.mul(2.0).add(1.0)));
  const cloud = smoothstep(edge.sub(halfSoft), edge.add(halfSoft), n);
  const lit = float(1.0).sub(cloud.mul(ctx.uCloudDensity));
  return mix(float(1.0), lit, ctx.uCloudEnabled);
}
