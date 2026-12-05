import { dot, exp, float, If, int, Loop, max, min, sign, sqrt, uint, vec2, vec3 } from 'three/tsl';
import type { Node } from 'three/webgpu';
import { cloudSunShadow, valueNoise2 } from './lumen-cloud-shadow.ts';
import type { LumenPassContext } from './lumen-types.ts';

/**
 * Local fog volumes: banks of mist tens of meters across, each a Gaussian ellipsoid of density whose optical
 * depth along a view ray has a closed form, so a bank costs a few dot products and two `erf`s per pixel instead
 * of a ray march (the same idea as Unreal's Local Fog Volumes). A noise pattern drifting with the wind thins
 * and thickens each bank so its outline is never a clean ellipse, and the light it scatters is the sky plus
 * the Sun dimmed by the bank's own depth toward the Sun and by the cloud shadows.
 */
export interface LocalFogVolume {
  /** Center of the bank in meters; put it at ground level for a bank that sits on the ground. */
  center: [number, number, number];
  /** Reach of the bank in meters along its heading, upward and across; the density is 5% of its peak there. */
  radii: [number, number, number];
  /** Heading of the bank's first axis around the vertical, in radians from world +X toward +Z. */
  yawRad: number;
  /** Extinction per meter at the center. */
  density: number;
}

export interface LocalFogParams {
  enabled: boolean;
  /** Share of the light the mist scatters rather than absorbs, per channel. */
  albedo: [number, number, number];
  /** Strength of the scattered key light relative to a white diffuser, before the bank's own shadow. */
  sunScatter: number;
  /** How far the noise thins and thickens a bank (0 = smooth ellipsoids, 1 = holes and double-thick billows). */
  noiseStrength: number;
  /** Size of the noise's billows in meters. */
  noiseScaleMeters: number;
  /** Drift of the noise along world X and Z, in meters per second. */
  windMetersPerSecond: [number, number];
}

export const DEFAULT_LOCAL_FOG_PARAMS: LocalFogParams = {
  enabled: true,
  albedo: [0.9, 0.92, 0.95],
  sunScatter: 0.6,
  noiseStrength: 0.7,
  noiseScaleMeters: 7,
  windMetersPerSecond: [0.6, 0.2],
};

export const MAX_LOCAL_FOG_VOLUMES = 32;
/** Floats per packed volume: center + density, axis scales + noise offset, heading cosine and sine. */
export const LOCAL_FOG_FLOATS = 12;
export const LOCAL_FOG_VEC4_COUNT = LOCAL_FOG_FLOATS / 4;

/** The ellipsoid's density is exp(-|q|^2) with q scaled so it falls to exp(-3), 5%, at the radius. */
const RADIUS_SCALE = Math.sqrt(3);
/** Rays that stay this far out (exp(-6) of the peak) skip the bank. */
const CULL_EXPONENT = 6;
const SQRT_PI_HALF = Math.sqrt(Math.PI) / 2;

/** Distance from a bank's center past which it adds nothing a ray could show (exp(-6) of its peak). */
export function localFogReach(volume: LocalFogVolume): number {
  return Math.max(volume.radii[0], volume.radii[1], volume.radii[2]) * Math.sqrt(CULL_EXPONENT / 3);
}

/**
 * Packs up to `MAX_LOCAL_FOG_VOLUMES` banks for the shaders and returns how many were packed. Banks with no
 * density or a zero radius are left out, as are those `keep` rejects (the ones out of view).
 */
export function packLocalFogVolumes(
  volumes: readonly LocalFogVolume[],
  out: Float32Array,
  keep: (volume: LocalFogVolume, index: number) => boolean = () => true,
): number {
  let count = 0;
  for (let i = 0; i < volumes.length; i++) {
    if (count >= MAX_LOCAL_FOG_VOLUMES) break;
    const v = volumes[i];
    const [rx, ry, rz] = v.radii;
    if (!(v.density > 0) || !(rx > 0) || !(ry > 0) || !(rz > 0) || !keep(v, i)) continue;
    const at = count * LOCAL_FOG_FLOATS;
    out[at] = v.center[0];
    out[at + 1] = v.center[1];
    out[at + 2] = v.center[2];
    out[at + 3] = v.density;
    out[at + 4] = RADIUS_SCALE / rx;
    out[at + 5] = RADIUS_SCALE / ry;
    out[at + 6] = RADIUS_SCALE / rz;
    // An offset of the bank's own, so neighbouring banks do not show the same billows; taken from where it
    // is, so it stays put while banks around it go in and out of view
    out[at + 7] = (((v.center[0] * 0.371 + v.center[2] * 0.713) % 97) + 97) % 97;
    out[at + 8] = Math.cos(v.yawRad);
    out[at + 9] = Math.sin(v.yawRad);
    out[at + 10] = 0;
    out[at + 11] = 0;
    count++;
  }
  return count;
}

/**
 * Optical depth of a bank along `dir` from `origin` between `t0` and `t1` meters, at its peak density 1. Same
 * math as the shader, for tests and CPU-side queries.
 */
export function localFogOpticalDepth(
  volume: LocalFogVolume,
  origin: readonly [number, number, number],
  dir: readonly [number, number, number],
  t0: number,
  t1: number,
): number {
  const c = Math.cos(volume.yawRad);
  const s = Math.sin(volume.yawRad);
  const toLocal = (x: number, y: number, z: number): [number, number, number] => [
    ((c * x + s * z) * RADIUS_SCALE) / volume.radii[0],
    (y * RADIUS_SCALE) / volume.radii[1],
    ((-s * x + c * z) * RADIUS_SCALE) / volume.radii[2],
  ];
  const a = toLocal(
    origin[0] - volume.center[0],
    origin[1] - volume.center[1],
    origin[2] - volume.center[2],
  );
  const b = toLocal(dir[0], dir[1], dir[2]);
  const bb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
  const ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const aa = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  const tStar = -ab / bb;
  const m = aa - (ab * ab) / bb;
  const sb = Math.sqrt(bb);
  return (
    volume.density *
    Math.exp(-m) *
    (SQRT_PI_HALF / sb) *
    (erfApprox(sb * (t1 - tStar)) - erfApprox(sb * (t0 - tStar)))
  );
}

/** The error function to about 1e-4 (Winitzki's approximation), as the shader computes it. */
export function erfApprox(x: number): number {
  const x2 = x * x;
  const a = 0.147;
  return Math.sign(x) * Math.sqrt(1 - Math.exp((-x2 * (4 / Math.PI + a * x2)) / (1 + a * x2)));
}

function erfNode(x: Node<'float'>): Node<'float'> {
  const x2 = x.mul(x);
  const a = float(0.147);
  const inner = x2
    .negate()
    .mul(float(4 / Math.PI).add(a.mul(x2)))
    .div(float(1.0).add(a.mul(x2)));
  return sign(x).mul(sqrt(max(float(1.0).sub(exp(inner)), float(0.0))));
}

/** What the local fog banks do to a view ray: the light they let through and the light they add. */
export interface LocalFogResult {
  transmittance: Node<'float'>;
  inscatter: Node<'vec3'>;
}

/**
 * The banks' effect on the ray from the camera along `viewDir` up to `distance` meters. Banks are blended by
 * their optical depth rather than sorted, which is exact for one bank and close for the few that overlap.
 */
export function localFogAlongRay(
  ctx: LumenPassContext,
  viewDir: Node<'vec3'>,
  distance: Node<'float'>,
): LocalFogResult {
  const totalDepth = float(0.0).toVar();
  const weightedLight = vec3(0.0).toVar();

  const origin = ctx.uCameraPos;
  const t1 = max(distance, float(0.0));
  // Light reaching a bank from everywhere but the Sun: half the zenith sky, half the horizon looked toward
  const flat = vec3(viewDir.x, 0.0, viewDir.z);
  const horizonDir = vec3(flat.x, max(flat.length(), float(1e-3)).mul(0.08), flat.z).normalize();
  const ambient = ctx.sky
    .skyRadiance(vec3(0.0, 1.0, 0.0))
    .add(ctx.sky.skyRadiance(horizonDir))
    .mul(0.5)
    .toVar();
  // Henyey-Greenstein phase of the key light, pi times so a sunScatter of 1 scatters like a white diffuser
  const g = ctx.uFogAnisotropy.mul(0.5);
  const g2 = g.mul(g);
  const base = max(
    float(1.0)
      .add(g2)
      .sub(g.mul(dot(viewDir, ctx.uSunDir)).mul(2.0)),
    float(1e-4),
  );
  const piPhase = float(1.0)
    .sub(g2)
    .div(base.mul(sqrt(base)).mul(4.0));
  const sunScatter = ctx.uSunColor.mul(piPhase.mul(ctx.uLocalFogSunScatter)).toVar();
  const windOffset = ctx.uLocalFogWind.mul(ctx.uEnvTime).toVar();

  Loop({ start: int(0), end: ctx.uLocalFogCount.toInt() }, ({ i }) => {
    const at = uint(i).mul(uint(LOCAL_FOG_VEC4_COUNT));
    const v0 = ctx.localFogVolumes.element(at);
    const v1 = ctx.localFogVolumes.element(at.add(uint(1)));
    const v2 = ctx.localFogVolumes.element(at.add(uint(2)));
    const center = v0.xyz;
    const toLocal = (d: Node<'vec3'>) =>
      vec3(
        v2.x.mul(d.x).add(v2.y.mul(d.z)).mul(v1.x),
        d.y.mul(v1.y),
        v2.x.mul(d.z).sub(v2.y.mul(d.x)).mul(v1.z),
      );
    const a = toLocal(origin.sub(center)).toVar();
    const b = toLocal(viewDir).toVar();
    const bb = max(dot(b, b), float(1e-8));
    const ab = dot(a, b);
    const tStar = ab.negate().div(bb).toVar();
    const m = dot(a, a).sub(ab.mul(ab).div(bb)).toVar();
    // Past the far end of the ray, or the ray never comes near the bank
    If(m.lessThan(CULL_EXPONENT).and(tStar.lessThan(t1.add(float(3.0).div(sqrt(bb))))), () => {
      const sb = sqrt(bb);
      const along = erfNode(sb.mul(t1.sub(tStar))).sub(erfNode(sb.mul(tStar.negate())));
      const depthAtPeak = exp(m.negate()).mul(float(SQRT_PI_HALF).div(sb)).mul(along);

      // Noise at the densest point the ray passes: billows a few meters across, drifting with the wind
      const nearest = origin.add(viewDir.mul(min(max(tStar, float(0.0)), t1))).toVar();
      const np = vec2(nearest.x, nearest.z)
        .add(vec2(nearest.y.mul(0.7), nearest.y.mul(-0.4)))
        .sub(windOffset)
        .mul(ctx.uLocalFogNoiseInvScale)
        .add(vec2(v1.w, v1.w.mul(0.61)));
      const n = valueNoise2(np, 5)
        .mul(0.65)
        .add(valueNoise2(np.mul(2.31).add(vec2(7.9, 3.3)), 9).mul(0.35));
      const thickness = max(
        float(1.0).add(n.sub(0.5).mul(4.0).mul(ctx.uLocalFogNoiseStrength)),
        float(0.0),
      );
      const depth = v0.w.mul(depthAtPeak).mul(thickness).toVar();

      // The bank's own depth toward the Sun from that point, so its sunward side is bright and its far side dim
      const as = toLocal(nearest.sub(center));
      const bs = toLocal(ctx.uSunDir);
      const bsbs = max(dot(bs, bs), float(1e-8));
      const asbs = dot(as, bs);
      const tSun = asbs.negate().div(bsbs);
      const mSun = dot(as, as).sub(asbs.mul(asbs).div(bsbs));
      const sbs = sqrt(bsbs);
      const sunDepth = v0.w
        .mul(thickness)
        .mul(exp(mSun.negate()))
        .mul(float(SQRT_PI_HALF).div(sbs))
        .mul(float(1.0).add(erfNode(sbs.mul(tSun))));
      const sunLit = exp(sunDepth.negate()).mul(cloudSunShadow(ctx, nearest));

      totalDepth.addAssign(depth);
      weightedLight.addAssign(ambient.add(sunScatter.mul(sunLit)).mul(depth));
    });
  });

  const transmittance = exp(totalDepth.negate());
  const inscatter = weightedLight.div(max(totalDepth, float(1e-6))).mul(ctx.uLocalFogAlbedo);
  return { transmittance, inscatter };
}
