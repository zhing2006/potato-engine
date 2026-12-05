import { abs, dot, exp, float, length, max, min, normalize, select, sqrt, vec3 } from 'three/tsl';
import type { Node } from 'three/webgpu';
import type { LumenPassContext } from './lumen-types.ts';

/**
 * Exponential height fog: haze whose density thins exponentially with height, integrated analytically along the
 * view ray. It is lit by the sky near the horizon in the direction looked at, so distant ground fades into the
 * horizon sky, plus a forward-scattering glow of the key light (Henyey-Greenstein phase).
 */
export interface HeightFogParams {
  enabled: boolean;
  /** Extinction per meter at `baseHeightMeters`. */
  density: number;
  /** World height in meters where the density equals `density`. */
  baseHeightMeters: number;
  /** How fast the density thins with height, per meter (0 = the same density at every height). */
  heightFalloff: number;
  /** Distance from the camera in meters before which there is no fog. */
  startDistanceMeters: number;
  /** Tint multiplied into the light the fog scatters toward the camera. */
  color: [number, number, number];
  /** Strength of the key light (Sun or Moon) the fog scatters, relative to a white diffuser. */
  sunScatter: number;
  /** Henyey-Greenstein anisotropy of that scattering (0 = even in every direction, toward 1 = glow around the Sun). */
  sunAnisotropy: number;
  /** Largest share of the background the fog may hide (0..1). */
  maxOpacity: number;
}

export const DEFAULT_HEIGHT_FOG_PARAMS: HeightFogParams = {
  enabled: false,
  density: 0.02,
  baseHeightMeters: 0,
  heightFalloff: 0.1,
  startDistanceMeters: 0,
  color: [1, 1, 1],
  sunScatter: 0.3,
  sunAnisotropy: 0.6,
  maxOpacity: 1,
};

/** Distance the sky behind everything is fogged as if it were at, in meters. */
export const HEIGHT_FOG_SKY_DISTANCE_METERS = 2000;

/** Largest exponent of the height term, so a camera far below the base height does not overflow. */
const MAX_HEIGHT_EXPONENT = 30;

/**
 * Share of the light from `distance` meters along `viewDir` that gets through the fog to the camera: 1 with the
 * fog off.
 */
export function heightFogTransmittance(
  ctx: LumenPassContext,
  viewDir: Node<'vec3'>,
  distance: Node<'float'>,
): Node<'float'> {
  const start = min(ctx.uFogStart, distance);
  const len = max(distance.sub(start), float(0.0));
  const startY = ctx.uCameraPos.y.add(viewDir.y.mul(start));
  const k = ctx.uFogFalloff;
  const heightTerm = min(k.mul(ctx.uFogBaseHeight.sub(startY)), float(MAX_HEIGHT_EXPONENT));
  const densityAtStart = ctx.uFogDensity.mul(exp(heightTerm));

  // Integral of exp(-k * vy * s) over [0, len]; its series stands in where k * vy * len is near 0
  const kv = k.mul(viewDir.y);
  const x = kv.mul(len);
  const safeKv = select(abs(kv).greaterThan(1e-6), kv, float(1e-6));
  const integral = select(
    abs(x).greaterThan(1e-4),
    float(1.0).sub(exp(x.negate())).div(safeKv),
    len.mul(float(1.0).sub(x.mul(0.5))),
  );
  const opticalDepth = max(densityAtStart.mul(integral), float(0.0));
  const transmittance = max(exp(opticalDepth.negate()), float(1.0).sub(ctx.uFogMaxOpacity));
  return select(ctx.uFogEnabled.greaterThan(0.5), transmittance, float(1.0));
}

/** Radiance the fog scatters toward the camera along `viewDir`, where it hides everything behind it. */
export function heightFogInscatter(ctx: LumenPassContext, viewDir: Node<'vec3'>): Node<'vec3'> {
  // The sky just above the horizon in the direction looked at
  const flat = vec3(viewDir.x, 0.0, viewDir.z);
  const horizonDir = normalize(flat.add(vec3(0.0, max(length(flat), float(1e-3)).mul(0.06), 0.0)));
  const skyLight = ctx.sky.skyRadiance(horizonDir);

  // The key light's forward scattering: pi times the phase, so a sunScatter of 1 scatters like a white diffuser
  const g = ctx.uFogAnisotropy;
  const g2 = g.mul(g);
  const cosTheta = dot(viewDir, ctx.uSunDir);
  const base = max(float(1.0).add(g2).sub(g.mul(cosTheta).mul(2.0)), float(1e-4));
  const piPhase = float(1.0)
    .sub(g2)
    .div(base.mul(sqrt(base)).mul(4.0));
  const sunLight = ctx.uSunColor.mul(piPhase.mul(ctx.uFogSunScatter));

  return skyLight.add(sunLight).mul(ctx.uFogColor);
}
