import {
  Break,
  clamp,
  dot,
  float,
  hash,
  If,
  int,
  Loop,
  length,
  max,
  min,
  select,
  sqrt,
  uint,
  vec3,
} from 'three/tsl';
import type { Node } from 'three/webgpu';
import type { LumenPassContext } from './lumen-types.ts';
import type { createVisibilityTraceHelpers } from './lumen-visibility-trace.ts';

/**
 * Point and spot lights, lit analytically like the Sun: each surface works out the light from the light's
 * position, falloff and cone, then traces a voxel shadow ray toward it. They light the meshes as well, but
 * meshes cast no shadows from them.
 */
export interface LocalLight {
  /** `point` shines every way; `spot` within a cone around `direction`. */
  type: 'point' | 'spot';
  positionMeters: readonly [number, number, number];
  /** Linear RGB colour, scaled by `intensity`. */
  color: readonly [number, number, number];
  /**
   * Light on a surface facing the light from 1m away, in the units of the Sun's direct light (about 3.5 at
   * noon). It falls off with the square of the distance.
   */
  intensity: number;
  /**
   * Distance at which the light has faded out, in meters. Keep it no longer than the light needs: every
   * surface within it traces a shadow ray toward the light, and rays longer than about 10m may run out of
   * steps in cluttered rooms and read as shadowed.
   */
  rangeMeters: number;
  /** Spot only: where the cone points. Need not be normalized. */
  direction?: readonly [number, number, number];
  /** Spot only: half-angle at which the cone has faded to nothing, in degrees (default 30, at most 89). */
  outerConeDeg?: number;
  /** Spot only: half-angle of the cone's full-brightness core, in degrees (default 3/4 of the outer angle). */
  innerConeDeg?: number;
  /** Radius of the bulb, which widens the highlights it makes on smooth finishes (default 0.03m). */
  sourceRadiusMeters?: number;
  /** Whether voxels shadow the light (default true). Off, it costs no rays but shines through walls. */
  castsShadows?: boolean;
}

/** Most local lights a frame lights with; past it, the ones nearest the camera are kept. */
export const MAX_LOCAL_LIGHTS = 32;
/** vec4s per light in the GPU buffer (see `packLocalLights`). */
export const LOCAL_LIGHT_VEC4_COUNT = 4;
export const LOCAL_LIGHT_FLOATS = LOCAL_LIGHT_VEC4_COUNT * 4;

const DEFAULT_OUTER_CONE_DEG = 30;
const MAX_CONE_DEG = 89;
const DEFAULT_SOURCE_RADIUS_METERS = 0.03;
/** Packed outer cosine of a point light: every direction lies inside its "cone". */
const POINT_LIGHT_COS_OUTER = -2;
/**
 * Smallest gap between the cosines of a spot's inner and outer cones. Narrower is taken as a hard edge, which
 * still leaves the inner cone at full brightness: the narrowest outer cone (0.5°) is 3.8e-5 off its axis.
 */
const MIN_CONE_COS_GAP = 1e-6;
/** Closest a surface counts as being to a light, so the falloff stays finite at the bulb. */
const MIN_LIGHT_DISTANCE_METERS = 0.05;
/** How far short of the light a shadow ray stops, so the fixture the light hangs from does not shadow it. */
const SHADOW_RAY_CLEARANCE_METERS = 0.03;
/**
 * Voxel steps of a shadow ray toward a local light on screen, and in the GI and reflection passes. A ray that
 * runs out of steps reads as shadowed; 160 crosses a 10m diagonal of cluttered voxels.
 */
export const LOCAL_LIGHT_SHADOW_STEPS = 160;
export const LOCAL_LIGHT_GI_SHADOW_STEPS = 128;

function isFiniteVec3(v: readonly number[] | undefined): v is readonly [number, number, number] {
  return v !== undefined && v.length === 3 && v.every(Number.isFinite);
}

function isUsable(l: LocalLight): boolean {
  return (
    Number.isFinite(l.rangeMeters) &&
    l.rangeMeters > 0 &&
    Number.isFinite(l.intensity) &&
    l.intensity > 0 &&
    isFiniteVec3(l.positionMeters) &&
    isFiniteVec3(l.color) &&
    l.color.some((c) => c > 0) &&
    (l.type === 'point' || (isFiniteVec3(l.direction) && l.direction.some((c) => c !== 0)))
  );
}

/**
 * Writes up to `MAX_LOCAL_LIGHTS` lights into `out` and returns how many it wrote. Lights that cannot shine
 * (no range, no intensity, black, malformed) are skipped. With more lights than fit, the ones whose reach comes
 * nearest the camera are kept. Either way they keep their order in `lights`. `sources`, when given, receives
 * each packed light's index in `lights` and needs room for as many lights as `out`.
 *
 * Layout per light, in vec4s:
 * 0. position (xyz), 1 / range² (w)
 * 1. colour × intensity (rgb), bulb radius (w)
 * 2. spot axis (xyz, zero for a point light), cosine of the outer half-angle (w, -2 for a point light)
 * 3. 1 / (inner cosine - outer cosine) (x, 1 for a point light), casts shadows (y, 1 or 0), range (z), 0 (w)
 */
export function packLocalLights(
  lights: readonly LocalLight[],
  cameraPos: readonly [number, number, number],
  out: Float32Array,
  sources?: Int32Array,
): number {
  const usable: number[] = [];
  lights.forEach((l, i) => {
    if (isUsable(l)) usable.push(i);
  });
  const capacity = Math.min(MAX_LOCAL_LIGHTS, Math.floor(out.length / LOCAL_LIGHT_FLOATS));
  let chosen = usable;
  if (usable.length > capacity) {
    const reachGap = (i: number) => {
      const p = lights[i].positionMeters;
      return Math.max(
        0,
        Math.hypot(p[0] - cameraPos[0], p[1] - cameraPos[1], p[2] - cameraPos[2]) -
          lights[i].rangeMeters,
      );
    };
    // Which lights are kept depends on the camera, but not the order they are packed in, so a camera moving
    // among the same lights leaves the buffer as it was
    chosen = usable
      .map((i) => ({ i, gap: reachGap(i) }))
      .sort((a, b) => a.gap - b.gap)
      .slice(0, capacity)
      .map((e) => e.i)
      .sort((a, b) => a - b);
  }

  chosen.forEach((source, slot) => {
    const l = lights[source];
    if (sources) sources[slot] = source;
    const o = slot * LOCAL_LIGHT_FLOATS;
    out[o] = l.positionMeters[0];
    out[o + 1] = l.positionMeters[1];
    out[o + 2] = l.positionMeters[2];
    out[o + 3] = 1 / (l.rangeMeters * l.rangeMeters);
    out[o + 4] = Math.max(0, l.color[0]) * l.intensity;
    out[o + 5] = Math.max(0, l.color[1]) * l.intensity;
    out[o + 6] = Math.max(0, l.color[2]) * l.intensity;
    out[o + 7] = Math.max(0, l.sourceRadiusMeters ?? DEFAULT_SOURCE_RADIUS_METERS);
    if (l.type === 'spot' && l.direction) {
      const [dx, dy, dz] = l.direction;
      const len = Math.hypot(dx, dy, dz);
      const outerDeg = Math.min(
        MAX_CONE_DEG,
        Math.max(0.5, l.outerConeDeg ?? DEFAULT_OUTER_CONE_DEG),
      );
      const innerDeg = Math.min(outerDeg, Math.max(0, l.innerConeDeg ?? outerDeg * 0.75));
      const cosOuter = Math.cos((outerDeg * Math.PI) / 180);
      const cosInner = Math.cos((innerDeg * Math.PI) / 180);
      out[o + 8] = dx / len;
      out[o + 9] = dy / len;
      out[o + 10] = dz / len;
      out[o + 11] = cosOuter;
      out[o + 12] = 1 / Math.max(MIN_CONE_COS_GAP, cosInner - cosOuter);
    } else {
      out[o + 8] = 0;
      out[o + 9] = 0;
      out[o + 10] = 0;
      out[o + 11] = POINT_LIGHT_COS_OUTER;
      out[o + 12] = 1;
    }
    out[o + 13] = l.castsShadows === false ? 0 : 1;
    out[o + 14] = l.rangeMeters;
    out[o + 15] = 0;
  });
  return chosen.length;
}

/** The lights of one frame as `packLocalLights` wrote them. */
export interface PackedLocalLights {
  data: Float32Array;
  sources: Int32Array;
  count: number;
}

/** Floats of a packed light that only place it: position and spot axis. */
const PLACEMENT_FLOATS: readonly boolean[] = Array.from(
  { length: LOCAL_LIGHT_FLOATS },
  (_, f) => f <= 2 || (f >= 8 && f <= 10),
);

/** Float of a packed light that holds its range. */
const RANGE_FLOAT = 14;
/**
 * Farthest a light moves in one update, as a share of its range, and still counts as the same light moving.
 * A carried light never goes this far between frames; a light that does was put somewhere else, or another
 * light took its index, and either way its light falls on other surfaces.
 */
const MAX_MOVE_SHARE_OF_RANGE = 0.5;

/**
 * How the lights changed between two frames: `moved` when the same lights only moved or turned (a carried
 * flashlight), `changed` when one came or went, jumped more than half its range, or changed its colour,
 * brightness, reach, cone or shadows. A light is known by its index in the array the host passed.
 */
export function compareLocalLights(
  prev: PackedLocalLights,
  next: PackedLocalLights,
): 'same' | 'moved' | 'changed' {
  if (prev.count !== next.count) return 'changed';
  let moved = false;
  for (let slot = 0; slot < next.count; slot++) {
    if (prev.sources[slot] !== next.sources[slot]) return 'changed';
    const o = slot * LOCAL_LIGHT_FLOATS;
    let slotMoved = false;
    for (let f = 0; f < LOCAL_LIGHT_FLOATS; f++) {
      if (prev.data[o + f] === next.data[o + f]) continue;
      if (!PLACEMENT_FLOATS[f]) return 'changed';
      slotMoved = true;
    }
    if (!slotMoved) continue;
    const jump = Math.hypot(
      next.data[o] - prev.data[o],
      next.data[o + 1] - prev.data[o + 1],
      next.data[o + 2] - prev.data[o + 2],
    );
    if (jump > next.data[o + RANGE_FLOAT] * MAX_MOVE_SHARE_OF_RANGE) return 'changed';
    moved = true;
  }
  return moved ? 'moved' : 'same';
}

/**
 * Uniform random number in [0, 1] for picking a light, from a stream (which probe or pixel and which of its
 * rays) and the frame. It must not follow from the noise that aimed the ray: a pick tied to the ray's direction
 * gives each direction its own light, and what the rays bring back is biased.
 */
export function localLightPickNoise(
  stream: Node<'uint'>,
  frameIndex: Node<'float'>,
): Node<'float'> {
  // A Weyl step keeps neighbouring streams apart before the PCG hash mixes them with the frame
  return hash(stream.mul(uint(0x9e3779b9)).add(frameIndex.toUint()));
}

type TraceVisibilityRay = ReturnType<typeof createVisibilityTraceHelpers>['traceVisibilityRay'];

/** Where the local lights are worked out. */
export interface LocalLightSurface {
  /** The point on the surface: distance, falloff and cone are measured from here. */
  position: Node<'vec3'>;
  normal: Node<'vec3'>;
  /** Where the shadow rays start: the point lifted off its surface along the normal, as for the Sun's. */
  shadowOrigin: Node<'vec3'>;
}

/** What one light brings to a point, before its shadow ray. */
export interface LocalLightSample {
  /** Where the light is. */
  position: Node<'vec3'>;
  /** Unit vector from the point toward the light. */
  dir: Node<'vec3'>;
  dist: Node<'float'>;
  nDotL: Node<'float'>;
  /** Light arriving along `dir` on a surface facing the light, in the units of the Sun's light. */
  light: Node<'vec3'>;
  sourceRadius: Node<'float'>;
  castsShadows: Node<'float'>;
}

/**
 * A per-channel cap that the caller applies to what a GI ray brings back from a surface, after adding the
 * local lights to the rest: `min(rest + albedo × local, rest + headroom)`.
 */
export interface LocalLightCap {
  /** Albedo of the surface, which the local lights' estimate is multiplied by. */
  albedo: Node<'vec3'>;
  /** How far the rest of what the ray brings back is below the cap; zero or less where it is already at it. */
  headroom: Node<'vec3'>;
}

const LUMA = vec3(0.2126, 0.7152, 0.0722);

/**
 * Shader helpers for the local lights.
 *
 * Every TSL loop calls its index `i` in the shader, and an index is written there as that bare name. An
 * expression of the caller's that reads its own loop's index would read the helpers' own index once it is
 * written inside their loops, so the helpers copy their inputs into variables before any loop starts. The
 * `body` of `forEachLocalLight` runs inside such a loop: read an enclosing loop's index there through a copy
 * made with `toVar()`.
 */
export function createLocalLightHelpers(
  ctx: LumenPassContext,
  traceVisibilityRay: TraceVisibilityRay,
) {
  const lights = ctx.localLights;
  const count = ctx.uLocalLightCount.toInt();

  const copySurface = (surface: LocalLightSurface): LocalLightSurface => ({
    position: surface.position.toVar(),
    normal: surface.normal.toVar(),
    shadowOrigin: surface.shadowOrigin.toVar(),
  });

  const sampleLight = (index: Node<'int'>, surface: LocalLightSurface): LocalLightSample => {
    const base = index.mul(int(LOCAL_LIGHT_VEC4_COUNT)).toUint();
    const v0 = lights.element(base);
    const v1 = lights.element(base.add(uint(1)));
    const v2 = lights.element(base.add(uint(2)));
    const v3 = lights.element(base.add(uint(3)));
    const toLight = v0.xyz.sub(surface.position).toVar();
    const dist2 = max(dot(toLight, toLight), float(1e-8)).toVar();
    const dist = sqrt(dist2).toVar();
    const dir = toLight.div(dist).toVar();
    const nDotL = max(dot(surface.normal, dir), float(0.0)).toVar();
    // Inverse-square falloff, windowed to reach zero at the range: (1 - (d / range)^4)^2
    const rangeRatio2 = dist2.mul(v0.w);
    const window = clamp(float(1.0).sub(rangeRatio2.mul(rangeRatio2)), float(0.0), float(1.0));
    const falloff = window
      .mul(window)
      .div(max(dist2, float(MIN_LIGHT_DISTANCE_METERS * MIN_LIGHT_DISTANCE_METERS)));
    const cone = clamp(dot(dir.negate(), v2.xyz).sub(v2.w).mul(v3.x), float(0.0), float(1.0));
    const light = v1.xyz.mul(falloff.mul(cone.mul(cone))).toVar();
    return {
      position: v0.xyz,
      dir,
      dist,
      nDotL,
      light,
      sourceRadius: v1.w,
      castsShadows: v3.y,
    };
  };

  /**
   * Share of the light that gets past the voxels: 0 in shadow, glass tint through glass. The ray runs from the
   * lifted shadow origin straight to the light, not along the surface point's direction to it, which would
   * miss a light close by.
   */
  const visibility = (
    surface: LocalLightSurface,
    s: LocalLightSample,
    maxSteps: number,
  ): Node<'vec3'> => {
    const vis = vec3(1.0).toVar();
    If(s.castsShadows.greaterThan(0.5), () => {
      const toLight = s.position.sub(surface.shadowOrigin).toVar();
      const dist = max(length(toLight), float(1e-6)).toVar();
      const ray = traceVisibilityRay(
        surface.shadowOrigin,
        toLight.div(dist),
        max(dist.sub(SHADOW_RAY_CLEARANCE_METERS), float(0.0)),
        maxSteps,
      );
      vis.assign(select(ray.clear.equal(uint(1)), ray.transmittance, vec3(0.0)));
    });
    return vis;
  };

  /**
   * Calls `body` for every light that reaches the surface, with the light after its shadow ray. For the direct
   * light seen on screen, where every light is wanted without noise.
   */
  const forEachLocalLight = (
    surfaceIn: LocalLightSurface,
    maxSteps: number,
    body: (s: LocalLightSample, lit: Node<'vec3'>) => void,
  ): void => {
    const surface = copySurface(surfaceIn);
    Loop(count, ({ i }) => {
      const s = sampleLight(int(i), surface);
      If(s.nDotL.greaterThan(0.0).and(dot(s.light, LUMA).greaterThan(1e-6)), () => {
        body(s, s.light.mul(visibility(surface, s, maxSteps)));
      });
    });
  };

  /**
   * Light of all the local lights on a surface (times the cosine, like the Sun's direct light in the GI
   * passes), estimated from one light picked in proportion to what it brings and one shadow ray toward it.
   * Noisy but unbiased, for the GI passes that average many such estimates. `rand` is uniform in [0, 1] and
   * independent of anything else the estimate depends on (see `localLightPickNoise`).
   *
   * A pick multiplies its light by how unlikely it was, so it can come out well above the true sum when other
   * lights are in shadow. With `cap`, wherever some pick could go past the cap, every light is summed with a
   * shadow ray each instead: the cap would cut the picks that came out high and keep the ones that came out
   * low, and darken the average. Below the cap, which is nearly everywhere, it stays one light and one ray.
   */
  const sampleOneLocalLight = (
    surfaceIn: LocalLightSurface,
    randIn: Node<'float'>,
    maxSteps: number,
    capIn?: LocalLightCap,
  ): Node<'vec3'> => {
    const surface = copySurface(surfaceIn);
    const rand = randIn.toVar();
    const cap = capIn && { albedo: capIn.albedo.toVar(), headroom: capIn.headroom.toVar() };
    const result = vec3(0.0).toVar();
    If(count.greaterThan(int(0)), () => {
      const total = float(0.0).toVar();
      // Per channel, the most a pick can bring back for each unit of `total`: a pick of light k brings back
      // at most its light over its weight, times the total
      const pickPeakPerTotal = vec3(0.0).toVar();
      Loop(count, ({ i }) => {
        const s = sampleLight(int(i), surface);
        const weight = dot(s.light, LUMA).mul(s.nDotL).toVar();
        total.addAssign(weight);
        if (cap) {
          If(weight.greaterThan(0.0), () => {
            pickPeakPerTotal.assign(max(pickPeakPerTotal, s.light.mul(s.nDotL).div(weight)));
          });
        }
      });

      const pickOne = () => {
        // Just under the total, so rounding in the running sum cannot leave nothing picked
        const target = rand.mul(total).mul(0.9999).toVar();
        const running = float(0.0).toVar();
        const picked = int(-1).toVar();
        Loop(count, ({ i }) => {
          const s = sampleLight(int(i), surface);
          const weight = dot(s.light, LUMA).mul(s.nDotL);
          running.addAssign(weight);
          If(running.greaterThan(target).and(weight.greaterThan(0.0)), () => {
            picked.assign(int(i));
            Break();
          });
        });
        If(picked.greaterThanEqual(int(0)), () => {
          const s = sampleLight(picked, surface);
          const weight = max(dot(s.light, LUMA).mul(s.nDotL), float(1e-8));
          result.assign(
            s.light
              .mul(s.nDotL)
              .mul(visibility(surface, s, maxSteps))
              .mul(total.div(weight)),
          );
        });
      };

      If(total.greaterThan(1e-6), () => {
        if (!cap) {
          pickOne();
          return;
        }
        // A channel needs every light when it has headroom left and a pick could use more than that. One
        // already at the cap stays there whatever the lights add.
        const peak = cap.albedo.mul(pickPeakPerTotal).mul(total);
        const overshoot = min(peak.sub(cap.headroom), cap.headroom);
        If(max(overshoot.x, max(overshoot.y, overshoot.z)).greaterThan(0.0), () => {
          Loop(count, ({ i }) => {
            const s = sampleLight(int(i), surface);
            If(dot(s.light, LUMA).mul(s.nDotL).greaterThan(0.0), () => {
              result.addAssign(s.light.mul(s.nDotL).mul(visibility(surface, s, maxSteps)));
            });
          });
        }).Else(pickOne);
      });
    });
    return result;
  };

  return { forEachLocalLight, sampleOneLocalLight };
}
