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
import { type LumenPassContext, MAX_SHADOW_TRACED_LIGHTS } from './lumen-types.ts';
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
  /**
   * Scale of the brightness that may change every frame (default 1), for a flicker or a fade. Unlike a change
   * of `intensity` or `color`, it does not shorten the GI and reflection histories, so the light bounced from
   * it trails its changes a little.
   */
  gain?: number;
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
 * still leaves the inner cone at full brightness: the narrowest outer cone (0.5 deg) is 3.8e-5 off its axis.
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
    out[o + 15] = Math.max(0, l.gain ?? 1);
  });
  return chosen.length;
}

export interface PackedLocalLights {
  data: Float32Array;
  sources: Int32Array;
  count: number;
}

const PLACEMENT_FLOATS: readonly boolean[] = Array.from(
  { length: LOCAL_LIGHT_FLOATS },
  (_, f) => f <= 2 || (f >= 8 && f <= 10),
);

const RANGE_FLOAT = 14;
/** Where a packed light keeps its `gain`, which the GI does not react to (see `compareLocalLights`). */
export const LOCAL_LIGHT_GAIN_FLOAT = 15;
const MAX_MOVE_SHARE_OF_RANGE = 0.5;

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
      if (f === LOCAL_LIGHT_GAIN_FLOAT || prev.data[o + f] === next.data[o + f]) continue;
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
 * Computes the exact world-space union AABB `[minX, minY, minZ, maxX, maxY, maxZ]` of the first `count`
 * packed local lights in `data`, tightening acute spotlights (`cosOuter > 0`) to their true cone reach.
 */
export function computePackedLocalLightBounds(
  data: Float32Array,
  count: number,
): [number, number, number, number, number, number] {
  if (count <= 0) return [1e9, 1e9, 1e9, -1e9, -1e9, -1e9];
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let slot = 0; slot < count; slot++) {
    const o = slot * LOCAL_LIGHT_FLOATS;
    const px = data[o];
    const py = data[o + 1];
    const pz = data[o + 2];
    const dx = data[o + 8];
    const dy = data[o + 9];
    const dz = data[o + 10];
    const cosOuter = data[o + 11];
    const r = data[o + RANGE_FLOAT];

    if (cosOuter <= 0) {
      if (px - r < minX) minX = px - r;
      if (px + r > maxX) maxX = px + r;
      if (py - r < minY) minY = py - r;
      if (py + r > maxY) maxY = py + r;
      if (pz - r < minZ) minZ = pz - r;
      if (pz + r > maxZ) maxZ = pz + r;
    } else {
      const sinOuter = Math.sqrt(Math.max(0, 1 - cosOuter * cosOuter));
      const coneReach = (dk: number) => {
        if (dk >= cosOuter) return 1;
        return Math.max(0, dk * cosOuter + Math.sqrt(Math.max(0, 1 - dk * dk)) * sinOuter);
      };
      const rxNeg = px - r * coneReach(-dx);
      const rxPos = px + r * coneReach(dx);
      const ryNeg = py - r * coneReach(-dy);
      const ryPos = py + r * coneReach(dy);
      const rzNeg = pz - r * coneReach(-dz);
      const rzPos = pz + r * coneReach(dz);
      if (rxNeg < minX) minX = rxNeg;
      if (rxPos > maxX) maxX = rxPos;
      if (ryNeg < minY) minY = ryNeg;
      if (ryPos > maxY) maxY = ryPos;
      if (rzNeg < minZ) minZ = rzNeg;
      if (rzPos > maxZ) maxZ = rzPos;
    }
  }

  return [minX - 1e-3, minY - 1e-3, minZ - 1e-3, maxX + 1e-3, maxY + 1e-3, maxZ + 1e-3];
}

export function localLightPickNoise(
  stream: Node<'uint'>,
  frameIndex: Node<'float'>,
): Node<'float'> {
  return hash(stream.mul(uint(0x9e3779b9)).add(frameIndex.toUint()));
}

type TraceVisibilityRay = ReturnType<typeof createVisibilityTraceHelpers>['traceVisibilityRay'];

export interface LocalLightSurface {
  position: Node<'vec3'>;
  normal: Node<'vec3'>;
  shadowOrigin: Node<'vec3'>;
}

export interface LocalLightSample {
  position: Node<'vec3'>;
  dir: Node<'vec3'>;
  dist: Node<'float'>;
  nDotL: Node<'float'>;
  light: Node<'vec3'>;
  sourceRadius: Node<'float'>;
  castsShadows: Node<'float'>;
}

export type LocalLightCap =
  | { albedo: Node<'vec3'>; headroom: Node<'vec3'>; headroomLuma?: undefined }
  | { albedo: Node<'vec3'>; headroomLuma: Node<'float'>; headroom?: undefined };

const LUMA = vec3(0.2126, 0.7152, 0.0722);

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

  /**
   * Branchless evaluation of one packed local light (`v0..v3` lie in a single 64-byte uniform cache line
   * shared across the SIMDgroup, avoiding divergent `If` masks and `.toVar()` register pressure in `ScreenGi`).
   */
  const sampleLight = (index: Node<'int'>, surface: LocalLightSurface): LocalLightSample => {
    const base = index.mul(int(LOCAL_LIGHT_VEC4_COUNT)).toUint();
    const v0 = lights.element(base);
    const v1 = lights.element(base.add(uint(1)));
    const v2 = lights.element(base.add(uint(2)));
    const v3 = lights.element(base.add(uint(3)));

    const toLight = v0.xyz.sub(surface.position);
    const dist2 = max(dot(toLight, toLight), float(1e-8));
    const dist = sqrt(dist2);
    const dir = toLight.div(dist);

    const rangeRatio2 = dist2.mul(v0.w);
    const window = max(float(1.0).sub(rangeRatio2.mul(rangeRatio2)), float(0.0));
    const falloff = window
      .mul(window)
      .div(max(dist2, float(MIN_LIGHT_DISTANCE_METERS * MIN_LIGHT_DISTANCE_METERS)));

    const cosAngle = dot(dir.negate(), v2.xyz);
    const cone = clamp(cosAngle.sub(v2.w).mul(v3.x), float(0.0), float(1.0));

    return {
      position: v0.xyz,
      dir,
      dist,
      nDotL: max(dot(surface.normal, dir), float(0.0)),
      light: v1.xyz.mul(falloff.mul(cone.mul(cone)).mul(v3.w)),
      sourceRadius: v1.w,
      castsShadows: v3.y,
    };
  };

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

  const inLightUnion = (pos: Node<'vec3'>) =>
    pos.x
      .greaterThanEqual(ctx.uLocalLightMin.x)
      .and(pos.x.lessThanEqual(ctx.uLocalLightMax.x))
      .and(pos.y.greaterThanEqual(ctx.uLocalLightMin.y))
      .and(pos.y.lessThanEqual(ctx.uLocalLightMax.y))
      .and(pos.z.greaterThanEqual(ctx.uLocalLightMin.z))
      .and(pos.z.lessThanEqual(ctx.uLocalLightMax.z));

  /**
   * Calls `body` with each light that reaches the surface. Of the scene's own lights, only those that light it the
   * most get a shadow ray, as many as `uShadowTracedLights`; the rest take the average visibility those rays
   * found, weighted by their light. A scene's lights that light one spot together mostly hang near each other (a
   * row of wall washers on one track), so what blocks the strongest also blocks the rest, and a wall lit by eight
   * washers costs two rays a pixel instead of eight. An effect's light (an explosion's flash) is nowhere near the
   * fixtures and comes and goes, so it always gets a ray of its own and never stands in for them.
   */
  const forEachLocalLight = (
    surfaceIn: LocalLightSurface,
    maxSteps: number,
    body: (s: LocalLightSample, lit: Node<'vec3'>) => void,
  ): void => {
    const surface = copySurface(surfaceIn);
    If(count.greaterThan(int(0)).and(inLightUnion(surface.position)), () => {
      const sceneCount = ctx.uSceneLightCount.toInt();
      // Cheap geometry first: the light's range covers the surface and the surface faces it
      const reaches = (i: Node<'int'>) => {
        const v0 = lights.element(i.mul(int(LOCAL_LIGHT_VEC4_COUNT)).toUint());
        const toL = v0.xyz.sub(surface.position);
        return dot(toL, toL).mul(v0.w).lessThan(1.0).and(dot(surface.normal, toL).greaterThan(0.0));
      };
      const hasLight = (s: LocalLightSample) => dot(s.light, LUMA).greaterThan(1e-6);

      // The scene's shadow-casting lights that light this surface the most, strongest first, and whether any
      // light reaches it at all
      const slotIndex = Array.from({ length: MAX_SHADOW_TRACED_LIGHTS }, () => int(-1).toVar());
      const slotWeight = Array.from({ length: MAX_SHADOW_TRACED_LIGHTS }, () => float(0.0).toVar());
      const anyLight = uint(0).toVar();
      // Whether one of the scene's own lights reaches it; an effect's light alone needs no last pass over them
      const anySceneLight = uint(0).toVar();
      Loop(count, ({ i }) => {
        If(reaches(int(i)), () => {
          const s = sampleLight(int(i), surface);
          const candWeight = dot(s.light, LUMA).mul(s.nDotL).toVar();
          const candIndex = int(i).toVar();
          If(hasLight(s), () => {
            anyLight.assign(uint(1));
            If(int(i).lessThan(sceneCount), () => {
              anySceneLight.assign(uint(1));
            });
          });
          If(
            hasLight(s).and(int(i).lessThan(sceneCount)).and(s.castsShadows.greaterThan(0.5)),
            () => {
              // Carry the candidate down the slots, swapping it with each weaker one
              for (let k = 0; k < MAX_SHADOW_TRACED_LIGHTS; k++) {
                If(candWeight.greaterThan(slotWeight[k]), () => {
                  const w = slotWeight[k].toVar();
                  const idx = slotIndex[k].toVar();
                  slotWeight[k].assign(candWeight);
                  slotIndex[k].assign(candIndex);
                  candWeight.assign(w);
                  candIndex.assign(idx);
                });
              }
            },
          );
        });
      });

      If(anyLight.equal(uint(1)), () => {
        const traced = ctx.uShadowTracedLights.toInt();
        // A slot past the preset's count is not traced: its light takes the average like the rest
        for (let k = 0; k < MAX_SHADOW_TRACED_LIGHTS; k++) {
          If(int(k).greaterThanEqual(traced), () => {
            slotIndex[k].assign(int(-1));
          });
        }
        const slotAt = (k: Node<'int'>) => {
          let picked: Node<'int'> = slotIndex[MAX_SHADOW_TRACED_LIGHTS - 1];
          for (let j = MAX_SHADOW_TRACED_LIGHTS - 2; j >= 0; j--) {
            picked = select(k.equal(int(j)), slotIndex[j], picked);
          }
          return picked;
        };

        // One shader loop traces every ray, so the shader holds a single copy of the trace: first the slots, then
        // each effect light, which is lit right here as it gets its ray
        const slotVis = slotIndex.map(() => vec3(1.0).toVar());
        const effectCount = count.sub(sceneCount);
        Loop(traced.add(effectCount), ({ i }) => {
          const e = int(i);
          const isSlot = e.lessThan(traced);
          const index = select(isSlot, slotAt(e), sceneCount.add(e.sub(traced))).toVar();
          If(index.greaterThanEqual(int(0)).and(isSlot.or(reaches(index))), () => {
            const s = sampleLight(index, surface);
            If(isSlot.or(hasLight(s)), () => {
              const vis = visibility(surface, s, maxSteps).toVar();
              If(isSlot, () => {
                for (let k = 0; k < MAX_SHADOW_TRACED_LIGHTS; k++) {
                  If(e.equal(int(k)), () => {
                    slotVis[k].assign(vis);
                  });
                }
              }).Else(() => {
                body(s, s.light.mul(vis));
              });
            });
          });
        });

        const visSum = vec3(0.0).toVar();
        const weightSum = float(0.0).toVar();
        for (let k = 0; k < MAX_SHADOW_TRACED_LIGHTS; k++) {
          If(slotIndex[k].greaterThanEqual(int(0)), () => {
            visSum.addAssign(slotVis[k].mul(slotWeight[k]));
            weightSum.addAssign(slotWeight[k]);
          });
        }
        const otherVis = visSum.div(max(weightSum, float(1e-8))).toVar();

        If(anySceneLight.equal(uint(1)), () => {
          Loop(sceneCount, ({ i }) => {
            If(reaches(int(i)), () => {
              const s = sampleLight(int(i), surface);
              If(hasLight(s), () => {
                const vis = select(s.castsShadows.greaterThan(0.5), otherVis, vec3(1.0)).toVar();
                for (let k = 0; k < MAX_SHADOW_TRACED_LIGHTS; k++) {
                  If(slotIndex[k].equal(int(i)), () => {
                    vis.assign(slotVis[k]);
                  });
                }
                body(s, s.light.mul(vis));
              });
            });
          });
        });
      });
    });
  };

  const sampleOneLocalLight = (
    surfaceIn: LocalLightSurface,
    randIn: Node<'float'>,
    maxSteps: number,
    capIn?: LocalLightCap,
  ): Node<'vec3'> => {
    const surface = copySurface(surfaceIn);
    const rand = clamp(randIn, float(0.0), float(1.0)).toVar();
    const capAlbedo = capIn ? capIn.albedo.toVar() : null;
    const capHeadroomRgb = capIn?.headroom ? capIn.headroom.toVar() : null;
    const capHeadroomLuma = capIn?.headroomLuma ? capIn.headroomLuma.toVar() : null;
    const result = vec3(0.0).toVar();
    If(count.greaterThan(int(0)).and(inLightUnion(surface.position)), () => {
      const total = float(0.0).toVar();
      const pickPeakPerTotal = vec3(0.0).toVar();
      const pickPeakLumaPerTotal = float(0.0).toVar();
      Loop(count, ({ i }) => {
        const s = sampleLight(int(i), surface);
        const weight = dot(s.light, LUMA).mul(s.nDotL).toVar();
        total.addAssign(weight);
        if (capHeadroomRgb) {
          If(weight.greaterThan(0.0), () => {
            pickPeakPerTotal.assign(max(pickPeakPerTotal, s.light.mul(s.nDotL).div(weight)));
          });
        } else if (capHeadroomLuma && capAlbedo) {
          If(weight.greaterThan(0.0), () => {
            pickPeakLumaPerTotal.assign(
              max(pickPeakLumaPerTotal, dot(capAlbedo.mul(s.light), LUMA).mul(s.nDotL).div(weight)),
            );
          });
        }
      });

      const pickOne = () => {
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

      const sumAll = () => {
        Loop(count, ({ i }) => {
          const s = sampleLight(int(i), surface);
          If(dot(s.light, LUMA).mul(s.nDotL).greaterThan(0.0), () => {
            result.addAssign(s.light.mul(s.nDotL).mul(visibility(surface, s, maxSteps)));
          });
        });
      };

      If(total.greaterThan(1e-6), () => {
        if (!capAlbedo) {
          pickOne();
          return;
        }
        if (capHeadroomRgb) {
          const peak = capAlbedo.mul(pickPeakPerTotal).mul(total);
          const overshoot = min(peak.sub(capHeadroomRgb), capHeadroomRgb);
          If(max(overshoot.x, max(overshoot.y, overshoot.z)).greaterThan(0.0), sumAll).Else(
            pickOne,
          );
        } else if (capHeadroomLuma) {
          const peakLuma = pickPeakLumaPerTotal.mul(total);
          If(peakLuma.greaterThan(capHeadroomLuma), sumAll).Else(pickOne);
        }
      });
    });
    return result;
  };

  return { forEachLocalLight, sampleOneLocalLight };
}
