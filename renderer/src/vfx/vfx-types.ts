/**
 * Definitions of voxel effects: volumes of smoke, dust, fog and fire whose cells line up with the world's voxel
 * grid, solid blocks thrown about, point lights, and compound effects that choreograph multiple layers over time.
 * Effects live in the renderer only; the simulation never sees them.
 *
 * A definition is plain data (the host keeps it as JSON). Lengths are in meters unless they say cells.
 */

export type Vec3Tuple = readonly [number, number, number];

/** Side of a volume's cells: the world's voxels (0.1m), or half of one (0.05m). */
export type VfxCellSize = 0.1 | 0.05;

/** Side of a particle block: world voxel (0.1m), half (0.05m), or quarter (0.025m). */
export type VfxParticleCellSize = VfxCellSize | 0.025;

/**
 * A value over an effect's life: `[time, value]` keys with time from 0 (start) to 1 (end), in ascending order,
 * joined by straight lines. Before the first key and after the last the curve holds their values.
 */
export type VfxCurve = ReadonlyArray<readonly [number, number]>;

export interface VfxShape {
  /**
   * `sphere`: `size[0]` is the radius. `cylinder`: `size[0]` is the radius and `size[1]` the height, along
   * `up` from `center`. `cone`: like the cylinder, its radius running from `size[0]` at the foot to `size[2]`
   * at the top. `ring`: a torus in the plane perpendicular to `up`, with major radius `size[0]`, radial tube
   * half-width `size[1]` and vertical half-height `size[2]` (defaults to `size[1]` when <= 0). `plume`: a
   * rising mushroom column smoothly joining a vertical stem (`size[1]` tall) and an oblate billowing cap of
   * horizontal radius `size[0]` and vertical half-height `size[2]` (defaults to `0.55 * size[0]`). `flame`: a
   * teardrop multi-tongue crown standing on `center` along `up`, with base radius `size[0]`, peak height
   * `size[1]`, tip radius `size[2]`, leaping peripheral tongues, and a concentric core-to-rim heat field.
   */
  type: 'sphere' | 'cylinder' | 'cone' | 'ring' | 'plume' | 'flame';
  /** Where the shape sits at t = 0, relative to the point the layer is played at. */
  center: Vec3Tuple;
  /** Displacement added to `center` over the layer's lifetime (modulated by `lifetime.drift`). */
  drift?: Vec3Tuple;
  size: Vec3Tuple;
  /** Axis of a cylinder, cone, ring or plume; need not be normalized. */
  up: Vec3Tuple;
  /** Width of the band at the shape's edge over which the density falls to nothing. */
  softness: number;
}

export interface VfxNoise {
  /** Cycles per meter of the coarsest octave. */
  frequency: number;
  /** Octaves of fractal noise, 1 to 5; each is twice as fine and half as strong as the one before. */
  octaves: number;
  /**
   * How far the noise moves the density: density = shape * (1 + strength * noise), clamped at 0. The noise is
   * centred on 0 with a standard deviation of about 0.5, so a strength above 1 starts eating holes.
   */
  strength: number;
  /** Speed the noise pattern drifts at, in meters per second. */
  scroll: Vec3Tuple;
  /** Domain-warp offset distance in meters before sampling the main noise; 0 disables warping. */
  warp?: number;
  /**
   * 3D displacement in meters applied to sample position BEFORE evaluating the shape SDF, pushing organic
   * lobes and flame tongues outward to break rigid sphere/cone silhouettes; 0 disables shape warping.
   */
  shapeWarp?: number;
  /** Frequency multiplier for the shape-displacement field relative to `frequency` (default 0.75). */
  shapeWarpScale?: number;
  /** Density erosion floor in 0..0.95: densities below it become 0 and the remainder rescales to 0..1. */
  densityFloor?: number;
}

/** A colour of a temperature ramp: `t` from 0 (cold) to 1 (hot), `color` in linear RGB. */
export interface VfxGradientStop {
  t: number;
  color: Vec3Tuple;
}

export interface VfxVolumeColor {
  /** Share of the light a cell scatters, in linear RGB. Used when the volume does not glow. */
  albedo?: Vec3Tuple;
  /** When true, an albedo passed to `VfxSystem.play` overrides `albedo` (e.g. surface-tinted impact dust). */
  useSurfaceAlbedo?: boolean;
  /**
   * Makes the volume glow: its colour is looked up by temperature, which is the density times a factor falling
   * with height and times the brightness curve. Stops at the cold end are usually black, which reads as smoke.
   */
  gradient?: readonly VfxGradientStop[];
  /** Radiance of a glowing cell whose gradient colour is 1, in the units of the Sun's direct light. */
  brightness?: number;
  /** How much of its temperature a glowing cell loses per meter above the shape's centre. */
  heightFalloff?: number;
  /** Quantizes temperature into this many discrete colour bands (>= 2) for stylized voxel ramps; 0 is smooth. */
  steps?: number;
}

export interface VfxLifetime {
  /** How long the layer lasts in seconds. */
  seconds: number;
  /** Starts over when it ends instead of going away (fog or fire set in a map). */
  loop?: boolean;
  /** Scale of the shape's size over the layer's life. */
  size: VfxCurve;
  /** Scale of the density over the layer's life. */
  density: VfxCurve;
  /** Scale of a glowing volume's temperature, and of the layer's light, over its life. */
  brightness: VfxCurve;
  /** Progress (0..1+) of `shape.drift` over the layer's life; empty defaults to linear `t`. */
  drift?: VfxCurve;
}

/** Point light that goes with an effect that burns or flashes. */
export interface VfxLight {
  color: Vec3Tuple;
  /** As `LocalLight.intensity`; scaled by the brightness curve. */
  intensity: number;
  /** At most 6m: the light casts shadows, and every surface in range traces a ray toward it. */
  rangeMeters: number;
  /** Where the light sits, relative to the layer's origin (default: the shape's centre). */
  offset?: Vec3Tuple;
  /** Brightness wobble: `amplitude` is the share of the intensity it swings by, `speed` its rate in Hz. */
  flicker?: { amplitude: number; speed: number };
}

/** Sinusoidal 3D sway applied to floating particles such as embers and ash. */
export interface VfxParticleTurbulence {
  /** Peak acceleration in meters per second squared. */
  amplitude: number;
  /** Sway frequency in Hz. */
  frequency: number;
}

/** Trailing voxel cells drawn behind fast-moving particles to form velocity streaks. */
export interface VfxParticleTrail {
  /** Number of trailing cells behind the head (1..6). */
  length: number;
  /** Seconds between consecutive trail samples along the particle's velocity. */
  stepSeconds: number;
  /** Glow multiplier applied per step along the trail (default 0.55). */
  fade?: number;
}

/** Solid blocks thrown or emitted from a layer's origin. */
export interface VfxParticles {
  /** Number of blocks spawned in the initial burst (0 when using continuous `rate` only). */
  count: number;
  /** Continuous deterministic emission rate in blocks per second over `lifetime.seconds`. */
  rate?: number;
  /** Ellipsoidal spawn spread around the layer's origin, in meters. */
  spawnRadius?: Vec3Tuple;
  /** Random start delay range in seconds for burst blocks. */
  delay?: readonly [number, number];
  /** Speed range of a block at spawn, in meters per second. */
  speed: readonly [number, number];
  /** Half-angle of the cone the blocks are thrown into, around `direction` or the play direction. */
  spreadDeg: number;
  /** Fixed throwing direction for this layer; when omitted, uses the direction passed to `play`. */
  direction?: Vec3Tuple;
  /** Downward acceleration in meters per second squared (negative for buoyant rising embers). */
  gravity: number;
  /** Share of its speed a block loses per second. */
  drag: number;
  /** Optional 3D sway acceleration for buoyant embers or floating dust motes. */
  turbulence?: VfxParticleTurbulence;
  /** Response when entering a solid voxel: vanish (`kill`), ricochet (`bounce`), or bounce and rest (`settle`). */
  collision?: 'kill' | 'bounce' | 'settle';
  /** Restitution factor on bounce (0..1, default 0.45). */
  bounce?: number;
  /** Tangential speed kept on bounce (0..1, default 0.7). */
  friction?: number;
  /** Optional trailing voxel cells behind moving sparks. */
  trail?: VfxParticleTrail;
  /** Range of a block's life in seconds. */
  life: readonly [number, number];
  /** Colour of a block over its life (`t` from 0 to 1), in linear RGB. */
  color: readonly VfxGradientStop[];
  /** Quantizes the particle colour ramp into discrete bands when >= 2. */
  colorSteps?: number;
  /** When true, multiplies or replaces the block colour with the albedo passed to `VfxSystem.play`. */
  useSurfaceAlbedo?: boolean;
  /** When true, particles twinkle and wink out rapidly during the final 30% of their life (embers). */
  flicker?: boolean;
  /** How strongly a block glows in its colour over its life; 0 is no glow. */
  emissive: VfxCurve;
}

/**
 * Grows the volume outward from the point it is played at through the air cells connected to it, so walls hold
 * it back and doorways let it through.
 */
export interface VfxConnectivityGrowth {
  /** Steps (cells) the front has travelled when it stops. */
  maxSteps: number;
  /** Seconds the front takes to get there; it starts fast and slows down. */
  growSeconds: number;
  /** Steps behind the front over which the density rises to full. */
  frontSoftness: number;
  /** Seconds a cell that gets connected later (a wall was blown open) takes to fade in. */
  fadeInSeconds: number;
}

interface VfxLayerBase {
  /** Human-readable label shown in the viewer. */
  name?: string;
  /** Mutes the layer when false (handy while tuning in the viewer). */
  enabled?: boolean;
  /** Seconds after the effect starts before this layer becomes active (default 0). */
  delay?: number;
  /** Offset from the effect's play position, in meters (default [0, 0, 0]). */
  offset?: Vec3Tuple;
  /**
   * When true, interprets offsets, volume box/shape/scroll and particle spawn spread in a local frame whose +Y
   * aligns with the play `direction` (e.g. struck surface normal), while particle gravity remains world-down.
   */
  alignToDirection?: boolean;
  /** Cells of the volume's bounding box (required when `kind === 'volume'`). */
  size?: Vec3Tuple;
  /** Where in the box the layer's origin lies, as a share of its size (default: the middle). */
  origin?: Vec3Tuple;
  shape?: VfxShape;
  noise?: VfxNoise;
  color?: VfxVolumeColor;
  /** Share of the light a meter of full density blocks, as an extinction coefficient per meter (> 0). */
  extinction?: number;
  lifetime: VfxLifetime;
  /** Lets the volume shadow itself from the Sun; meant for large clouds and smoke. */
  selfShadow?: boolean;
  light?: VfxLight;
  particles?: VfxParticles;
  growByConnectivity?: VfxConnectivityGrowth;
}

/** A single playable layer: one volume (`0.1 | 0.05`), one particle emitter (`0.1 | 0.05 | 0.025`), or one light. */
export type VfxLayerDefinition =
  | (VfxLayerBase & { kind: 'volume'; cellSize?: VfxCellSize })
  | (VfxLayerBase & { kind: 'particles'; cellSize?: VfxParticleCellSize })
  | (VfxLayerBase & { kind: 'light'; cellSize?: VfxCellSize });

/** A single-layer effect definition (kept compatible with existing standalone definitions). */
export type VfxSingleEffectDefinition =
  | (VfxLayerBase & { kind: 'volume'; cellSize: VfxCellSize; size: Vec3Tuple })
  | (VfxLayerBase & { kind: 'particles'; cellSize: VfxParticleCellSize; size: Vec3Tuple })
  | (VfxLayerBase & { kind: 'light'; cellSize: VfxCellSize; size: Vec3Tuple });

/** A choreographed effect made of multiple timed volume, particle and light layers. */
export interface VfxCompoundEffectDefinition {
  kind: 'compound';
  /** When true, the whole effect loops (every layer runs on its own loop or wraps with `duration`). */
  loop?: boolean;
  /** Default `alignToDirection` for all layers of this effect (individual layers may override). */
  alignToDirection?: boolean;
  /** Optional explicit duration in seconds; omitted uses the longest enabled layer. */
  duration?: number;
  layers: readonly VfxLayerDefinition[];
}

export type VfxEffectDefinition = VfxSingleEffectDefinition | VfxCompoundEffectDefinition;

/** Returns the list of layers that make up an effect definition. */
export function effectLayers(definition: VfxEffectDefinition): readonly VfxLayerDefinition[] {
  return definition.kind === 'compound' ? definition.layers : [definition];
}

/** Duration in seconds of one layer (Infinity when it loops). */
export function layerDuration(layer: VfxLayerDefinition): number {
  if (layer.lifetime.loop) return Number.POSITIVE_INFINITY;
  if (layer.kind === 'particles' && layer.particles) {
    const spec = layer.particles;
    const maxLife = spec.life[1];
    const maxDelay = spec.delay ? spec.delay[1] : 0;
    const emitSpan = spec.rate && spec.rate > 0 ? layer.lifetime.seconds : 0;
    return Math.max(layer.lifetime.seconds, Math.max(maxDelay, emitSpan) + maxLife);
  }
  return layer.lifetime.seconds;
}

/** Total duration of an effect definition in seconds (Infinity when any enabled layer loops). */
export function effectDuration(definition: VfxEffectDefinition): number {
  if (definition.kind === 'compound') {
    if (definition.loop) return Number.POSITIVE_INFINITY;
    let maxEnd = definition.duration ?? 0;
    for (const layer of definition.layers) {
      if (layer.enabled === false) continue;
      const dur = layerDuration(layer);
      if (!Number.isFinite(dur)) return Number.POSITIVE_INFINITY;
      maxEnd = Math.max(maxEnd, (layer.delay ?? 0) + dur);
    }
    return maxEnd;
  }
  return layerDuration(definition);
}

/** Total cells across all enabled volume layers of an effect definition. */
export function effectTotalCells(definition: VfxEffectDefinition): number {
  let total = 0;
  for (const layer of effectLayers(definition)) {
    if (layer.enabled === false || layer.kind !== 'volume' || !layer.size) continue;
    total += layer.size[0] * layer.size[1] * layer.size[2];
  }
  return total;
}

/** Value of a curve at `t` (see `VfxCurve`). */
export function evaluateCurve(curve: VfxCurve, t: number): number {
  if (curve.length === 0) return 1;
  if (t <= curve[0][0]) return curve[0][1];
  for (let i = 1; i < curve.length; i++) {
    const [t1, v1] = curve[i];
    if (t <= t1) {
      const [t0, v0] = curve[i - 1];
      const span = t1 - t0;
      return span > 0 ? v0 + ((v1 - v0) * (t - t0)) / span : v1;
    }
  }
  return curve[curve.length - 1][1];
}

/** Quantizes a normalized parameter `t` in 0..1 into `steps` discrete bands when `steps >= 2`. */
export function quantizeSteps(t: number, steps: number | undefined): number {
  const clamped = Math.min(1, Math.max(0, t));
  if (!steps || steps < 2) return clamped;
  const n = Math.round(steps);
  return Math.min(n - 1, Math.floor(clamped * n)) / (n - 1);
}

/** Colour of a gradient at `t`, written to `out`. */
export function evaluateGradient(
  stops: readonly VfxGradientStop[],
  t: number,
  out: [number, number, number],
  steps?: number,
): [number, number, number] {
  if (stops.length === 0) {
    out[0] = out[1] = out[2] = 0;
    return out;
  }
  const u = quantizeSteps(t, steps);
  let lower = stops[0];
  let upper = stops[stops.length - 1];
  if (u <= lower.t) upper = lower;
  else if (u >= upper.t) lower = upper;
  else {
    for (let i = 1; i < stops.length; i++) {
      if (u <= stops[i].t) {
        lower = stops[i - 1];
        upper = stops[i];
        break;
      }
    }
  }
  const span = upper.t - lower.t;
  const f = span > 0 ? (u - lower.t) / span : 0;
  for (let c = 0; c < 3; c++) out[c] = lower.color[c] + (upper.color[c] - lower.color[c]) * f;
  return out;
}

/**
 * Lowest corner of a volume layer's box, in cells of the layer's own size counted from the world's origin, for
 * an effect played at `position`. The box only ever sits on whole cells, so its cells line up with the world's
 * voxels (two to a voxel for the small cell size).
 */
export function effectBoxOrigin(
  definition: Pick<VfxLayerDefinition, 'cellSize' | 'size' | 'origin'>,
  position: Vec3Tuple,
): [number, number, number] {
  const cell = definition.cellSize ?? 0.1;
  const size = definition.size ?? [1, 1, 1];
  const origin = definition.origin ?? [0.5, 0.5, 0.5];
  return [
    Math.round(position[0] / cell - origin[0] * size[0]),
    Math.round(position[1] / cell - origin[1] * size[1]),
    Math.round(position[2] / cell - origin[2] * size[2]),
  ];
}
