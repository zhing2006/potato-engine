/**
 * Definitions of voxel effects: volumes of smoke, dust, fog and fire whose cells line up with the world's voxel
 * grid, and solid blocks thrown about. An effect lives in the renderer only; the simulation never sees it.
 *
 * A definition is plain data (the host keeps it as JSON). Lengths are in meters unless they say cells.
 */

export type Vec3Tuple = readonly [number, number, number];

/** Side of an effect's cells: the world's voxels, or half of one. */
export type VfxCellSize = 0.1 | 0.05;

/**
 * A value over an effect's life: `[time, value]` keys with time from 0 (start) to 1 (end), in ascending order,
 * joined by straight lines. Before the first key and after the last the curve holds their values.
 */
export type VfxCurve = ReadonlyArray<readonly [number, number]>;

export interface VfxShape {
  /**
   * `sphere`: `size[0]` is the radius. `cylinder`: `size[0]` is the radius and `size[1]` the height, along
   * `up` from `center`. `cone`: like the cylinder, its radius running from `size[0]` at the foot to `size[2]`
   * at the top.
   */
  type: 'sphere' | 'cylinder' | 'cone';
  /** Where the shape sits, relative to the point the effect is played at. */
  center: Vec3Tuple;
  size: Vec3Tuple;
  /** Axis of a cylinder or cone; need not be normalized. */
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
}

/** A colour of a temperature ramp: `t` from 0 (cold) to 1 (hot), `color` in linear RGB. */
export interface VfxGradientStop {
  t: number;
  color: Vec3Tuple;
}

export interface VfxVolumeColor {
  /** Share of the light a cell scatters, in linear RGB. Used when the volume does not glow. */
  albedo?: Vec3Tuple;
  /**
   * Makes the volume glow: its colour is looked up by temperature, which is the density times a factor falling
   * with height and times the brightness curve. Stops at the cold end are usually black, which reads as smoke.
   */
  gradient?: readonly VfxGradientStop[];
  /** Radiance of a glowing cell whose gradient colour is 1, in the units of the Sun's direct light. */
  brightness?: number;
  /** How much of its temperature a glowing cell loses per meter above the shape's centre. */
  heightFalloff?: number;
}

export interface VfxLifetime {
  /** How long the effect lasts. */
  seconds: number;
  /** Starts over when it ends instead of going away (fog set in a map). */
  loop?: boolean;
  /** Scale of the shape's size over the effect's life. */
  size: VfxCurve;
  /** Scale of the density over the effect's life. */
  density: VfxCurve;
  /** Scale of a glowing volume's temperature, and of the effect's light, over its life. */
  brightness: VfxCurve;
}

/** Point light that goes with an effect that burns for a while. */
export interface VfxLight {
  color: Vec3Tuple;
  /** As `LocalLight.intensity`; scaled by the brightness curve. */
  intensity: number;
  /** At most 6m: the light casts shadows, and every surface in range traces a ray toward it. */
  rangeMeters: number;
  /** Where the light sits, relative to the point the effect is played at (default: the shape's centre). */
  offset?: Vec3Tuple;
  /** Brightness wobble: `amplitude` is the share of the intensity it swings by, `speed` its rate in Hz. */
  flicker?: { amplitude: number; speed: number };
}

/** Solid blocks thrown from the point the effect is played at. */
export interface VfxParticles {
  count: number;
  /** Speed range of a block at the start, in meters per second. */
  speed: readonly [number, number];
  /** Half-angle of the cone the blocks are thrown into, around the direction the effect is played with. */
  spreadDeg: number;
  /** Downward acceleration in meters per second squared. */
  gravity: number;
  /** Share of its speed a block loses per second. */
  drag: number;
  /** Range of a block's life in seconds. */
  life: readonly [number, number];
  /** Colour of a block over its life (`t` from 0 to 1), in linear RGB. */
  color: readonly VfxGradientStop[];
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

export interface VfxEffectDefinition {
  /** `volume`: cells of a participating medium, ray marched. `particles`: solid blocks in the G-Buffer. */
  kind: 'volume' | 'particles';
  cellSize: VfxCellSize;
  /** Cells of the volume's bounding box. */
  size: Vec3Tuple;
  /** Where in the box the point the effect is played at lies, as a share of its size (default: the middle). */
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

/** Colour of a gradient at `t`, written to `out`. */
export function evaluateGradient(
  stops: readonly VfxGradientStop[],
  t: number,
  out: [number, number, number],
): [number, number, number] {
  if (stops.length === 0) {
    out[0] = out[1] = out[2] = 0;
    return out;
  }
  let lower = stops[0];
  let upper = stops[stops.length - 1];
  if (t <= lower.t) upper = lower;
  else if (t >= upper.t) lower = upper;
  else {
    for (let i = 1; i < stops.length; i++) {
      if (t <= stops[i].t) {
        lower = stops[i - 1];
        upper = stops[i];
        break;
      }
    }
  }
  const span = upper.t - lower.t;
  const f = span > 0 ? (t - lower.t) / span : 0;
  for (let c = 0; c < 3; c++) out[c] = lower.color[c] + (upper.color[c] - lower.color[c]) * f;
  return out;
}

/**
 * Lowest corner of an effect's box, in cells of the effect's own size counted from the world's origin, for an
 * effect played at `position`. The box only ever sits on whole cells, so its cells line up with the world's
 * voxels (two to a voxel for the small cell size).
 */
export function effectBoxOrigin(
  definition: Pick<VfxEffectDefinition, 'cellSize' | 'size' | 'origin'>,
  position: Vec3Tuple,
): [number, number, number] {
  const origin = definition.origin ?? [0.5, 0.5, 0.5];
  return [
    Math.round(position[0] / definition.cellSize - origin[0] * definition.size[0]),
    Math.round(position[1] / definition.cellSize - origin[1] * definition.size[1]),
    Math.round(position[2] / definition.cellSize - origin[2] * definition.size[2]),
  ];
}
