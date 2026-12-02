import { INV_VOXEL_SIZE, type VoxelEditTracker, type VoxelVolume } from '@potato-engine/core';
import type { LocalLight } from '../gi/lumen-local-lights.ts';
import { CONNECTIVITY_UNITS_PER_CELL } from './connectivity.ts';
import { ConnectivityField, ConnectivityService } from './connectivity-field.ts';
import { PARTICLE_CELL_SIZES, type ParticleInstance } from './particle-renderer.ts';
import {
  effectBoxOrigin,
  evaluateCurve,
  evaluateGradient,
  type Vec3Tuple,
  type VfxEffectDefinition,
} from './vfx-types.ts';
import type { VolumeGrowthParams, VolumeRequest } from './volume-renderer.ts';

/** Most effect volumes drawn at once; past it the ones looking smallest on screen are left out. */
export const MAX_DRAWN_VOLUMES = 32;
/** Effect lights closer together than this share one light. */
const LIGHT_MERGE_METERS = 2;
/** Longest an effect light may reach: it casts shadows, and every surface in range traces a ray toward it. */
const MAX_EFFECT_LIGHT_RANGE = 6;
/** Spacing of the points a block's path is checked for walls at, in meters. */
const PARTICLE_PATH_STEP = 0.04;
const PARTICLE_PATH_MAX_CHECKS = 24;

export interface VfxPlayOptions {
  /** World point the effect is played at. */
  position: Vec3Tuple;
  /** Direction blocks are thrown around (default straight up); need not be normalized. */
  direction?: Vec3Tuple;
  /** Picks the effect's noise pattern and its blocks' paths; the same seed plays the same effect. */
  seed?: number;
  /** Time on the effect clock (see `VfxSystem.update`) the effect starts at; default the current time. */
  startTime?: number;
  /** Albedo used instead of the definition's (dust takes the colour of the surface it was knocked off). */
  albedo?: Vec3Tuple;
}

/** The world the effects play in. */
export interface VfxWorld {
  /**
   * Voxels of the static world: blocks vanish in its solid voxels, and volumes that grow through connected air
   * are held back by them and refilled where they change.
   */
  volume: VoxelVolume;
}

/** What the effects draw this frame. */
export interface VfxFrame {
  volumes: readonly VolumeRequest[];
  /** Blocks per cell size of `PARTICLE_CELL_SIZES`. */
  particles: readonly (readonly ParticleInstance[])[];
  lights: readonly LocalLight[];
}

interface ParticleState {
  x0: number;
  y0: number;
  z0: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  /** Age at which it hit a wall; Infinity while it has not. */
  deathAge: number;
  /** Age up to which its path has been checked for walls. */
  checkedAge: number;
  instance: ParticleInstance;
  color: [number, number, number];
}

interface ActiveEffect {
  handle: number;
  definition: VfxEffectDefinition;
  position: Vec3Tuple;
  direction: [number, number, number];
  seed: number;
  startTime: number;
  albedo: Vec3Tuple | null;
  /** How long it lasts on the clock; Infinity for one that loops. */
  duration: number;
  particles: ParticleState[] | null;
  request: VolumeRequest | null;
  /** Set for a volume that grows through connected air. */
  growth: { field: ConnectivityField; params: VolumeGrowthParams | null } | null;
  /** The request's shape centre, shape extent and noise offset, updated in place every frame. */
  readonly center: [number, number, number];
  readonly extent: [number, number, number];
  readonly noiseOffset: [number, number, number];
  boxRadius: number;
  boxCenter: [number, number, number];
}

/**
 * Plays effects: works out, frame by frame, the volumes, blocks and lights of each effect from its definition
 * and its age on the effect clock. The clock is whatever the host makes it; a game uses its simulation's time
 * (ticks plus the interpolation factor), so every machine shows an effect the same at the same tick. Blocks
 * move on the client only and vanish when they enter a solid voxel of the static world.
 */
export class VfxSystem {
  private readonly effects = new Map<number, ActiveEffect>();
  private nextHandle = 1;
  private time = 0;
  private readonly volumes: VolumeRequest[] = [];
  private readonly particleLists: ParticleInstance[][] = PARTICLE_CELL_SIZES.map(() => []);
  private readonly lights: LocalLight[] = [];
  private readonly connectivity = new ConnectivityService();
  private worldVolume: VoxelVolume | null = null;
  private edits: VoxelEditTracker | null = null;

  /** The effect clock's time at the last update. */
  get currentTime(): number {
    return this.time;
  }

  get activeCount(): number {
    return this.effects.size;
  }

  /** Starts an effect; returns a handle for `stop`. */
  play(definition: VfxEffectDefinition, options: VfxPlayOptions): number {
    const handle = this.nextHandle++;
    const seed = (options.seed ?? handle * 0x9e3779b1) >>> 0;
    const dir = normalize(options.direction ?? [0, 1, 0]);
    const lifetime = definition.lifetime;
    let duration = lifetime.loop ? Number.POSITIVE_INFINITY : lifetime.seconds;
    let particles: ParticleState[] | null = null;
    if (definition.kind === 'particles' && definition.particles) {
      particles = spawnParticles(definition, options.position, dir, seed);
      duration = Math.max(0, ...particles.map((p) => p.life));
    }
    const cell = definition.cellSize;
    const origin = effectBoxOrigin(definition, options.position);
    const size = definition.size;
    const effect: ActiveEffect = {
      handle,
      definition,
      position: [...options.position],
      direction: dir,
      seed,
      startTime: options.startTime ?? this.time,
      albedo: options.albedo ?? null,
      duration,
      particles,
      request: null,
      growth: null,
      center: [0, 0, 0],
      extent: [0, 0, 0],
      noiseOffset: [0, 0, 0],
      boxRadius: 0.5 * cell * Math.hypot(size[0], size[1], size[2]),
      boxCenter: [
        (origin[0] + size[0] / 2) * cell,
        (origin[1] + size[1] / 2) * cell,
        (origin[2] + size[2] / 2) * cell,
      ],
    };
    if (definition.kind === 'volume') {
      effect.request = createRequest(effect, origin);
      const grow = definition.growByConnectivity;
      if (grow && cell === 0.1) {
        const seed: [number, number, number] = [
          Math.floor(options.position[0] * INV_VOXEL_SIZE) - origin[0],
          Math.floor(options.position[1] * INV_VOXEL_SIZE) - origin[1],
          Math.floor(options.position[2] * INV_VOXEL_SIZE) - origin[2],
        ];
        const field = new ConnectivityField(
          origin,
          [size[0], size[1], size[2]],
          seed,
          Math.ceil(grow.maxSteps * CONNECTIVITY_UNITS_PER_CELL),
        );
        effect.growth = { field, params: null };
      }
    }
    this.effects.set(handle, effect);
    return handle;
  }

  /**
   * Swaps the definition of a playing effect, for a viewer tuning it as it plays. Returns false, changing
   * nothing, when the change needs the effect started over: another kind, cell size, box, growth or blocks.
   */
  setDefinition(handle: number, definition: VfxEffectDefinition): boolean {
    const effect = this.effects.get(handle);
    if (!effect) return false;
    const old = effect.definition;
    if (old === definition) return true;
    const mid: Vec3Tuple = [0.5, 0.5, 0.5];
    const same = (a: Vec3Tuple, b: Vec3Tuple) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
    const oldGrow = old.growByConnectivity;
    const grow = definition.growByConnectivity;
    if (
      definition.kind !== 'volume' ||
      old.kind !== 'volume' ||
      old.cellSize !== definition.cellSize ||
      !same(old.size, definition.size) ||
      !same(old.origin ?? mid, definition.origin ?? mid) ||
      Boolean(oldGrow) !== Boolean(grow) ||
      (oldGrow && grow && oldGrow.maxSteps !== grow.maxSteps)
    ) {
      return false;
    }
    effect.definition = definition;
    effect.duration = definition.lifetime.loop
      ? Number.POSITIVE_INFINITY
      : definition.lifetime.seconds;
    return true;
  }

  stop(handle: number): void {
    const effect = this.effects.get(handle);
    if (effect) this.drop(effect);
  }

  clear(): void {
    for (const effect of this.effects.values()) this.drop(effect);
  }

  /** Box, start and age of a playing effect, for a viewer; null once it has ended. */
  describe(
    handle: number,
  ): { originCell: Vec3Tuple; dims: Vec3Tuple; cellSize: number; startTime: number } | null {
    const effect = this.effects.get(handle);
    if (!effect) return null;
    const def = effect.definition;
    return {
      originCell: effectBoxOrigin(def, effect.position),
      dims: def.size,
      cellSize: def.cellSize,
      startTime: effect.startTime,
    };
  }

  dispose(): void {
    this.clear();
    if (this.edits && this.worldVolume) this.worldVolume.untrackEdits(this.edits);
    this.edits = null;
    this.worldVolume = null;
    this.connectivity.dispose();
  }

  private drop(effect: ActiveEffect): void {
    if (effect.growth) effect.growth.field.disposed = true;
    this.effects.delete(effect.handle);
  }

  /**
   * Follows the static world: when it is replaced every growing volume is refilled, and when it changes in a
   * growing volume's box that one is.
   */
  private syncWorld(volume: VoxelVolume, time: number): void {
    let changed: readonly [number, number, number, number, number, number] | null = null;
    let all = false;
    if (volume !== this.worldVolume) {
      if (this.edits && this.worldVolume) this.worldVolume.untrackEdits(this.edits);
      this.worldVolume = volume;
      this.edits = volume.trackEdits();
      all = true;
    } else {
      changed = this.edits!.take();
    }
    for (const effect of this.effects.values()) {
      const field = effect.growth?.field;
      if (!field) continue;
      if (all || (changed && field.overlapsBricks(changed))) {
        if (!field.dirty) field.changeAge = Math.max(0, time - effect.startTime);
        field.dirty = true;
      }
      if (field.dirty && field.pendingJob === 0) this.connectivity.request(field, volume);
    }
  }

  /**
   * Advances to `time` on the effect clock and returns what to draw. Effects past their end are dropped;
   * blocks are checked against `isSolid` along the path they moved since the last check.
   */
  update(time: number, cameraPos: Vec3Tuple, world: VfxWorld): VfxFrame {
    this.time = time;
    this.syncWorld(world.volume, time);
    const volume = world.volume;
    const isSolid = (x: number, y: number, z: number) => volume.getVoxel(x, y, z) !== 0;
    this.volumes.length = 0;
    for (const list of this.particleLists) list.length = 0;
    const lightSources: Array<{ light: LocalLight; weight: number }> = [];
    const candidates: Array<{ effect: ActiveEffect; priority: number }> = [];

    for (const effect of this.effects.values()) {
      let age = time - effect.startTime;
      if (age > effect.duration) {
        this.drop(effect);
        continue;
      }
      if (age < 0) continue;
      const def = effect.definition;
      if (def.lifetime.loop && def.lifetime.seconds > 0) age %= def.lifetime.seconds;
      const t = def.lifetime.seconds > 0 ? Math.min(1, age / def.lifetime.seconds) : 1;

      if (effect.request) {
        updateRequest(effect, age, t);
        if (effect.growth && !updateGrowth(effect, age)) continue;
        const distance = Math.max(
          0.5,
          Math.hypot(
            effect.boxCenter[0] - cameraPos[0],
            effect.boxCenter[1] - cameraPos[1],
            effect.boxCenter[2] - cameraPos[2],
          ) - effect.boxRadius,
        );
        candidates.push({ effect, priority: effect.boxRadius / distance });
      }
      if (effect.particles) this.updateParticles(effect, age, isSolid);
      if (def.light) {
        const light = effectLight(effect, age, t);
        if (light) lightSources.push(light);
      }
    }

    // At most MAX_DRAWN_VOLUMES volumes: the ones looking largest on screen
    if (candidates.length > MAX_DRAWN_VOLUMES) {
      candidates.sort((a, b) => b.priority - a.priority);
      candidates.length = MAX_DRAWN_VOLUMES;
    }
    for (const { effect } of candidates) this.volumes.push(effect.request!);

    mergeLights(lightSources, this.lights);
    return { volumes: this.volumes, particles: this.particleLists, lights: this.lights };
  }

  private updateParticles(
    effect: ActiveEffect,
    age: number,
    isSolid: (x: number, y: number, z: number) => boolean,
  ): void {
    const def = effect.definition;
    const spec = def.particles!;
    const sizeIndex = PARTICLE_CELL_SIZES.indexOf(def.cellSize);
    const list = this.particleLists[Math.max(0, sizeIndex)];
    const cell = def.cellSize;
    const g = spec.gravity;
    const k = Math.max(0, spec.drag);
    for (const p of effect.particles!) {
      if (age >= p.life || age >= p.deathAge) continue;
      // Check the path moved along since the last frame, so a fast block does not pass through a thin wall
      if (age > p.checkedAge) {
        const from = p.checkedAge;
        positionAt(p, from, g, k, _from);
        positionAt(p, age, g, k, _to);
        const span = Math.hypot(_to[0] - _from[0], _to[1] - _from[1], _to[2] - _from[2]);
        const checks = Math.min(
          PARTICLE_PATH_MAX_CHECKS,
          Math.max(1, Math.ceil(span / PARTICLE_PATH_STEP)),
        );
        for (let i = 1; i <= checks; i++) {
          const a = from + ((age - from) * i) / checks;
          positionAt(p, a, g, k, _at);
          if (
            isSolid(
              Math.floor(_at[0] * INV_VOXEL_SIZE),
              Math.floor(_at[1] * INV_VOXEL_SIZE),
              Math.floor(_at[2] * INV_VOXEL_SIZE),
            )
          ) {
            p.deathAge = a;
            break;
          }
        }
        p.checkedAge = age;
        if (age >= p.deathAge) continue;
      }
      positionAt(p, age, g, k, _at);
      const life = age / p.life;
      evaluateGradient(spec.color, life, p.color);
      const inst = p.instance;
      inst.x = (Math.floor(_at[0] / cell) + 0.5) * cell;
      inst.y = (Math.floor(_at[1] / cell) + 0.5) * cell;
      inst.z = (Math.floor(_at[2] / cell) + 0.5) * cell;
      inst.glow = Math.max(0, evaluateCurve(spec.emissive, life));
      list.push(inst);
    }
  }
}

function createRequest(effect: ActiveEffect, origin: [number, number, number]): VolumeRequest {
  const def = effect.definition;
  return {
    id: effect.handle,
    cellSize: def.cellSize,
    originCell: origin,
    dims: [...def.size],
    shape: {
      type: def.shape?.type ?? 'sphere',
      center: effect.center,
      extent: effect.extent,
      up: normalize(def.shape?.up ?? [0, 1, 0]),
      softness: def.shape?.softness ?? 0.2,
    },
    noise: {
      frequency: def.noise?.frequency ?? 1,
      octaves: def.noise?.octaves ?? 1,
      strength: def.noise?.strength ?? 0,
      offset: effect.noiseOffset,
    },
    seed: effect.seed,
    density: 1,
    extinction: def.extinction ?? 4,
    albedo: effect.albedo ?? def.color?.albedo ?? [0.8, 0.8, 0.8],
    glow: def.color?.gradient
      ? {
          gradient: def.color.gradient,
          brightness: def.color.brightness ?? 1,
          temperature: 1,
          heightFalloff: def.color.heightFalloff ?? 0,
        }
      : null,
    selfShadow: def.selfShadow === true,
  };
}

/**
 * Brings an effect's volume to its state at `age` (`t` the share of its life gone by). Everything is read from
 * the definition again, so a viewer can swap it while the effect plays.
 */
function updateRequest(effect: ActiveEffect, age: number, t: number): void {
  const def = effect.definition;
  const r = effect.request!;
  const lifetime = def.lifetime;
  r.shape.type = def.shape?.type ?? 'sphere';
  r.shape.up = normalize(def.shape?.up ?? [0, 1, 0]);
  r.shape.softness = def.shape?.softness ?? 0.2;
  r.noise.frequency = def.noise?.frequency ?? 1;
  r.noise.octaves = def.noise?.octaves ?? 1;
  r.noise.strength = def.noise?.strength ?? 0;
  r.extinction = def.extinction ?? 4;
  r.albedo = effect.albedo ?? def.color?.albedo ?? [0.8, 0.8, 0.8];
  r.selfShadow = def.selfShadow === true;
  const gradient = def.color?.gradient;
  if (!gradient) r.glow = null;
  else {
    r.glow ??= { gradient, brightness: 1, temperature: 1, heightFalloff: 0 };
    r.glow.gradient = gradient;
    r.glow.brightness = def.color?.brightness ?? 1;
    r.glow.heightFalloff = def.color?.heightFalloff ?? 0;
  }
  const scale = Math.max(0, evaluateCurve(lifetime.size, t));
  const shape = def.shape;
  const size = shape?.size ?? [1, 1, 1];
  const center = shape?.center ?? [0, 0, 0];
  const { extent, noiseOffset: offset } = effect;
  effect.center[0] = effect.position[0] + center[0];
  effect.center[1] = effect.position[1] + center[1];
  effect.center[2] = effect.position[2] + center[2];
  if (r.shape.type === 'sphere') {
    extent[0] = size[0] * scale;
    extent[1] = 0;
    extent[2] = 0;
  } else {
    extent[0] = size[0] * scale;
    extent[1] = size[1] * scale;
    extent[2] = (r.shape.type === 'cone' ? size[2] : size[0]) * scale;
  }
  const scroll = def.noise?.scroll ?? [0, 0, 0];
  offset[0] = -scroll[0] * age;
  offset[1] = -scroll[1] * age;
  offset[2] = -scroll[2] * age;
  r.density = Math.max(0, evaluateCurve(lifetime.density, t));
  if (r.glow) r.glow.temperature = Math.max(0, evaluateCurve(lifetime.brightness, t));
}

/**
 * Moves a growing volume's front on to `age`: fast at first, slowing as it nears `maxSteps`. False while its
 * box has not been filled yet, when it is not drawn.
 */
function updateGrowth(effect: ActiveEffect, age: number): boolean {
  const growth = effect.growth!;
  const data = growth.field.data;
  const spec = effect.definition.growByConnectivity;
  if (!data || !spec) return false;
  const x = spec.growSeconds > 0 ? Math.min(1, age / spec.growSeconds) : 1;
  const front = spec.maxSteps * (1 - (1 - x) * (1 - x));
  growth.params ??= { data, front: 0, softness: 1, age: 0, fadeInSeconds: 1 };
  const params = growth.params;
  params.data = data;
  params.front = front;
  params.softness = Math.max(0.5, spec.frontSoftness);
  params.age = age;
  params.fadeInSeconds = Math.max(0.01, spec.fadeInSeconds);
  effect.request!.growth = params;
  return true;
}

function effectLight(
  effect: ActiveEffect,
  age: number,
  t: number,
): { light: LocalLight; weight: number } | null {
  const def = effect.definition;
  const spec = def.light!;
  let gain = Math.max(0, evaluateCurve(def.lifetime.brightness, t));
  if (spec.flicker && spec.flicker.amplitude > 0) {
    const wobble = smoothNoise1d(age * spec.flicker.speed, effect.seed) * 2 - 1;
    gain *= Math.max(0, 1 + spec.flicker.amplitude * wobble);
  }
  if (spec.intensity <= 0) return null;
  const offset = spec.offset ?? def.shape?.center ?? [0, 0, 0];
  return {
    light: {
      type: 'point',
      positionMeters: [
        effect.position[0] + offset[0],
        effect.position[1] + offset[1],
        effect.position[2] + offset[2],
      ],
      color: spec.color,
      intensity: spec.intensity,
      rangeMeters: Math.min(MAX_EFFECT_LIGHT_RANGE, spec.rangeMeters),
      castsShadows: true,
      gain,
    },
    weight: spec.intensity,
  };
}

/**
 * Lights within `LIGHT_MERGE_METERS` of each other become one, at their intensity-weighted centre, as bright
 * as all of them together and reaching as far as the farthest-reaching one.
 */
function mergeLights(
  sources: Array<{ light: LocalLight; weight: number }>,
  out: LocalLight[],
): void {
  out.length = 0;
  const used = new Array<boolean>(sources.length).fill(false);
  for (let i = 0; i < sources.length; i++) {
    if (used[i]) continue;
    used[i] = true;
    const first = sources[i].light;
    let wx = first.positionMeters[0] * sources[i].weight;
    let wy = first.positionMeters[1] * sources[i].weight;
    let wz = first.positionMeters[2] * sources[i].weight;
    let weight = sources[i].weight;
    let shown = first.intensity * (first.gain ?? 1);
    let r = first.color[0] * first.intensity;
    let g = first.color[1] * first.intensity;
    let b = first.color[2] * first.intensity;
    let full = first.intensity;
    let range = first.rangeMeters;
    let merged = false;
    for (let j = i + 1; j < sources.length; j++) {
      if (used[j]) continue;
      const other = sources[j].light;
      const d = Math.hypot(
        other.positionMeters[0] - first.positionMeters[0],
        other.positionMeters[1] - first.positionMeters[1],
        other.positionMeters[2] - first.positionMeters[2],
      );
      if (d > LIGHT_MERGE_METERS) continue;
      used[j] = true;
      merged = true;
      const w = sources[j].weight;
      wx += other.positionMeters[0] * w;
      wy += other.positionMeters[1] * w;
      wz += other.positionMeters[2] * w;
      weight += w;
      shown += other.intensity * (other.gain ?? 1);
      r += other.color[0] * other.intensity;
      g += other.color[1] * other.intensity;
      b += other.color[2] * other.intensity;
      full += other.intensity;
      range = Math.max(range, other.rangeMeters);
    }
    if (!merged) {
      out.push(first);
      continue;
    }
    // The merged light's colour and intensity are those of the sum at full brightness, so they hold still while
    // the lights flicker (a change to either resets the GI history); only its gain carries the flicker
    const scale = full > 0 ? 1 / full : 0;
    out.push({
      type: 'point',
      positionMeters: [wx / weight, wy / weight, wz / weight],
      color: [r * scale, g * scale, b * scale],
      intensity: full,
      rangeMeters: range,
      castsShadows: true,
      gain: full > 0 ? shown / full : 0,
    });
  }
}

function spawnParticles(
  definition: VfxEffectDefinition,
  position: Vec3Tuple,
  direction: [number, number, number],
  seed: number,
): ParticleState[] {
  const spec = definition.particles!;
  const random = mulberry32(seed);
  // Basis around the throwing direction
  const [dx, dy, dz] = direction;
  const helper: [number, number, number] = Math.abs(dy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = normalize(cross(helper, direction));
  const v = cross(direction, u);
  const cosSpread = Math.cos((Math.min(180, Math.max(0, spec.spreadDeg)) * Math.PI) / 180);
  const out: ParticleState[] = [];
  for (let i = 0; i < spec.count; i++) {
    const cosTheta = 1 - random() * (1 - cosSpread);
    const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
    const phi = random() * Math.PI * 2;
    const a = Math.cos(phi) * sinTheta;
    const b = Math.sin(phi) * sinTheta;
    const speed = spec.speed[0] + (spec.speed[1] - spec.speed[0]) * random();
    const life = spec.life[0] + (spec.life[1] - spec.life[0]) * random();
    const color: [number, number, number] = [0, 0, 0];
    out.push({
      x0: position[0],
      y0: position[1],
      z0: position[2],
      vx: (u[0] * a + v[0] * b + dx * cosTheta) * speed,
      vy: (u[1] * a + v[1] * b + dy * cosTheta) * speed,
      vz: (u[2] * a + v[2] * b + dz * cosTheta) * speed,
      life,
      deathAge: Number.POSITIVE_INFINITY,
      checkedAge: 0,
      color,
      instance: { x: 0, y: 0, z: 0, color, glow: 0 },
    });
  }
  return out;
}

/**
 * Where a block is at `age`: thrown with its starting velocity, pulled down by `gravity` and slowed by a drag
 * that takes `drag` of its speed per second (v' = g - drag * v), worked out in closed form so the path does
 * not depend on the frame rate.
 */
export function positionAt(
  p: Pick<ParticleState, 'x0' | 'y0' | 'z0' | 'vx' | 'vy' | 'vz'>,
  age: number,
  gravity: number,
  drag: number,
  out: [number, number, number],
): [number, number, number] {
  if (drag < 1e-4) {
    out[0] = p.x0 + p.vx * age;
    out[1] = p.y0 + p.vy * age - 0.5 * gravity * age * age;
    out[2] = p.z0 + p.vz * age;
    return out;
  }
  const decay = (1 - Math.exp(-drag * age)) / drag;
  const terminal = -gravity / drag;
  out[0] = p.x0 + p.vx * decay;
  out[1] = p.y0 + terminal * age + (p.vy - terminal) * decay;
  out[2] = p.z0 + p.vz * decay;
  return out;
}

/** Smooth noise in 0..1 along one axis, the same for the same seed. */
function smoothNoise1d(x: number, seed: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const u = f * f * (3 - 2 * f);
  return hash01(i, seed) * (1 - u) + hash01(i + 1, seed) * u;
}

function hash01(i: number, seed: number): number {
  let h = (Math.imul(i | 0, 0x27d4eb2d) ^ Math.imul(seed | 0, 0x165667b1)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalize(v: readonly number[]): [number, number, number] {
  const len = Math.hypot(v[0], v[1], v[2]);
  return len > 1e-8 ? [v[0] / len, v[1] / len, v[2] / len] : [0, 1, 0];
}

function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

const _from: [number, number, number] = [0, 0, 0];
const _to: [number, number, number] = [0, 0, 0];
const _at: [number, number, number] = [0, 0, 0];
