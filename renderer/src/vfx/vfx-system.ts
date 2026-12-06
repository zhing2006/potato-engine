import { INV_VOXEL_SIZE, type VoxelEditTracker, type VoxelVolume } from '@potato-engine/core';
import type { LocalLight } from '../gi/lumen-local-lights.ts';
import { CONNECTIVITY_UNITS_PER_CELL } from './connectivity.ts';
import { ConnectivityField, ConnectivityService } from './connectivity-field.ts';
import {
  MAX_PARTICLES_PER_SIZE,
  PARTICLE_CELL_SIZES,
  type ParticleInstance,
} from './particle-renderer.ts';
import {
  effectBoxOrigin,
  effectDuration,
  effectLayers,
  evaluateCurve,
  evaluateGradient,
  layerDuration,
  type Vec3Tuple,
  type VfxEffectDefinition,
  type VfxLayerDefinition,
  type VfxParticles,
} from './vfx-types.ts';
import {
  GROWTH_SLOT_COUNT,
  GROWTH_SLOT_DIMS,
  slotSizeFor,
  VOLUME_ATLAS_CELLS,
} from './volume-atlas.ts';
import type { VolumeGrowthParams, VolumeRequest } from './volume-renderer.ts';

/** Most effect volumes drawn at once; past it the ones looking smallest on screen are left out. */
export const MAX_DRAWN_VOLUMES = 32;
/**
 * Picks the volumes to draw: the ones looking largest on screen first, at most `MAX_DRAWN_VOLUMES`, skipping any
 * whose atlas slot no longer fits once the larger-looking ones have taken theirs. Without the atlas check the
 * renderer would hand out slots in the order the effects were played, so a fire across the map could keep a
 * nearby explosion out of the atlas.
 */
export function selectDrawnVolumes(
  candidates: ReadonlyArray<{ layer: { request: VolumeRequest | null }; priority: number }>,
): VolumeRequest[] {
  const sorted = [...candidates].sort((a, b) => b.priority - a.priority);
  let atlasCellsLeft = VOLUME_ATLAS_CELLS ** 3;
  let growthSlotsLeft = GROWTH_SLOT_COUNT;
  const picked: VolumeRequest[] = [];
  for (const { layer } of sorted) {
    if (picked.length >= MAX_DRAWN_VOLUMES) break;
    const request = layer.request;
    if (!request) continue;
    if (request.growth) {
      if (growthSlotsLeft === 0) continue;
      growthSlotsLeft--;
    } else {
      const side = slotSizeFor(request.dims);
      if (side === null || side ** 3 > atlasCellsLeft) continue;
      atlasCellsLeft -= side ** 3;
    }
    picked.push(request);
  }
  return picked;
}

/** Effect lights closer together than this share one light. */
const LIGHT_MERGE_METERS = 2;
/** Longest an effect light may reach: it casts shadows, and every surface in range traces a ray toward it. */
const MAX_EFFECT_LIGHT_RANGE = 6;
/** Spacing of the points a ballistic block's path is checked for walls at, in meters. */
const PARTICLE_PATH_STEP = 0.04;
const PARTICLE_PATH_MAX_CHECKS = 24;
/** Fixed step size for simulated particles (bounce, settle, turbulence), matching 120 Hz. */
const PARTICLE_SIM_STEP = 1 / 120;
const PARTICLE_SIM_MAX_STEPS = 720;
const VOXEL_SIZE = 1 / INV_VOXEL_SIZE;
const TAU = Math.PI * 2;

export interface VfxPlayOptions {
  /** World point the effect is played at. */
  position: Vec3Tuple;
  /** Direction blocks are thrown around (default straight up); need not be normalized. */
  direction?: Vec3Tuple;
  /** Picks the effect's noise pattern and its blocks' paths; the same seed plays the same effect. */
  seed?: number;
  /** Time on the effect clock (see `VfxSystem.update`) the effect starts at; default the current time. */
  startTime?: number;
  /** Albedo used by layers that request the struck surface's colour (dust and stone chips). */
  albedo?: Vec3Tuple;
}

/** The world the effects play in. */
export interface VfxWorld {
  /**
   * Voxels of the static world: blocks interact with its solid voxels, and volumes that grow through connected
   * air are held back by them and refilled where they change.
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

export interface VfxBoxDescription {
  originCell: Vec3Tuple;
  dims: Vec3Tuple;
  cellSize: number;
  startTime: number;
}

export interface SolidBlockSpawn {
  position: Vec3Tuple;
  velocity: Vec3Tuple;
  /** Linear RGB albedo in [0..1]. */
  color: Vec3Tuple;
  /** Optional per-block lifetime in seconds (overrides options.lifeSec). */
  lifeSec?: number;
  /** Optional emissive glow strength. Defaults to 0. */
  glow?: number;
}

export interface SolidBlockBurstOptions {
  /** Block size in meters, aligned to `PARTICLE_CELL_SIZES`. Defaults to 0.05. */
  cellSize?: (typeof PARTICLE_CELL_SIZES)[number];
  gravity?: number;
  drag?: number;
  bounce?: number;
  friction?: number;
  lifeSec?: number;
  /** When true, blocks rest on solid voxels until `lifeSec` expires. Defaults to true. */
  settle?: boolean;
  startTime?: number;
}

interface TransientBlock {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  startTime: number;
  life: number;
  simSteps: number;
  settled: boolean;
  gravity: number;
  drag: number;
  bounce: number;
  friction: number;
  settle: boolean;
  sizeIndex: number;
  cell: number;
  instance: ParticleInstance;
}

interface ParticleState {
  x0: number;
  y0: number;
  z0: number;
  vx0: number;
  vy0: number;
  vz0: number;
  /** Current simulated state (used when bounce, settle or turbulence is active). */
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  /** Age relative to layer start when this particle spawns. */
  spawnAge: number;
  life: number;
  seedPhase: number;
  /** Age (relative to spawnAge) at which a kill-mode ballistic particle hit a wall; Infinity while alive. */
  deathAge: number;
  /** Particle-local age up to which path/simulation has advanced. */
  simAge: number;
  /** Completed fixed 120 Hz simulation steps. */
  simSteps: number;
  settled: boolean;
  dead: boolean;
  instance: ParticleInstance;
  color: [number, number, number];
  trailInstances: ParticleInstance[];
  trailColors: Array<[number, number, number]>;
}

interface ParticleLayerState {
  burst: ParticleState[];
  /** Live stream particles, or null for already-expired indices still inside the lookback window. */
  stream: Map<number, ParticleState | null>;
  lastAge: number;
}

/** Right-handed orthonormal basis aligning local +Y with an effect's play direction. */
interface DirectionBasis {
  readonly right: [number, number, number];
  readonly up: [number, number, number];
  readonly forward: [number, number, number];
}

interface ActiveLayer {
  readonly index: number;
  readonly volumeId: number;
  definition: VfxLayerDefinition;
  position: [number, number, number];
  direction: [number, number, number];
  basis: DirectionBasis | null;
  seed: number;
  delay: number;
  duration: number;
  particles: ParticleLayerState | null;
  request: VolumeRequest | null;
  growth: { field: ConnectivityField; params: VolumeGrowthParams | null } | null;
  readonly center: [number, number, number];
  readonly extent: [number, number, number];
  readonly noiseOffset: [number, number, number];
  boxRadius: number;
  boxCenter: [number, number, number];
}

interface ActiveEffect {
  handle: number;
  definition: VfxEffectDefinition;
  position: Vec3Tuple;
  direction: [number, number, number];
  seed: number;
  startTime: number;
  albedo: Vec3Tuple | null;
  duration: number;
  /** Single-cycle duration in seconds when a compound effect loops its finite child layers (0 otherwise). */
  cycleDuration: number;
  layers: ActiveLayer[];
}

/**
 * Plays effects: works out, frame by frame, the volumes, blocks and lights of each effect (single-layer or
 * compound) from its definition and its age on the effect clock. The clock is whatever the host makes it; a game
 * uses its simulation's time (ticks plus the interpolation factor), so every machine shows an effect the same at
 * the same tick. Blocks move on the client only and interact with solid voxels of the static world.
 */
export class VfxSystem {
  private readonly effects = new Map<number, ActiveEffect>();
  private nextHandle = 1;
  private nextVolumeId = 1;
  private time = 0;
  private readonly volumes: VolumeRequest[] = [];
  private readonly particleLists: ParticleInstance[][] = PARTICLE_CELL_SIZES.map(() => []);
  private readonly transientBlocks: TransientBlock[] = [];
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

  get activeBlockCount(): number {
    return this.transientBlocks.length;
  }

  /**
   * Spawns transient per-block colored solid particles rendered through the shared `ParticleRenderer`
   * (bouncing and settling against the static voxel world).
   */
  spawnSolidBlocks(blocks: readonly SolidBlockSpawn[], options: SolidBlockBurstOptions = {}): void {
    if (blocks.length === 0) return;
    const cell = options.cellSize ?? 0.05;
    const sizeIndex = Math.max(0, PARTICLE_CELL_SIZES.indexOf(cell));
    const gravity = options.gravity ?? 15.0;
    const drag = Math.max(0, options.drag ?? 0.5);
    const bounce = Math.min(1, Math.max(0, options.bounce ?? 0.35));
    const friction = Math.min(1, Math.max(0, options.friction ?? 0.65));
    const defaultLife = Math.max(0.05, options.lifeSec ?? 6.0);
    const settle = options.settle !== false;
    const startTime = options.startTime ?? this.time;

    for (const b of blocks) {
      const color: [number, number, number] = [b.color[0], b.color[1], b.color[2]];
      const glow = Math.max(0, b.glow ?? 0);
      this.transientBlocks.push({
        x: b.position[0],
        y: b.position[1],
        z: b.position[2],
        vx: b.velocity[0],
        vy: b.velocity[1],
        vz: b.velocity[2],
        startTime,
        life: Math.max(0.05, b.lifeSec ?? defaultLife),
        simSteps: 0,
        settled: false,
        gravity,
        drag,
        bounce,
        friction,
        settle,
        sizeIndex,
        cell,
        instance: { x: b.position[0], y: b.position[1], z: b.position[2], color, glow },
      });
    }

    const overflow = this.transientBlocks.length - MAX_PARTICLES_PER_SIZE;
    if (overflow > 0) {
      this.transientBlocks.splice(0, overflow);
    }
  }

  /** Starts an effect; returns a handle for `stop`. */
  play(definition: VfxEffectDefinition, options: VfxPlayOptions): number {
    const handle = this.nextHandle++;
    const seed = (options.seed ?? handle * 0x9e3779b1) >>> 0;
    const dir = normalize(options.direction ?? [0, 1, 0]);
    const startTime = options.startTime ?? this.time;
    const albedo = options.albedo ?? null;
    const layerDefs = effectLayers(definition);
    const layers = layerDefs.map((layerDef, index) =>
      this.createLayer(
        layerDef,
        layerAlignsToDirection(definition, layerDef),
        index,
        options.position,
        dir,
        seed,
        albedo,
      ),
    );
    const effect: ActiveEffect = {
      handle,
      definition,
      position: [...options.position],
      direction: dir,
      seed,
      startTime,
      albedo,
      duration: effectDuration(definition),
      cycleDuration: compoundCycleDuration(definition),
      layers,
    };
    this.effects.set(handle, effect);
    return handle;
  }

  /**
   * Swaps the definition of a playing effect, for a viewer tuning it as it plays. Returns false, changing
   * nothing, when the change needs the effect started over (layer list changed, box resized, particles rebuilt).
   */
  setDefinition(handle: number, definition: VfxEffectDefinition): boolean {
    const effect = this.effects.get(handle);
    if (!effect) return false;
    if (effect.definition === definition) return true;
    const nextLayers = effectLayers(definition);
    if (nextLayers.length !== effect.layers.length) return false;

    const mid: Vec3Tuple = [0.5, 0.5, 0.5];
    const zero: Vec3Tuple = [0, 0, 0];
    const same3 = (a: Vec3Tuple, b: Vec3Tuple) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];

    for (let i = 0; i < nextLayers.length; i++) {
      const old = effect.layers[i].definition;
      const next = nextLayers[i];
      if (old.kind !== next.kind) return false;
      if ((effect.layers[i].basis !== null) !== layerAlignsToDirection(definition, next)) {
        return false;
      }
      if ((old.delay ?? 0) !== (next.delay ?? 0)) return false;
      if (!same3(old.offset ?? zero, next.offset ?? zero)) return false;
      if (next.kind === 'volume') {
        const oldGrow = old.growByConnectivity;
        const grow = next.growByConnectivity;
        if (
          (old.cellSize ?? 0.1) !== (next.cellSize ?? 0.1) ||
          !same3(old.size ?? [1, 1, 1], next.size ?? [1, 1, 1]) ||
          !same3(old.origin ?? mid, next.origin ?? mid) ||
          Boolean(oldGrow) !== Boolean(grow) ||
          (oldGrow && grow && oldGrow.maxSteps !== grow.maxSteps)
        ) {
          return false;
        }
      } else if (next.kind === 'particles') {
        if ((old.cellSize ?? 0.05) !== (next.cellSize ?? 0.05)) return false;
        if (old.particles !== next.particles) return false;
      }
    }

    effect.definition = definition;
    effect.duration = effectDuration(definition);
    effect.cycleDuration = compoundCycleDuration(definition);
    for (let i = 0; i < nextLayers.length; i++) {
      const layer = effect.layers[i];
      layer.definition = nextLayers[i];
      layer.duration = layerDuration(nextLayers[i]);
    }
    return true;
  }

  /** True while the effect handle is still live under the VFX system's own simulation clock. */
  isActive(handle: number): boolean {
    return this.effects.has(handle);
  }

  stop(handle: number): void {
    const effect = this.effects.get(handle);
    if (effect) this.drop(effect);
  }

  clear(): void {
    for (const effect of this.effects.values()) this.drop(effect);
    this.transientBlocks.length = 0;
  }

  /** Boxes of all enabled volume layers of a playing effect, for a viewer; empty once it has ended. */
  describeBoxes(handle: number): VfxBoxDescription[] {
    const effect = this.effects.get(handle);
    if (!effect) return [];
    const boxes: VfxBoxDescription[] = [];
    for (const layer of effect.layers) {
      const def = layer.definition;
      if (def.enabled === false || def.kind !== 'volume' || !layer.request) continue;
      boxes.push({
        originCell: layer.request.originCell,
        dims: layer.request.dims,
        cellSize: layer.request.cellSize,
        startTime: effect.startTime + layer.delay,
      });
    }
    return boxes;
  }

  /** Box, start and age of the first volume layer of a playing effect, for a viewer; null once it has ended. */
  describe(handle: number): VfxBoxDescription | null {
    return this.describeBoxes(handle)[0] ?? null;
  }

  dispose(): void {
    this.clear();
    if (this.edits && this.worldVolume) this.worldVolume.untrackEdits(this.edits);
    this.edits = null;
    this.worldVolume = null;
    this.connectivity.dispose();
  }

  private createLayer(
    layerDef: VfxLayerDefinition,
    aligned: boolean,
    index: number,
    effectPos: Vec3Tuple,
    effectDir: [number, number, number],
    effectSeed: number,
    albedo: Vec3Tuple | null,
  ): ActiveLayer {
    const basis = aligned ? buildDirectionBasis(effectDir) : null;
    const rawOffset = layerDef.offset ?? [0, 0, 0];
    const offset = basis ? rotateByBasis(basis, rawOffset) : rawOffset;
    const position: [number, number, number] = [
      effectPos[0] + offset[0],
      effectPos[1] + offset[1],
      effectPos[2] + offset[2],
    ];
    const dir = layerDef.particles?.direction
      ? normalize(
          basis ? rotateByBasis(basis, layerDef.particles.direction) : layerDef.particles.direction,
        )
      : effectDir;
    const seed = mixSeed(effectSeed, index + 1);
    const cell = layerDef.cellSize ?? (layerDef.kind === 'particles' ? 0.05 : 0.1);
    const rawSize = layerDef.size ?? [1, 1, 1];
    const { origin, dims } = basis
      ? orientedVolumeBox(
          cell,
          rawSize,
          layerDef.origin ?? [0.5, 0.5, 0.5],
          position,
          basis,
          Boolean(layerDef.growByConnectivity),
        )
      : {
          origin: effectBoxOrigin(
            { cellSize: cell, size: rawSize, origin: layerDef.origin },
            position,
          ),
          dims: [rawSize[0], rawSize[1], rawSize[2]] as [number, number, number],
        };

    const layer: ActiveLayer = {
      index,
      volumeId: this.nextVolumeId++,
      definition: layerDef,
      position,
      direction: dir,
      basis,
      seed,
      delay: Math.max(0, layerDef.delay ?? 0),
      duration: layerDuration(layerDef),
      particles: null,
      request: null,
      growth: null,
      center: [0, 0, 0],
      extent: [0, 0, 0],
      noiseOffset: [0, 0, 0],
      boxRadius: 0.5 * cell * Math.hypot(dims[0], dims[1], dims[2]),
      boxCenter: [
        (origin[0] + dims[0] / 2) * cell,
        (origin[1] + dims[1] / 2) * cell,
        (origin[2] + dims[2] / 2) * cell,
      ],
    };

    if (layerDef.kind === 'volume') {
      layer.request = createRequest(layer, origin, dims, albedo);
      const grow = layerDef.growByConnectivity;
      if (grow && cell === 0.1) {
        const seedCell: [number, number, number] = [
          Math.floor(position[0] * INV_VOXEL_SIZE) - origin[0],
          Math.floor(position[1] * INV_VOXEL_SIZE) - origin[1],
          Math.floor(position[2] * INV_VOXEL_SIZE) - origin[2],
        ];
        const field = new ConnectivityField(
          origin,
          dims,
          seedCell,
          Math.ceil(grow.maxSteps * CONNECTIVITY_UNITS_PER_CELL),
        );
        layer.growth = { field, params: null };
      }
    } else if (layerDef.kind === 'particles' && layerDef.particles) {
      layer.particles = {
        burst: spawnBurstParticles(layerDef.particles, position, dir, basis, seed),
        stream: new Map(),
        lastAge: -1,
      };
    }

    return layer;
  }

  private drop(effect: ActiveEffect): void {
    for (const layer of effect.layers) {
      if (layer.growth) layer.growth.field.disposed = true;
    }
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
      for (const layer of effect.layers) {
        const field = layer.growth?.field;
        if (!field) continue;
        if (all || (changed && field.overlapsBricks(changed))) {
          if (!field.dirty) field.changeAge = Math.max(0, time - effect.startTime - layer.delay);
          field.dirty = true;
        }
        if (layer.definition.enabled !== false && field.dirty && field.pendingJob === 0) {
          this.connectivity.request(field, volume);
        }
      }
    }
  }

  /**
   * Advances to `time` on the effect clock and returns what to draw. Effects past their end are dropped;
   * blocks interact with `isSolid` of the static world.
   */
  update(time: number, cameraPos: Vec3Tuple, world: VfxWorld): VfxFrame {
    this.time = time;
    this.syncWorld(world.volume, time);
    const volume = world.volume;
    const isSolid = (x: number, y: number, z: number) => volume.getVoxel(x, y, z) !== 0;
    this.volumes.length = 0;
    for (const list of this.particleLists) list.length = 0;
    const lightSources: Array<{ light: LocalLight; weight: number }> = [];
    const candidates: Array<{ layer: ActiveLayer; priority: number }> = [];

    for (const effect of this.effects.values()) {
      const effectAge = time - effect.startTime;
      if (effectAge > effect.duration) {
        this.drop(effect);
        continue;
      }
      if (effectAge < 0) continue;

      for (const layer of effect.layers) {
        const def = layer.definition;
        if (def.enabled === false) continue;
        const layerClock =
          effect.cycleDuration > 0 && !def.lifetime.loop
            ? effectAge % effect.cycleDuration
            : effectAge;
        const localAge = layerClock - layer.delay;
        if (localAge < 0 || localAge > layer.duration) continue;

        const lifeSeconds = def.lifetime.seconds;
        const curveAge = def.lifetime.loop && lifeSeconds > 0 ? localAge % lifeSeconds : localAge;
        const t = lifeSeconds > 0 ? Math.min(1, curveAge / lifeSeconds) : 1;

        if (layer.request) {
          // Keep noise scrolling continuously on unwrapped localAge so looping volumes never pop at wrap
          updateRequest(layer, localAge, t, effect.albedo);
          if (
            layer.growth &&
            !updateGrowth(layer, localAge, Math.max(0, effectAge - layer.delay))
          ) {
            continue;
          }
          if (layer.request.density > 0) {
            const distance = Math.max(
              0.5,
              Math.hypot(
                layer.boxCenter[0] - cameraPos[0],
                layer.boxCenter[1] - cameraPos[1],
                layer.boxCenter[2] - cameraPos[2],
              ) - layer.boxRadius,
            );
            candidates.push({ layer, priority: layer.boxRadius / distance });
          }
        }
        if (layer.particles && def.particles) {
          this.updateParticleLayer(layer, localAge, effect.albedo, isSolid);
        }
        if (def.light) {
          const light = layerLight(layer, localAge, t);
          if (light) lightSources.push(light);
        }
      }
    }

    for (const request of selectDrawnVolumes(candidates)) this.volumes.push(request);
    this.updateTransientBlocks(time, isSolid);

    mergeLights(lightSources, this.lights);
    return { volumes: this.volumes, particles: this.particleLists, lights: this.lights };
  }

  private updateTransientBlocks(
    time: number,
    isSolid: (x: number, y: number, z: number) => boolean,
  ): void {
    const blocks = this.transientBlocks;
    if (blocks.length === 0) return;

    const dt = PARTICLE_SIM_STEP;
    let write = 0;
    for (let i = 0; i < blocks.length; i++) {
      const b = blocks[i];
      const age = time - b.startTime;
      if (age >= b.life) continue;
      if (age >= 0) {
        const targetSteps = Math.floor((age + 1e-9) / dt);
        const steps = Math.min(PARTICLE_SIM_MAX_STEPS, targetSteps - b.simSteps);
        for (let s = 0; s < steps; s++) {
          b.simSteps++;
          if (b.settled) continue;

          b.vx += -b.drag * b.vx * dt;
          b.vy += (-b.gravity - b.drag * b.vy) * dt;
          b.vz += -b.drag * b.vz * dt;

          const pyCell = Math.floor(b.y * INV_VOXEL_SIZE);
          const pzCell = Math.floor(b.z * INV_VOXEL_SIZE);
          const nx = b.x + b.vx * dt;
          const hitX = findSolidAlongAxis(b.x, nx, (cx) => isSolid(cx, pyCell, pzCell));
          if (hitX !== null) {
            b.x = clampBeforeVoxel(b.x, nx, hitX);
            b.vx = -b.vx * b.bounce;
            b.vy *= b.friction;
            b.vz *= b.friction;
          } else {
            b.x = nx;
          }

          const pxCell = Math.floor(b.x * INV_VOXEL_SIZE);
          const ny = b.y + b.vy * dt;
          const hitY = findSolidAlongAxis(b.y, ny, (cy) => isSolid(pxCell, cy, pzCell));
          if (hitY !== null) {
            b.y = clampBeforeVoxel(b.y, ny, hitY);
            if (b.settle && b.vy < 0 && Math.abs(b.vy) < 1.3) {
              b.vx = 0;
              b.vy = 0;
              b.vz = 0;
              b.settled = true;
              continue;
            }
            b.vy = -b.vy * b.bounce;
            b.vx *= b.friction;
            b.vz *= b.friction;
          } else {
            b.y = ny;
          }

          const pyCellAfter = Math.floor(b.y * INV_VOXEL_SIZE);
          const nz = b.z + b.vz * dt;
          const hitZ = findSolidAlongAxis(b.z, nz, (cz) => isSolid(pxCell, pyCellAfter, cz));
          if (hitZ !== null) {
            b.z = clampBeforeVoxel(b.z, nz, hitZ);
            b.vz = -b.vz * b.bounce;
            b.vx *= b.friction;
            b.vy *= b.friction;
          } else {
            b.z = nz;
          }
        }

        const cell = b.cell;
        b.instance.x = (Math.floor(b.x / cell) + 0.5) * cell;
        b.instance.y = (Math.floor(b.y / cell) + 0.5) * cell;
        b.instance.z = (Math.floor(b.z / cell) + 0.5) * cell;
        this.particleLists[b.sizeIndex].push(b.instance);
      }
      blocks[write++] = b;
    }
    blocks.length = write;
  }

  private updateParticleLayer(
    layer: ActiveLayer,
    localAge: number,
    surfaceAlbedo: Vec3Tuple | null,
    isSolid: (x: number, y: number, z: number) => boolean,
  ): void {
    const def = layer.definition;
    const spec = def.particles!;
    const cell = def.cellSize ?? 0.05;
    const sizeIndex = PARTICLE_CELL_SIZES.indexOf(cell);
    const list = this.particleLists[Math.max(0, sizeIndex)];
    const state = layer.particles!;

    for (const p of state.burst) {
      this.stepAndEmitParticle(p, localAge, spec, cell, surfaceAlbedo, isSolid, list);
    }

    const rate = spec.rate ?? 0;
    if (rate > 0) {
      if (localAge < state.lastAge - 1e-6) state.stream.clear();
      state.lastAge = localAge;
      const emitEnd = def.lifetime.loop ? localAge : Math.min(localAge, def.lifetime.seconds);
      const maxIndex = Math.floor(emitEnd * rate);
      const minIndex = Math.max(0, Math.floor((localAge - spec.life[1]) * rate) - 1);
      for (const k of state.stream.keys()) {
        if (k < minIndex || k > maxIndex) state.stream.delete(k);
      }
      for (let k = minIndex; k <= maxIndex; k++) {
        let entry = state.stream.get(k);
        if (entry === undefined) {
          const slotRng = mulberry32(mixSeed(layer.seed, k + 0x1000));
          // Deterministic per-slot jitter breaks metronomic spawning while keeping timeline scrubbing exact
          const spawnAge = (k + slotRng()) / rate;
          if (!def.lifetime.loop && spawnAge > def.lifetime.seconds) {
            state.stream.set(k, null);
            continue;
          }
          const created = createParticle(
            spec,
            layer.position,
            layer.direction,
            layer.basis,
            spawnAge,
            slotRng,
          );
          if (localAge >= created.spawnAge + created.life) {
            state.stream.set(k, null);
            continue;
          }
          state.stream.set(k, created);
          entry = created;
        }
        if (entry === null) continue;
        if (localAge >= entry.spawnAge + entry.life) {
          state.stream.set(k, null);
          continue;
        }
        this.stepAndEmitParticle(entry, localAge, spec, cell, surfaceAlbedo, isSolid, list);
      }
    }
  }

  private stepAndEmitParticle(
    p: ParticleState,
    localAge: number,
    spec: VfxParticles,
    cell: number,
    surfaceAlbedo: Vec3Tuple | null,
    isSolid: (x: number, y: number, z: number) => boolean,
    list: ParticleInstance[],
  ): void {
    const age = localAge - p.spawnAge;
    if (age < 0 || age >= p.life) return;

    const collision = spec.collision ?? 'kill';
    const hasSim =
      collision !== 'kill' || Boolean(spec.turbulence && spec.turbulence.amplitude > 0);
    const g = spec.gravity;
    const k = Math.max(0, spec.drag);

    let px: number;
    let py: number;
    let pz: number;
    let vx: number;
    let vy: number;
    let vz: number;

    if (hasSim) {
      if (age < p.simAge - 1e-6) resetParticle(p);
      if (p.dead) return;
      simulateParticleTo(p, age, spec, isSolid);
      if (p.dead) return;
      px = p.x;
      py = p.y;
      pz = p.z;
      vx = p.vx;
      vy = p.vy;
      vz = p.vz;
    } else {
      if (age < p.simAge - 1e-6) resetParticle(p);
      if (age >= p.deathAge) return;
      if (age > p.simAge) {
        const from = p.simAge;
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
        p.simAge = age;
        if (age >= p.deathAge) return;
      }
      positionAt(p, age, g, k, _at);
      velocityAt(p, age, g, k, _vel);
      px = _at[0];
      py = _at[1];
      pz = _at[2];
      vx = _vel[0];
      vy = _vel[1];
      vz = _vel[2];
    }

    const life = age / p.life;
    if (spec.flicker && life > 0.72) {
      const wink = Math.sin(age * 38 + p.seedPhase);
      if (life > 0.78 && wink < -0.15) return;
    }
    if (spec.useSurfaceAlbedo && surfaceAlbedo) {
      p.color[0] = surfaceAlbedo[0];
      p.color[1] = surfaceAlbedo[1];
      p.color[2] = surfaceAlbedo[2];
    } else {
      evaluateGradient(spec.color, life, p.color, spec.colorSteps);
    }

    const headCx = Math.floor(px / cell);
    const headCy = Math.floor(py / cell);
    const headCz = Math.floor(pz / cell);
    let glow = Math.max(0, evaluateCurve(spec.emissive, life));
    if (spec.flicker && life > 0.7) {
      glow *= 0.55 + 0.45 * Math.max(0, Math.sin(age * 38 + p.seedPhase));
    }
    const inst = p.instance;
    inst.x = (headCx + 0.5) * cell;
    inst.y = (headCy + 0.5) * cell;
    inst.z = (headCz + 0.5) * cell;
    inst.glow = glow;
    list.push(inst);

    const trail = spec.trail;
    if (trail && trail.length > 0 && !p.settled) {
      const speed = Math.hypot(vx, vy, vz);
      if (speed > 0.35) {
        const count = Math.min(6, Math.round(trail.length));
        const fade = trail.fade ?? 0.55;
        let prevCx = headCx;
        let prevCy = headCy;
        let prevCz = headCz;
        let fadeMul = 1;
        for (let s = 1; s <= count; s++) {
          const dtBack = s * trail.stepSeconds;
          const tx = px - vx * dtBack;
          const ty = py - vy * dtBack;
          const tz = pz - vz * dtBack;
          const cx = Math.floor(tx / cell);
          const cy = Math.floor(ty / cell);
          const cz = Math.floor(tz / cell);
          fadeMul *= fade;
          if (cx === prevCx && cy === prevCy && cz === prevCz) continue;
          if (
            isSolid(
              Math.floor(tx * INV_VOXEL_SIZE),
              Math.floor(ty * INV_VOXEL_SIZE),
              Math.floor(tz * INV_VOXEL_SIZE),
            )
          ) {
            break;
          }
          prevCx = cx;
          prevCy = cy;
          prevCz = cz;
          const tColor = p.trailColors[s - 1];
          if (spec.useSurfaceAlbedo && surfaceAlbedo) {
            tColor[0] = surfaceAlbedo[0];
            tColor[1] = surfaceAlbedo[1];
            tColor[2] = surfaceAlbedo[2];
          } else {
            evaluateGradient(spec.color, Math.min(1, life + s * 0.14), tColor, spec.colorSteps);
          }
          const tInst = p.trailInstances[s - 1];
          tInst.x = (cx + 0.5) * cell;
          tInst.y = (cy + 0.5) * cell;
          tInst.z = (cz + 0.5) * cell;
          tInst.glow = glow * fadeMul;
          list.push(tInst);
        }
      }
    }
  }
}

function resolveVolumeAlbedo(def: VfxLayerDefinition, surfaceAlbedo: Vec3Tuple | null): Vec3Tuple {
  if (def.color?.gradient) {
    // Glowing volumes without an explicit albedo stay pure emissive (zero lighting overhead); setting
    // `color.albedo` alongside `gradient` enables hybrid fire-to-smoke lighting in the same volume.
    return def.color.albedo ?? [0, 0, 0];
  }
  return def.color?.useSurfaceAlbedo && surfaceAlbedo
    ? surfaceAlbedo
    : (def.color?.albedo ?? [0.8, 0.8, 0.8]);
}

function createRequest(
  layer: ActiveLayer,
  origin: [number, number, number],
  dims: [number, number, number],
  surfaceAlbedo: Vec3Tuple | null,
): VolumeRequest {
  const def = layer.definition;
  const cellSize = def.cellSize ?? 0.1;
  const rawUp = def.shape?.up ?? [0, 1, 0];
  return {
    id: layer.volumeId,
    cellSize,
    originCell: origin,
    dims: [...dims],
    shape: {
      type: def.shape?.type ?? 'sphere',
      center: layer.center,
      extent: layer.extent,
      up: normalize(layer.basis ? rotateByBasis(layer.basis, rawUp) : rawUp),
      softness: def.shape?.softness ?? 0.2,
    },
    noise: {
      frequency: def.noise?.frequency ?? 1,
      octaves: def.noise?.octaves ?? 1,
      strength: def.noise?.strength ?? 0,
      offset: layer.noiseOffset,
      warp: def.noise?.warp ?? 0,
      shapeWarp: def.noise?.shapeWarp ?? 0,
      shapeWarpScale: def.noise?.shapeWarpScale ?? 0.75,
      densityFloor: def.noise?.densityFloor ?? 0,
    },
    seed: layer.seed,
    density: 1,
    extinction: def.extinction ?? 4,
    albedo: resolveVolumeAlbedo(def, surfaceAlbedo),
    glow: def.color?.gradient
      ? {
          gradient: def.color.gradient,
          brightness: def.color.brightness ?? 1,
          temperature: 1,
          heightFalloff: def.color.heightFalloff ?? 0,
          steps: def.color.steps ?? 0,
        }
      : null,
    selfShadow: def.selfShadow === true,
  };
}

/**
 * Brings a volume layer to its state at `age` (`t` the share of its life gone by). Everything is read from
 * the definition again, so a viewer can swap it while the effect plays.
 */
function updateRequest(
  layer: ActiveLayer,
  age: number,
  t: number,
  surfaceAlbedo: Vec3Tuple | null,
): void {
  const def = layer.definition;
  const r = layer.request!;
  const lifetime = def.lifetime;
  const basis = layer.basis;
  const rawUp = def.shape?.up ?? [0, 1, 0];
  r.shape.type = def.shape?.type ?? 'sphere';
  r.shape.up = normalize(basis ? rotateByBasis(basis, rawUp) : rawUp);
  r.shape.softness = def.shape?.softness ?? 0.2;
  r.noise.frequency = def.noise?.frequency ?? 1;
  r.noise.octaves = def.noise?.octaves ?? 1;
  r.noise.strength = def.noise?.strength ?? 0;
  r.noise.warp = def.noise?.warp ?? 0;
  r.noise.shapeWarp = def.noise?.shapeWarp ?? 0;
  r.noise.shapeWarpScale = def.noise?.shapeWarpScale ?? 0.75;
  r.noise.densityFloor = def.noise?.densityFloor ?? 0;
  r.extinction = def.extinction ?? 4;
  r.albedo = resolveVolumeAlbedo(def, surfaceAlbedo);
  r.selfShadow = def.selfShadow === true;
  const gradient = def.color?.gradient;
  if (!gradient) r.glow = null;
  else {
    r.glow ??= { gradient, brightness: 1, temperature: 1, heightFalloff: 0, steps: 0 };
    r.glow.gradient = gradient;
    r.glow.brightness = def.color?.brightness ?? 1;
    r.glow.heightFalloff = def.color?.heightFalloff ?? 0;
    r.glow.steps = def.color?.steps ?? 0;
  }
  const scale = Math.max(0, evaluateCurve(lifetime.size, t));
  const shape = def.shape;
  const size = shape?.size ?? [1, 1, 1];
  const center = shape?.center ?? [0, 0, 0];
  const drift = shape?.drift;
  const driftAmt = drift
    ? lifetime.drift && lifetime.drift.length > 0
      ? evaluateCurve(lifetime.drift, t)
      : t
    : 0;
  const { extent, noiseOffset: offset } = layer;
  const localCenter: Vec3Tuple = [
    center[0] + (drift ? drift[0] * driftAmt : 0),
    center[1] + (drift ? drift[1] * driftAmt : 0),
    center[2] + (drift ? drift[2] * driftAmt : 0),
  ];
  const worldCenter = basis ? rotateByBasis(basis, localCenter) : localCenter;
  layer.center[0] = layer.position[0] + worldCenter[0];
  layer.center[1] = layer.position[1] + worldCenter[1];
  layer.center[2] = layer.position[2] + worldCenter[2];
  if (r.shape.type === 'sphere') {
    extent[0] = size[0] * scale;
    extent[1] = 0;
    extent[2] = 0;
  } else if (r.shape.type === 'ring') {
    extent[0] = size[0] * scale;
    extent[1] = size[1] * Math.max(0.25, Math.sqrt(scale));
    extent[2] = (size[2] > 0 ? size[2] : size[1]) * Math.max(0.25, Math.sqrt(scale));
  } else if (r.shape.type === 'plume') {
    extent[0] = size[0] * scale;
    extent[1] = size[1] * scale;
    extent[2] = (size[2] > 0 ? size[2] : size[0] * 0.55) * scale;
  } else {
    extent[0] = size[0] * scale;
    extent[1] = size[1] * scale;
    extent[2] = (r.shape.type === 'cone' || r.shape.type === 'flame' ? size[2] : size[0]) * scale;
  }
  const rawScroll = def.noise?.scroll ?? [0, 0, 0];
  const scroll = basis ? rotateByBasis(basis, rawScroll) : rawScroll;
  offset[0] = -scroll[0] * age;
  offset[1] = -scroll[1] * age;
  offset[2] = -scroll[2] * age;
  r.density = Math.max(0, evaluateCurve(lifetime.density, t));
  if (r.glow) r.glow.temperature = Math.max(0, evaluateCurve(lifetime.brightness, t));
}

/**
 * Moves a growing volume's front on to `frontAge` (per-cycle) while keeping `params.age` on the continuous
 * clock `fadeAge` shared with `syncWorld()` connectivity timestamps. False until the box has been filled.
 */
function updateGrowth(layer: ActiveLayer, frontAge: number, fadeAge: number): boolean {
  const growth = layer.growth!;
  const data = growth.field.data;
  const spec = layer.definition.growByConnectivity;
  if (!data || !spec) return false;
  const x = spec.growSeconds > 0 ? Math.min(1, frontAge / spec.growSeconds) : 1;
  const front = spec.maxSteps * (1 - (1 - x) * (1 - x));
  growth.params ??= { data, front: 0, softness: 1, age: 0, fadeInSeconds: 1 };
  const params = growth.params;
  params.data = data;
  params.front = front;
  params.softness = Math.max(0.5, spec.frontSoftness);
  params.age = fadeAge;
  params.fadeInSeconds = Math.max(0.01, spec.fadeInSeconds);
  layer.request!.growth = params;
  return true;
}

function layerLight(
  layer: ActiveLayer,
  age: number,
  t: number,
): { light: LocalLight; weight: number } | null {
  const def = layer.definition;
  const spec = def.light!;
  let gain = Math.max(0, evaluateCurve(def.lifetime.brightness, t));
  if (spec.flicker && spec.flicker.amplitude > 0) {
    // Two-octave fire flicker: a slower breath layered with a rapid crackle
    const slow = smoothNoise1d(age * spec.flicker.speed * 0.42, layer.seed) * 2 - 1;
    const fast = smoothNoise1d(age * spec.flicker.speed, mixSeed(layer.seed, 17)) * 2 - 1;
    const wobble = slow * 0.62 + fast * 0.38;
    gain *= Math.max(0, 1 + spec.flicker.amplitude * wobble);
  }
  if (spec.intensity <= 0 || gain <= 0) return null;
  const rawOffset = spec.offset ?? def.shape?.center ?? [0, 0, 0];
  const offset = layer.basis ? rotateByBasis(layer.basis, rawOffset) : rawOffset;
  return {
    light: {
      type: 'point',
      positionMeters: [
        layer.position[0] + offset[0],
        layer.position[1] + offset[1],
        layer.position[2] + offset[2],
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

function spawnBurstParticles(
  spec: VfxParticles,
  position: Vec3Tuple,
  direction: [number, number, number],
  basis: DirectionBasis | null,
  seed: number,
): ParticleState[] {
  const random = mulberry32(seed);
  const out: ParticleState[] = [];
  const delayMin = spec.delay ? spec.delay[0] : 0;
  const delaySpan = spec.delay ? Math.max(0, spec.delay[1] - spec.delay[0]) : 0;
  for (let i = 0; i < spec.count; i++) {
    const spawnAge = delayMin + delaySpan * random();
    out.push(createParticle(spec, position, direction, basis, spawnAge, random));
  }
  return out;
}

function createParticle(
  spec: VfxParticles,
  position: Vec3Tuple,
  direction: [number, number, number],
  basis: DirectionBasis | null,
  spawnAge: number,
  random: () => number,
): ParticleState {
  const [dx, dy, dz] = direction;
  const helper: [number, number, number] = Math.abs(dy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = normalize(cross(helper, direction));
  const v = cross(direction, u);
  const cosSpread = Math.cos((Math.min(180, Math.max(0, spec.spreadDeg)) * Math.PI) / 180);

  const cosTheta = 1 - random() * (1 - cosSpread);
  const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
  const phi = random() * TAU;
  const a = Math.cos(phi) * sinTheta;
  const b = Math.sin(phi) * sinTheta;
  const speed = spec.speed[0] + (spec.speed[1] - spec.speed[0]) * random();
  const life = spec.life[0] + (spec.life[1] - spec.life[0]) * random();

  let ox = 0;
  let oy = 0;
  let oz = 0;
  if (spec.spawnRadius) {
    // Uniform-ish point inside ellipsoid; rotated into the surface frame when `alignToDirection` is active
    const r = Math.cbrt(random());
    const theta = random() * TAU;
    const z = random() * 2 - 1;
    const xy = Math.sqrt(Math.max(0, 1 - z * z));
    const lx = r * xy * Math.cos(theta) * spec.spawnRadius[0];
    const ly = r * z * spec.spawnRadius[1];
    const lz = r * xy * Math.sin(theta) * spec.spawnRadius[2];
    if (basis) {
      [ox, oy, oz] = rotateByBasis(basis, [lx, ly, lz]);
    } else {
      ox = lx;
      oy = ly;
      oz = lz;
    }
  }

  const x0 = position[0] + ox;
  const y0 = position[1] + oy;
  const z0 = position[2] + oz;
  const vx0 = (u[0] * a + v[0] * b + dx * cosTheta) * speed;
  const vy0 = (u[1] * a + v[1] * b + dy * cosTheta) * speed;
  const vz0 = (u[2] * a + v[2] * b + dz * cosTheta) * speed;

  const color: [number, number, number] = [0, 0, 0];
  const trailLen = spec.trail ? Math.min(6, Math.max(0, Math.round(spec.trail.length))) : 0;
  const trailColors: Array<[number, number, number]> = [];
  const trailInstances: ParticleInstance[] = [];
  for (let i = 0; i < trailLen; i++) {
    const tc: [number, number, number] = [0, 0, 0];
    trailColors.push(tc);
    trailInstances.push({ x: 0, y: 0, z: 0, color: tc, glow: 0 });
  }

  return {
    x0,
    y0,
    z0,
    vx0,
    vy0,
    vz0,
    x: x0,
    y: y0,
    z: z0,
    vx: vx0,
    vy: vy0,
    vz: vz0,
    spawnAge,
    life,
    seedPhase: random() * TAU,
    deathAge: Number.POSITIVE_INFINITY,
    simAge: 0,
    simSteps: 0,
    settled: false,
    dead: false,
    color,
    instance: { x: 0, y: 0, z: 0, color, glow: 0 },
    trailInstances,
    trailColors,
  };
}

function resetParticle(p: ParticleState): void {
  p.x = p.x0;
  p.y = p.y0;
  p.z = p.z0;
  p.vx = p.vx0;
  p.vy = p.vy0;
  p.vz = p.vz0;
  p.simAge = 0;
  p.simSteps = 0;
  p.deathAge = Number.POSITIVE_INFINITY;
  p.settled = false;
  p.dead = false;
}

function compoundCycleDuration(definition: VfxEffectDefinition): number {
  if (definition.kind !== 'compound' || !definition.loop) return 0;
  let maxEnd = definition.duration ?? 0;
  for (const layer of definition.layers) {
    if (layer.enabled === false) continue;
    const dur = layerDuration(layer);
    if (Number.isFinite(dur)) maxEnd = Math.max(maxEnd, (layer.delay ?? 0) + dur);
  }
  return maxEnd;
}

/** Walks every voxel entered along one axis from `from` to `to`, returning the first solid voxel or null. */
function findSolidAlongAxis(
  from: number,
  to: number,
  isSolidAt: (cell: number) => boolean,
): number | null {
  const start = Math.floor(from * INV_VOXEL_SIZE);
  const end = Math.floor(to * INV_VOXEL_SIZE);
  if (start === end) return isSolidAt(end) ? end : null;
  const step = end > start ? 1 : -1;
  for (let c = start + step; ; c += step) {
    if (isSolidAt(c)) return c;
    if (c === end) return null;
  }
}

/** Clamps a coordinate to the open side just outside a struck voxel cell along the direction of motion. */
function clampBeforeVoxel(from: number, to: number, hitCell: number): number {
  const start = Math.floor(from * INV_VOXEL_SIZE);
  if (start === hitCell) return from;
  return to > from ? hitCell * VOXEL_SIZE - 1e-4 : (hitCell + 1) * VOXEL_SIZE + 1e-4;
}

/**
 * Advances a simulated particle using exact fixed 120 Hz substeps with swept axis-separated voxel
 * collision (bounce or settle) and optional 3D sinusoidal turbulence. Sub-step remainders accumulate
 * until a full step elapses so trajectories stay identical across framerates and timeline scrubs.
 */
function simulateParticleTo(
  p: ParticleState,
  targetAge: number,
  spec: VfxParticles,
  isSolid: (x: number, y: number, z: number) => boolean,
): void {
  if (p.dead) return;
  const dt = PARTICLE_SIM_STEP;
  const targetSteps = Math.floor((targetAge + 1e-9) / dt);
  const steps = Math.min(PARTICLE_SIM_MAX_STEPS, targetSteps - p.simSteps);
  if (steps <= 0) return;

  const g = spec.gravity;
  const drag = Math.max(0, spec.drag);
  const collision = spec.collision ?? 'kill';
  const bounce = Math.min(1, Math.max(0, spec.bounce ?? 0.45));
  const friction = Math.min(1, Math.max(0, spec.friction ?? 0.7));
  const turbAmp = spec.turbulence?.amplitude ?? 0;
  const turbFreq = (spec.turbulence?.frequency ?? 1) * TAU;
  // Per-particle frequency/amplitude variety derived deterministically from seedPhase so embers weave organically
  const uSeed = (p.seedPhase / TAU) % 1;
  const freqScale = 0.65 + uSeed * 0.7;
  const ampScale = 0.6 + ((uSeed * 7.31) % 1) * 0.75;
  const phX0 = p.seedPhase;
  const phY0 = p.seedPhase * 1.618 + 1.1;
  const phZ0 = p.seedPhase * 2.236 + 2.4;

  for (let s = 0; s < steps; s++) {
    p.simSteps++;
    p.simAge = p.simSteps * dt;
    if (p.settled) continue;

    let ax = -drag * p.vx;
    let ay = -g - drag * p.vy;
    let az = -drag * p.vz;
    if (turbAmp > 0) {
      const f = p.simAge * turbFreq * freqScale;
      const a = turbAmp * ampScale;
      ax += (Math.sin(f * 0.65 + phX0) * 0.68 + Math.sin(f * 1.53 + phZ0) * 0.32) * a;
      ay += (Math.cos(f * 0.92 + phY0) * 0.65 + Math.sin(f * 1.87 + phX0) * 0.35) * a * 0.3;
      az += (Math.cos(f * 0.58 + phZ0) * 0.68 + Math.cos(f * 1.41 + phY0) * 0.32) * a;
    }

    p.vx += ax * dt;
    p.vy += ay * dt;
    p.vz += az * dt;

    // Swept axis-separated voxel collision so high-speed sparks never tunnel through 1-voxel walls
    const pyCell = Math.floor(p.y * INV_VOXEL_SIZE);
    const pzCell = Math.floor(p.z * INV_VOXEL_SIZE);
    const nx = p.x + p.vx * dt;
    const hitX = findSolidAlongAxis(p.x, nx, (cx) => isSolid(cx, pyCell, pzCell));
    if (hitX !== null) {
      if (collision === 'kill') {
        p.dead = true;
        return;
      }
      p.x = clampBeforeVoxel(p.x, nx, hitX);
      p.vx = -p.vx * bounce;
      p.vy *= friction;
      p.vz *= friction;
    } else {
      p.x = nx;
    }

    const pxCell = Math.floor(p.x * INV_VOXEL_SIZE);
    const ny = p.y + p.vy * dt;
    const hitY = findSolidAlongAxis(p.y, ny, (cy) => isSolid(pxCell, cy, pzCell));
    if (hitY !== null) {
      if (collision === 'kill') {
        p.dead = true;
        return;
      }
      p.y = clampBeforeVoxel(p.y, ny, hitY);
      if (collision === 'settle' && p.vy < 0 && Math.abs(p.vy) < 1.3) {
        p.vx = 0;
        p.vy = 0;
        p.vz = 0;
        p.settled = true;
        continue;
      }
      p.vy = -p.vy * bounce;
      p.vx *= friction;
      p.vz *= friction;
    } else {
      p.y = ny;
    }

    const pyCellAfter = Math.floor(p.y * INV_VOXEL_SIZE);
    const nz = p.z + p.vz * dt;
    const hitZ = findSolidAlongAxis(p.z, nz, (cz) => isSolid(pxCell, pyCellAfter, cz));
    if (hitZ !== null) {
      if (collision === 'kill') {
        p.dead = true;
        return;
      }
      p.z = clampBeforeVoxel(p.z, nz, hitZ);
      p.vz = -p.vz * bounce;
      p.vx *= friction;
      p.vy *= friction;
    } else {
      p.z = nz;
    }
  }
}

/**
 * Where a block is at `age`: thrown with its starting velocity, pulled down by `gravity` and slowed by a drag
 * that takes `drag` of its speed per second (v' = g - drag * v), worked out in closed form so the path does
 * not depend on the frame rate.
 */
export function positionAt(
  p: {
    x0: number;
    y0: number;
    z0: number;
    vx?: number;
    vy?: number;
    vz?: number;
    vx0?: number;
    vy0?: number;
    vz0?: number;
  },
  age: number,
  gravity: number,
  drag: number,
  out: [number, number, number],
): [number, number, number] {
  const vx = p.vx0 ?? p.vx ?? 0;
  const vy = p.vy0 ?? p.vy ?? 0;
  const vz = p.vz0 ?? p.vz ?? 0;
  if (drag < 1e-4) {
    out[0] = p.x0 + vx * age;
    out[1] = p.y0 + vy * age - 0.5 * gravity * age * age;
    out[2] = p.z0 + vz * age;
    return out;
  }
  const decay = (1 - Math.exp(-drag * age)) / drag;
  const terminal = -gravity / drag;
  out[0] = p.x0 + vx * decay;
  out[1] = p.y0 + terminal * age + (vy - terminal) * decay;
  out[2] = p.z0 + vz * decay;
  return out;
}

function velocityAt(
  p: Pick<ParticleState, 'vx0' | 'vy0' | 'vz0'>,
  age: number,
  gravity: number,
  drag: number,
  out: [number, number, number],
): [number, number, number] {
  if (drag < 1e-4) {
    out[0] = p.vx0;
    out[1] = p.vy0 - gravity * age;
    out[2] = p.vz0;
    return out;
  }
  const e = Math.exp(-drag * age);
  const terminal = -gravity / drag;
  out[0] = p.vx0 * e;
  out[1] = terminal + (p.vy0 - terminal) * e;
  out[2] = p.vz0 * e;
  return out;
}

/** Smooth noise in 0..1 along one axis, the same for the same seed. */
function smoothNoise1d(x: number, seed: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const u = f * f * (3 - 2 * f);
  return hash01(i, seed) * (1 - u) + hash01(i + 1, seed) * u;
}

function mixSeed(seed: number, salt: number): number {
  let h = (Math.imul(seed | 0, 0x27d4eb2d) ^ Math.imul(salt | 0, 0x165667b1)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

function hash01(i: number, seed: number): number {
  return mixSeed(seed, i) / 4294967296;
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

function layerAlignsToDirection(
  definition: VfxEffectDefinition,
  layer: VfxLayerDefinition,
): boolean {
  return (
    layer.alignToDirection ??
    (definition.kind === 'compound' && definition.alignToDirection === true)
  );
}

/** Builds a right-handed orthonormal basis whose +Y aligns with `dir`. */
function buildDirectionBasis(dir: readonly [number, number, number]): DirectionBasis {
  const up = normalize(dir);
  if (up[1] > 0.9999) {
    return { right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1] };
  }
  if (up[1] < -0.9999) {
    return { right: [1, 0, 0], up: [0, -1, 0], forward: [0, 0, -1] };
  }
  const right = normalize(cross(up, [0, 1, 0]));
  const forward = cross(right, up);
  return { right, up, forward };
}

function rotateByBasis(
  basis: DirectionBasis,
  v: readonly [number, number, number],
): [number, number, number] {
  const { right, up, forward } = basis;
  return [
    right[0] * v[0] + up[0] * v[1] + forward[0] * v[2],
    right[1] * v[0] + up[1] * v[1] + forward[1] * v[2],
    right[2] * v[0] + up[2] * v[1] + forward[2] * v[2],
  ];
}

/**
 * Computes the world-axis-aligned voxel box (`origin`, `dims`) that tightly encloses a local volume box
 * rotated into `basis` around `position`. Preserves exact `dims` for all 6 voxel face normals while clamping
 * diagonal normals within the atlas/growth page limit.
 */
function orientedVolumeBox(
  cell: number,
  size: Vec3Tuple,
  localOrigin: Vec3Tuple,
  position: Vec3Tuple,
  basis: DirectionBasis,
  growing: boolean,
): { origin: [number, number, number]; dims: [number, number, number] } {
  const minW: [number, number, number] = [
    Number.POSITIVE_INFINITY,
    Number.POSITIVE_INFINITY,
    Number.POSITIVE_INFINITY,
  ];
  const maxW: [number, number, number] = [
    Number.NEGATIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
  ];
  const lx = [-localOrigin[0] * size[0], (1 - localOrigin[0]) * size[0]];
  const ly = [-localOrigin[1] * size[1], (1 - localOrigin[1]) * size[1]];
  const lz = [-localOrigin[2] * size[2], (1 - localOrigin[2]) * size[2]];
  for (const cx of lx) {
    for (const cy of ly) {
      for (const cz of lz) {
        const w = rotateByBasis(basis, [cx, cy, cz]);
        for (let a = 0; a < 3; a++) {
          if (w[a] < minW[a]) minW[a] = w[a];
          if (w[a] > maxW[a]) maxW[a] = w[a];
        }
      }
    }
  }
  const origin: [number, number, number] = [0, 0, 0];
  const dims: [number, number, number] = [1, 1, 1];
  for (let a = 0; a < 3; a++) {
    const maxDim = growing ? GROWTH_SLOT_DIMS[a] : 64;
    const rawDim = Math.max(1, Math.ceil(maxW[a] - minW[a] - 1e-6));
    const dim = Math.min(maxDim, rawDim);
    const excess = rawDim - dim;
    dims[a] = dim;
    origin[a] = Math.round(position[a] / cell + minW[a] + excess * 0.5);
  }
  return { origin, dims };
}

const _from: [number, number, number] = [0, 0, 0];
const _to: [number, number, number] = [0, 0, 0];
const _at: [number, number, number] = [0, 0, 0];
const _vel: [number, number, number] = [0, 0, 0];
