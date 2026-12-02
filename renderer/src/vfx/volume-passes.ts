import {
  abs,
  attribute,
  Break,
  clamp,
  dot,
  exp,
  Fn,
  float,
  floor,
  If,
  int,
  ivec2,
  ivec3,
  Loop,
  length,
  localId,
  max,
  min,
  mix,
  mrt,
  normalize,
  positionGeometry,
  property,
  screenCoordinate,
  select,
  sqrt,
  texture3DLoad,
  textureLoad,
  textureStore,
  uint,
  uvec3,
  vec2,
  vec3,
  vec4,
  workgroupId,
} from 'three/tsl';
import {
  BackSide,
  CustomBlending,
  type DataTexture,
  MeshBasicNodeMaterial,
  type Node,
  OneFactor,
  QuadMesh,
  SrcAlphaFactor,
  type Storage3DTexture,
  type StorageBufferNode,
  type Texture,
  type UniformNode,
  type Vector2,
  ZeroFactor,
} from 'three/webgpu';
import { createGpuRayHelpers } from '../gi/lumen-ray-trace.ts';
import { LUMEN_PROBE_SAMPLE_CONFIG, type LumenPassContext } from '../gi/lumen-types.ts';
import { createVoxelSamplingHelpers } from '../gi/lumen-voxel-sampling.ts';
import { CONNECTIVITY_UNITS_PER_CELL, CONNECTIVITY_UNREACHED } from './connectivity.ts';
import { CONNECTIVITY_TICKS_PER_SECOND } from './connectivity-field.ts';
import { GROWTH_PAGE_SLOTS_X, GROWTH_SLOT_CELLS, GROWTH_SLOT_DIMS } from './volume-atlas.ts';

/** vec4s per volume in the parameter buffer (layout in `readVolume`). */
export const VOLUME_PARAM_VEC4S = 13;
/** Texels across a row of the temperature ramp texture; one row per volume. */
export const VOLUME_GRADIENT_WIDTH = 64;
/** Work list entry: bits 0-7 the volume's index, then 5 bits each for its brick's x, y and z. */
export const VOLUME_WORK_BRICK_SHIFT = 8;
export const VOLUME_WORK_BRICK_BITS = 5;
/** Set on a work list entry whose brick is only to be emptied. */
export const VOLUME_WORK_CLEAR_FLAG = 0x80000000;
/** Workgroups a brick takes: its 8x8x8 cells are two groups of 8x8x4 threads. */
export const VOLUME_WORKGROUPS_PER_BRICK = 2;
export const VOLUME_WORKGROUP_SIZE: [number, number, number] = [8, 8, 4];

/**
 * Share of the Sun's light a cell of full albedo sends on toward the eye. One scattering alone would give a
 * quarter; thick smoke and cloud look brighter than that because the light scatters many times inside them.
 */
const VOLUME_SUN_SCATTER = 0.5;
/** Cells a cell looks through its own volume toward the Sun for what shades it. */
const SELF_SHADOW_REACH_CELLS = 32;
/** Optical depth past which a line toward the light lets under 1% through; it is not walked any further. */
const OPAQUE_OPTICAL_DEPTH = 4.6;
/** Scales a sum of value noise octaves to a standard deviation of about 0.5. */
const NOISE_SPREAD = 1.45;
/** Cells a cell looks up through its own volume, along each of five lines, to see how much sky light it keeps. */
const SKY_OCCLUSION_REACH_CELLS = 10;
/** Share of the ambient light a cell keeps however much of its volume lies above it. */
const SKY_OCCLUSION_FLOOR = 0.35;
/** How far a cell looks for something between it and the Sun, in meters and in voxel steps. */
const SUN_RAY_METERS = 48;
const SUN_RAY_STEPS = 128;
/** Transmittance below which a view ray has nothing more to gain. */
const MIN_TRANSMITTANCE = 0.01;

/** The pair of 3D textures a set of volumes lives in. */
export interface VolumePage {
  /** Extinction coefficient per cell, per meter (r32float). */
  extinction: Storage3DTexture;
  /** Radiance each cell sends toward the eye (rgba16float). */
  lighting: Storage3DTexture;
  /** Most cells a view ray crosses in a volume of this page. */
  maxRaySteps: number;
}

export interface VolumeShared {
  /** `VOLUME_PARAM_VEC4S` vec4s per volume. */
  params: StorageBufferNode<'vec4'>;
  /** Temperature ramps of the glowing volumes, one row each. */
  gradients: DataTexture;
  /** 1 while volumes may shadow themselves (a quality setting). */
  uSelfShadow: UniformNode<'float', number>;
  /** Size of the targets the volumes are accumulated in. */
  uAccumSize: UniformNode<'vec2', Vector2>;
  /** Pixels of the frame per pixel of the accumulation targets along each axis: 1 or 2. */
  uAccumScale: UniformNode<'float', number>;
  /**
   * Per accumulation pixel: the distance of the opaque surface in x and of the nearest glass in y (0 = none).
   * See `createVolumeGuideQuad`.
   */
  guide: Texture;
}

/** The fields of one volume's parameters (packed by `VolumeRenderer`). */
function readVolume(shared: VolumeShared, index: Node<'uint'>) {
  const base = index.mul(uint(VOLUME_PARAM_VEC4S));
  const at = (i: number) => shared.params.element(base.add(uint(i)));
  const v0 = at(0);
  const v1 = at(1);
  const v2 = at(2);
  const v3 = at(3);
  const v4 = at(4);
  const v5 = at(5);
  const v6 = at(6);
  const v7 = at(7);
  const v8 = at(8);
  const v9 = at(9);
  const v10 = at(10);
  const v11 = at(11);
  const v12 = at(12);
  return {
    originCell: v0.xyz,
    cellSize: v0.w,
    dims: v1.xyz,
    cellsPerVoxel: v1.w,
    pageOffset: v2.xyz,
    shapeType: v2.w,
    shapeCenter: v3.xyz,
    softness: v3.w,
    shapeExtent: v4.xyz,
    densityScale: v4.w,
    shapeUp: v5.xyz,
    extinction: v5.w,
    noiseOffset: v6.xyz,
    noiseFrequency: v6.w,
    noiseStrength: v7.x,
    noiseOctaves: v7.y,
    seed: v7.z,
    gradientRow: v7.w,
    albedo: v8.xyz,
    brightness: v8.w,
    temperatureScale: v9.x,
    heightFalloff: v9.y,
    selfShadow: v9.z,
    growthFront: v10.x,
    growthSoftness: v10.y,
    age: v10.z,
    fadeInSeconds: v10.w,
    /** The part of the box that may hold smoke, in its cells: all that is drawn. */
    drawLo: v11.xyz,
    drawHi: v12.xyz,
  };
}

/** The cell a compute thread works on: which volume, and the cell's place in it. */
function workCell(work: StorageBufferNode<'uint'>) {
  const group = workgroupId.x;
  const entry = work.element(group.div(uint(VOLUME_WORKGROUPS_PER_BRICK))).toVar();
  const half = group.mod(uint(VOLUME_WORKGROUPS_PER_BRICK));
  const mask = uint((1 << VOLUME_WORK_BRICK_BITS) - 1);
  const brick = (axis: number) =>
    entry.shiftRight(uint(VOLUME_WORK_BRICK_SHIFT + axis * VOLUME_WORK_BRICK_BITS)).bitAnd(mask);
  const cell = uvec3(
    brick(0).mul(uint(8)).add(localId.x),
    brick(1).mul(uint(8)).add(localId.y),
    brick(2)
      .mul(uint(8))
      .add(localId.z)
      .add(half.mul(uint(VOLUME_WORKGROUP_SIZE[2]))),
  ).toVar();
  return {
    volume: entry.bitAnd(uint(0xff)),
    clear: entry.bitAnd(uint(VOLUME_WORK_CLEAR_FLAG)).notEqual(uint(0)),
    cell,
  };
}

/** A value in 0..1 from a lattice point and a seed; integer arithmetic only, so every GPU agrees on it. */
function latticeHash(
  x: Node<'int'>,
  y: Node<'int'>,
  z: Node<'int'>,
  seed: Node<'uint'>,
): Node<'float'> {
  const mixed = x
    .toUint()
    .mul(uint(0x8da6b343))
    .bitXor(y.toUint().mul(uint(0xd8163841)))
    .bitXor(z.toUint().mul(uint(0xcb1ab31f)))
    .bitXor(seed.mul(uint(0x9e3779b9)))
    .toVar();
  mixed.assign(mixed.bitXor(mixed.shiftRight(uint(15))).mul(uint(0x2c1b3c6d)));
  mixed.assign(mixed.bitXor(mixed.shiftRight(uint(12))).mul(uint(0x297a2d39)));
  mixed.assign(mixed.bitXor(mixed.shiftRight(uint(15))));
  return mixed.toFloat().mul(1 / 4294967295);
}

/** Value noise in 0..1: lattice hashes joined by a smooth trilinear blend. */
function valueNoise(position: Node<'vec3'>, seed: Node<'uint'>): Node<'float'> {
  const cell = floor(position).toVar();
  const f = position.sub(cell).toVar();
  const u = f
    .mul(f)
    .mul(vec3(3.0).sub(f.mul(2.0)))
    .toVar();
  const ix = cell.x.toInt().toVar();
  const iy = cell.y.toInt().toVar();
  const iz = cell.z.toInt().toVar();
  const corner = (dx: number, dy: number, dz: number) =>
    latticeHash(ix.add(int(dx)), iy.add(int(dy)), iz.add(int(dz)), seed);
  const x00 = mix(corner(0, 0, 0), corner(1, 0, 0), u.x);
  const x10 = mix(corner(0, 1, 0), corner(1, 1, 0), u.x);
  const x01 = mix(corner(0, 0, 1), corner(1, 0, 1), u.x);
  const x11 = mix(corner(0, 1, 1), corner(1, 1, 1), u.x);
  return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

/**
 * Fractal noise centred on 0 with a standard deviation of about 0.5 (it rarely leaves -1..1): octaves of value
 * noise, each twice as fine and half as strong as the one before. Value noise alone varies far less than its
 * lattice values, so the sum is scaled up to that spread.
 */
function fractalNoise(
  position: Node<'vec3'>,
  octaves: Node<'int'>,
  seed: Node<'uint'>,
): Node<'float'> {
  const sum = float(0.0).toVar();
  const weight = float(0.0).toVar();
  const amplitude = float(1.0).toVar();
  const scale = float(1.0).toVar();
  Loop({ start: int(0), end: octaves }, ({ i }) => {
    const noise = valueNoise(position.mul(scale), seed.add(int(i).toUint()));
    sum.addAssign(noise.mul(2.0).sub(1.0).mul(amplitude));
    weight.addAssign(amplitude.mul(amplitude));
    amplitude.mulAssign(0.5);
    scale.mulAssign(2.0);
  });
  return sum.div(sqrt(max(weight, float(1e-6)))).mul(NOISE_SPREAD);
}

/**
 * Density in 0..1 of a volume's shape at `position`: 1 well inside, falling to 0 across `softness` at its edge.
 * A sphere has radius `extent.x`. A cylinder or cone stands on `center` along `up`, `extent.y` tall, its radius
 * running from `extent.x` at the foot to `extent.z` at the top.
 */
function shapeDensity(
  position: Node<'vec3'>,
  volume: ReturnType<typeof readVolume>,
): Node<'float'> {
  const rel = position.sub(volume.shapeCenter).toVar();
  const softness = max(volume.softness, float(1e-4));
  const edge = (inside: Node<'float'>) => {
    const t = clamp(inside.div(softness), float(0.0), float(1.0));
    return t.mul(t).mul(float(3.0).sub(t.mul(2.0)));
  };
  const sphere = edge(volume.shapeExtent.x.sub(length(rel)));

  const height = max(volume.shapeExtent.y, float(1e-4));
  const along = dot(rel, volume.shapeUp).toVar();
  const radial = length(rel.sub(volume.shapeUp.mul(along)));
  const radius = mix(
    volume.shapeExtent.x,
    volume.shapeExtent.z,
    clamp(along.div(height), float(0.0), float(1.0)),
  );
  const column = min(edge(radius.sub(radial)), min(edge(along), edge(height.sub(along))));
  return select(volume.shapeType.lessThan(0.5), sphere, column);
}

/**
 * How far a cell of a growing volume has filled in, 0..1: it fills as the front passes its distance from the
 * seed through connected air, over the front's soft width, and a cell connected after the start (a wall was
 * blown open) also fades in over `fadeInSeconds` from then. Cells the air does not connect stay empty.
 */
function growthFactor(
  growth: StorageBufferNode<'uint'>,
  volume: ReturnType<typeof readVolume>,
  cell: Node<'uvec3'>,
): Node<'float'> {
  const [sx, sy, sz] = GROWTH_SLOT_DIMS;
  const slot = floor(volume.pageOffset.x.div(sx))
    .add(floor(volume.pageOffset.z.div(sz)).mul(GROWTH_PAGE_SLOTS_X))
    .toUint();
  const index = slot
    .mul(uint(GROWTH_SLOT_CELLS))
    .add(cell.x)
    .add(cell.y.mul(uint(sx)))
    .add(cell.z.mul(uint(sx * sy)));
  const packed = growth.element(index).toVar();
  const units = packed.bitAnd(uint(0xffff)).toVar();
  const tick = packed.shiftRight(uint(16)).toFloat().toVar();
  const distance = units.toFloat().div(CONNECTIVITY_UNITS_PER_CELL);
  const reach = clamp(
    volume.growthFront.sub(distance).div(max(volume.growthSoftness, float(1e-3))),
    0.0,
    1.0,
  );
  const connectedAt = tick.sub(1.0).div(CONNECTIVITY_TICKS_PER_SECOND);
  const fade = select(
    tick.lessThan(0.5),
    float(1.0),
    clamp(volume.age.sub(connectedAt).div(max(volume.fadeInSeconds, float(1e-3))), 0.0, 1.0),
  );
  return select(units.equal(uint(CONNECTIVITY_UNREACHED)), float(0.0), reach.mul(fade));
}

/**
 * Compute pass 1: the extinction coefficient of each cell of the bricks in the work list, from the volume's
 * shape and noise. Cells inside a solid voxel of the static world hold nothing. The noise takes only the
 * cell's whole-number place in the world, the volume's seed and its drift so far, so the same effect looks
 * the same on every machine.
 */
export function createVolumeExtinctionComputeFn(
  ctx: LumenPassContext,
  shared: VolumeShared,
  work: StorageBufferNode<'uint'>,
  page: VolumePage,
  growth: StorageBufferNode<'uint'> | null = null,
) {
  const { sampleVoxel } = createVoxelSamplingHelpers(ctx);
  return Fn(() => {
    const item = workCell(work);
    const volume = readVolume(shared, item.volume);
    const cellF = vec3(item.cell).toVar();
    const sigma = float(0.0).toVar();

    If(
      item.clear
        .not()
        .and(cellF.x.lessThan(volume.dims.x))
        .and(cellF.y.lessThan(volume.dims.y))
        .and(cellF.z.lessThan(volume.dims.z)),
      () => {
        const worldCell = volume.originCell.add(cellF).toVar();
        const voxel = floor(worldCell.div(volume.cellsPerVoxel));
        const solid = sampleVoxel(voxel.x.toInt(), voxel.y.toInt(), voxel.z.toInt());
        If(solid.equal(uint(0)), () => {
          const position = worldCell.add(0.5).mul(volume.cellSize).toVar();
          const shape = shapeDensity(position, volume).toVar();
          // Known before the noise, which is the costly part: a cell outside the shape, or one the front of a
          // growing volume has not reached, holds nothing
          const scale = volume.densityScale.toVar();
          if (growth) scale.mulAssign(growthFactor(growth, volume, item.cell));
          If(shape.mul(scale).greaterThan(0.0), () => {
            const noise = fractalNoise(
              position.add(volume.noiseOffset).mul(volume.noiseFrequency),
              volume.noiseOctaves.toInt(),
              volume.seed.toUint(),
            );
            const density = max(shape.mul(float(1.0).add(volume.noiseStrength.mul(noise))), 0.0);
            sigma.assign(density.mul(scale).mul(volume.extinction));
          });
        });
      },
    );

    const texel = uvec3(vec3(item.cell).add(volume.pageOffset));
    textureStore(page.extinction, texel, vec4(sigma, 0.0, 0.0, 0.0));
  });
}

/**
 * Compute pass 2: the radiance each cell of the bricks in the work list sends toward the eye. A glowing volume
 * looks its colour up by temperature; any other is lit by the world radiance cache and by the Sun, which walls
 * and, where the volume asks for it, the volume itself shadow. It runs after pass 1 so the cells toward the
 * Sun are already written.
 */
export function createVolumeLightingComputeFn(
  ctx: LumenPassContext,
  cacheReadNode: StorageBufferNode<'vec4'>,
  shared: VolumeShared,
  work: StorageBufferNode<'uint'>,
  page: VolumePage,
) {
  const { sampleProbeCache, traceVisibilityRay } = createGpuRayHelpers(ctx, cacheReadNode);
  const { sampleVoxel } = createVoxelSamplingHelpers(ctx);
  return Fn(() => {
    const item = workCell(work);
    const volume = readVolume(shared, item.volume);
    const cellF = vec3(item.cell).toVar();
    const texel = ivec3(cellF.add(volume.pageOffset)).toVar();
    const position = volume.originCell.add(cellF).add(0.5).mul(volume.cellSize).toVar();
    const radiance = vec3(0.0).toVar();
    // Cells past the box's far side (it is padded to whole bricks) and cells inside a solid voxel hold no
    // smoke, so they are never drawn and are not lit. Lighting one inside a wall is among the costliest: every
    // line it traces is blocked at once. They are still written, black: a cell freed by a blast shows black
    // until its brick's next refresh rather than whatever the slot held before, maybe another volume's glow.
    const voxel = floor(volume.originCell.add(cellF).div(volume.cellsPerVoxel));
    const live = cellF.x
      .lessThan(volume.dims.x)
      .and(cellF.y.lessThan(volume.dims.y))
      .and(cellF.z.lessThan(volume.dims.z))
      .and(sampleVoxel(voxel.x.toInt(), voxel.y.toInt(), voxel.z.toInt()).equal(uint(0)));

    If(live, () => {
      If(volume.gradientRow.greaterThanEqual(0.0), () => {
        const sigma = texture3DLoad(page.extinction, texel).x;
        If(sigma.greaterThan(0.0), () => {
          const above = max(dot(position.sub(volume.shapeCenter), volume.shapeUp), float(0.0));
          const cooling = clamp(float(1.0).sub(above.mul(volume.heightFalloff)), 0.0, 1.0);
          const temperature = clamp(
            sigma.div(volume.extinction).mul(cooling).mul(volume.temperatureScale),
            0.0,
            1.0,
          );
          const at = temperature.mul(VOLUME_GRADIENT_WIDTH - 1);
          const lower = floor(at);
          const row = volume.gradientRow.toInt();
          const cold = textureLoad(shared.gradients, ivec2(lower.toInt(), row)).xyz;
          const hot = textureLoad(
            shared.gradients,
            ivec2(min(lower.add(1.0), float(VOLUME_GRADIENT_WIDTH - 1)).toInt(), row),
          ).xyz;
          radiance.assign(mix(cold, hot, at.sub(lower)).mul(volume.brightness));
        });
      }).Else(() => {
        const ambient = sampleProbeCache(position, vec3(0.0), LUMEN_PROBE_SAMPLE_CONFIG).toVar();
        const sun = vec3(0.0).toVar();
        const sunRay = traceVisibilityRay(
          position,
          ctx.uSunDir,
          float(SUN_RAY_METERS),
          SUN_RAY_STEPS,
        );
        If(sunRay.clear.equal(uint(1)), () => {
          sun.assign(ctx.uSunColor.mul(sunRay.transmittance).mul(VOLUME_SUN_SCATTER));
        });
        If(volume.selfShadow.mul(shared.uSelfShadow).greaterThan(0.5), () => {
          // Optical depth through the volume's own cells along `dir`, from where the ray leaves this cell to
          // `reach` cells away or the end of the box. The ray is walked cell by cell, each weighted by the
          // length it runs through it: sampling at fixed steps instead picks a slightly different set of
          // cells for each neighbour, which shows as streaks across smooth smoke.
          const depthAlong = (dir: Node<'vec3'>, reach: number) => {
            const steps = Math.ceil(reach * Math.sqrt(3)) + 1;
            const origin = cellF.add(0.5);
            const safeAxis = (d: Node<'float'>) =>
              select(
                abs(d).lessThan(1e-5),
                select(d.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
                d,
              );
            const safe = vec3(safeAxis(dir.x), safeAxis(dir.y), safeAxis(dir.z)).toVar();
            const inv = vec3(1.0).div(safe).toVar();
            const stepSign = vec3(
              select(safe.x.greaterThan(0.0), float(1.0), float(-1.0)),
              select(safe.y.greaterThan(0.0), float(1.0), float(-1.0)),
              select(safe.z.greaterThan(0.0), float(1.0), float(-1.0)),
            ).toVar();
            const tDelta = abs(inv).toVar();
            const cell = cellF.toVar();
            const tMax = cell
              .add(max(stepSign, vec3(0.0)))
              .sub(origin)
              .mul(inv)
              .toVar();
            const t = float(0.0).toVar();
            const depth = float(0.0).toVar();
            // In cells times extinction: past it the line lets almost nothing through
            const opaqueDepth = float(OPAQUE_OPTICAL_DEPTH).div(volume.cellSize);
            const advance = () => {
              If(tMax.x.lessThan(tMax.y).and(tMax.x.lessThan(tMax.z)), () => {
                t.assign(tMax.x);
                tMax.x.addAssign(tDelta.x);
                cell.x.addAssign(stepSign.x);
              })
                .ElseIf(tMax.y.lessThan(tMax.z), () => {
                  t.assign(tMax.y);
                  tMax.y.addAssign(tDelta.y);
                  cell.y.addAssign(stepSign.y);
                })
                .Else(() => {
                  t.assign(tMax.z);
                  tMax.z.addAssign(tDelta.z);
                  cell.z.addAssign(stepSign.z);
                });
            };
            // Out of this cell first: a cell does not shade itself
            advance();
            Loop(steps, () => {
              If(
                t
                  .greaterThanEqual(reach)
                  .or(depth.greaterThan(opaqueDepth))
                  .or(cell.x.lessThan(0.0))
                  .or(cell.y.lessThan(0.0))
                  .or(cell.z.lessThan(0.0))
                  .or(cell.x.greaterThanEqual(volume.dims.x))
                  .or(cell.y.greaterThanEqual(volume.dims.y))
                  .or(cell.z.greaterThanEqual(volume.dims.z)),
                () => {
                  Break();
                },
              );
              const exit = min(min(tMax.x, tMax.y), min(tMax.z, float(reach)));
              const sigma = texture3DLoad(page.extinction, ivec3(cell.add(volume.pageOffset))).x;
              depth.addAssign(sigma.mul(exit.sub(t)));
              advance();
            });
            return depth.mul(volume.cellSize);
          };
          If(dot(sun, sun).greaterThan(0.0), () => {
            sun.mulAssign(exp(depthAlong(ctx.uSunDir, SELF_SHADOW_REACH_CELLS).negate()));
          });
          // The sky light reaches the cell from every side, so it is only partly blocked by what lies above.
          // Looking up along one line alone gives each column of cells its own shade, which shows as streaks;
          // five lines fanned out over the sky spread it.
          const skyThrough = float(0.0).toVar();
          for (const [x, z] of [
            [0, 0],
            [1, 0],
            [-1, 0],
            [0, 1],
            [0, -1],
          ]) {
            const dir = normalize(vec3(x, 1.0, z));
            skyThrough.addAssign(exp(depthAlong(dir, SKY_OCCLUSION_REACH_CELLS).negate()));
          }
          ambient.mulAssign(mix(float(SKY_OCCLUSION_FLOOR), float(1.0), skyThrough.div(5.0)));
        });
        radiance.assign(volume.albedo.mul(ambient.add(sun)));
      });
    });

    textureStore(page.lighting, uvec3(texel), vec4(min(radiance, vec3(60000.0)), 1.0));
  });
}

function quadMaterial(): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
  return mat;
}

/**
 * The depth guide the volumes are marched against, one texel per accumulation pixel. At half resolution each
 * texel stands for a 2x2 block of the frame and takes the one of the four pixels with the nearest opaque
 * surface, writing that distance and the pixel's glass distance.
 */
export function createVolumeGuideQuad(ctx: LumenPassContext, shared: VolumeShared): QuadMesh {
  const [, reflection, transmittance] = ctx.sceneLayersTarget.textures;
  const mat = quadMaterial();
  mat.fragmentNode = Fn(() => {
    // Pixel coordinates are kept in floats and clamped there; whole numbers are exact
    const base = floor(screenCoordinate.xy).mul(shared.uAccumScale).toVar();
    const maxPix = ctx.uScreenSize.sub(1.0).toVar();
    const best = min(base, maxPix).toVar();
    const bestOpaque = textureLoad(transmittance, ivec2(best)).w.toVar();
    If(shared.uAccumScale.greaterThan(1.5), () => {
      for (const [dx, dy] of [
        [1, 0],
        [0, 1],
        [1, 1],
      ]) {
        const pix = min(base.add(vec2(dx, dy)), maxPix).toVar();
        const opaque = textureLoad(transmittance, ivec2(pix)).w;
        If(opaque.lessThan(bestOpaque), () => {
          bestOpaque.assign(opaque);
          best.assign(pix);
        });
      }
    });
    return vec4(bestOpaque, textureLoad(reflection, ivec2(best)).w, 0.0, 1.0);
  })();
  return new QuadMesh(mat);
}

/**
 * Material of a volume's bounding box, drawn back faces only so the box still covers the screen with the camera
 * inside it. Each pixel walks its view ray through the cells from where it enters the box to where it leaves
 * or meets the opaque scene, one cell at a time, adding up what the cells send and what they let through.
 * The walk is split where the ray meets the nearest glass: `front` gets the part before it, `back` the rest.
 * Both are premultiplied radiance with the transmittance left in alpha, and the blending lays each box over
 * what is already there, so boxes must be drawn far to near.
 */
export function createVolumeRaymarchMaterial(
  ctx: LumenPassContext,
  shared: VolumeShared,
  page: VolumePage,
): MeshBasicNodeMaterial {
  const frontOut = property('vec4', 'volumeFrontOut');
  const backOut = property('vec4', 'volumeBackOut');

  const mat = new MeshBasicNodeMaterial();
  mat.side = BackSide;
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.blending = CustomBlending;
  mat.blendSrc = OneFactor;
  mat.blendDst = SrcAlphaFactor;
  mat.blendSrcAlpha = ZeroFactor;
  mat.blendDstAlpha = SrcAlphaFactor;

  mat.colorNode = Fn(() => {
    const index = floor(attribute('aVolumeIndex', 'float').add(0.5)).toUint().toVar();
    const volume = readVolume(shared, index);

    const ndcX = screenCoordinate.x.div(shared.uAccumSize.x).mul(2.0).sub(1.0);
    const ndcY = float(1.0).sub(screenCoordinate.y.div(shared.uAccumSize.y).mul(2.0));
    const dir = normalize(
      ctx.uCamForward
        .add(ctx.uCamRight.mul(ndcX.mul(ctx.uAspect).mul(ctx.uTanHalfFov)))
        .add(ctx.uCamUp.mul(ndcY.mul(ctx.uTanHalfFov))),
    ).toVar();
    const safeAxis = (d: Node<'float'>) =>
      select(abs(d).lessThan(1e-5), select(d.greaterThanEqual(0.0), float(1e-5), float(-1e-5)), d);
    const safeDir = vec3(safeAxis(dir.x), safeAxis(dir.y), safeAxis(dir.z)).toVar();
    const invDir = vec3(1.0).div(safeDir).toVar();

    const depths = textureLoad(shared.guide, ivec2(screenCoordinate.xy));
    const opaqueDist = depths.x.toVar();
    const glassDist = depths.y.toVar();
    // Glass behind the opaque surface is not in front of anything the ray reaches
    const splitDist = select(
      glassDist.greaterThan(0.0).and(glassDist.lessThan(opaqueDist)),
      glassDist,
      float(1e9),
    ).toVar();

    // Cell space: the box spans 0..dims and the part of it that may hold smoke lo..hi; the ray is origin +
    // direction * meters
    const cellSize = volume.cellSize.toVar();
    const lo = volume.drawLo.toVar();
    const hi = volume.drawHi.toVar();
    const origin = ctx.uCameraPos.div(cellSize).sub(volume.originCell).toVar();
    const dirCells = safeDir.div(cellSize).toVar();
    const invDirCells = invDir.mul(cellSize).toVar();
    const t0 = lo.sub(origin).mul(invDirCells);
    const t1 = hi.sub(origin).mul(invDirCells);
    const tNear = min(t0, t1);
    const tFar = max(t0, t1);
    const tStart = max(max(max(tNear.x, tNear.y), tNear.z), float(0.0)).toVar();
    const tEnd = min(min(min(tFar.x, tFar.y), tFar.z), opaqueDist).toVar();

    const frontColor = vec3(0.0).toVar();
    const frontThrough = float(1.0).toVar();
    const backColor = vec3(0.0).toVar();
    const backThrough = float(1.0).toVar();

    If(tStart.lessThan(tEnd), () => {
      const t = tStart.toVar();
      const start = origin.add(dirCells.mul(t.add(cellSize.mul(1e-3))));
      const cell = clamp(floor(start), lo, hi.sub(1.0)).toVar();
      const stepSign = vec3(
        select(safeDir.x.greaterThan(0.0), float(1.0), float(-1.0)),
        select(safeDir.y.greaterThan(0.0), float(1.0), float(-1.0)),
        select(safeDir.z.greaterThan(0.0), float(1.0), float(-1.0)),
      ).toVar();
      const tDelta = abs(invDirCells).toVar();
      // Meters along the ray at which it leaves the current cell through each axis
      const tMax = cell
        .add(max(stepSign, vec3(0.0)))
        .sub(origin)
        .mul(invDirCells)
        .toVar();

      Loop(page.maxRaySteps, () => {
        If(
          t
            .greaterThanEqual(tEnd)
            .or(cell.x.lessThan(lo.x))
            .or(cell.y.lessThan(lo.y))
            .or(cell.z.lessThan(lo.z))
            .or(cell.x.greaterThanEqual(hi.x))
            .or(cell.y.greaterThanEqual(hi.y))
            .or(cell.z.greaterThanEqual(hi.z)),
          () => {
            Break();
          },
        );
        const tExit = min(min(tMax.x, tMax.y), min(tMax.z, tEnd)).toVar();
        const texel = ivec3(cell.add(volume.pageOffset)).toVar();
        const sigma = texture3DLoad(page.extinction, texel).x.toVar();
        If(sigma.greaterThan(0.0), () => {
          const radiance = texture3DLoad(page.lighting, texel).xyz.toVar();
          const frontLength = max(min(tExit, splitDist).sub(t), float(0.0));
          const backLength = max(tExit.sub(max(t, splitDist)), float(0.0));
          If(frontLength.greaterThan(0.0), () => {
            const through = exp(sigma.mul(frontLength).negate());
            frontColor.addAssign(radiance.mul(frontThrough.mul(float(1.0).sub(through))));
            frontThrough.mulAssign(through);
          });
          If(backLength.greaterThan(0.0), () => {
            const through = exp(sigma.mul(backLength).negate());
            backColor.addAssign(radiance.mul(backThrough.mul(float(1.0).sub(through))));
            backThrough.mulAssign(through);
          });
        });
        // Nothing further shows through: the part in front is opaque, or the ray is past the glass and the
        // part behind is
        If(
          frontThrough
            .lessThan(MIN_TRANSMITTANCE)
            .or(tExit.greaterThanEqual(splitDist).and(backThrough.lessThan(MIN_TRANSMITTANCE))),
          () => {
            Break();
          },
        );

        If(tMax.x.lessThan(tMax.y).and(tMax.x.lessThan(tMax.z)), () => {
          t.assign(tMax.x);
          tMax.x.addAssign(tDelta.x);
          cell.x.addAssign(stepSign.x);
        })
          .ElseIf(tMax.y.lessThan(tMax.z), () => {
            t.assign(tMax.y);
            tMax.y.addAssign(tDelta.y);
            cell.y.addAssign(stepSign.y);
          })
          .Else(() => {
            t.assign(tMax.z);
            tMax.z.addAssign(tDelta.z);
            cell.z.addAssign(stepSign.z);
          });
      });
    });

    frontOut.assign(vec4(frontColor, frontThrough));
    backOut.assign(vec4(backColor, backThrough));
    return vec4(0.0);
  })();
  mat.mrtNode = mrt({ front: frontOut, back: backOut });
  return mat;
}

/**
 * Lays the accumulated volumes over the composite's frame and writes the result into the HDR frame:
 *
 *   front + frontThrough * (R + G * back + backThrough * (frame - R))
 *
 * where R is the reflection of the nearest glass and G what that glass lets through, so volumes behind a
 * window dim what is seen through it but not the reflection on it, and are tinted by that window alone.
 *
 * At half resolution each pixel takes, of the four samples around it, the one whose glass matches its own and
 * whose opaque distance is nearest its own.
 */
export function createVolumeResolveQuad(
  ctx: LumenPassContext,
  shared: VolumeShared,
  accum: readonly Texture[],
): QuadMesh {
  const [frame, reflection, transmittance] = ctx.sceneLayersTarget.textures;
  const [frontTex, backTex] = accum;
  const mat = quadMaterial();
  mat.fragmentNode = Fn(() => {
    const pix = ivec2(screenCoordinate.xy).toVar();
    const scene = textureLoad(frame, pix).xyz;
    const glass = textureLoad(reflection, pix).toVar();
    const through = textureLoad(transmittance, pix).toVar();

    const sample = pix.toVar();
    If(shared.uAccumScale.greaterThan(1.5), () => {
      const half = screenCoordinate.xy.mul(0.5).sub(0.5);
      const base = floor(half).toVar();
      const maxPix = shared.uAccumSize.sub(1.0).toVar();
      const underGlass = select(glass.w.greaterThan(0.0), float(1.0), float(0.0)).toVar();
      const bestScore = float(1e20).toVar();
      for (const [dx, dy] of [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
      ]) {
        const at = ivec2(clamp(base.add(vec2(dx, dy)), vec2(0.0), maxPix)).toVar();
        const depths = textureLoad(shared.guide, at);
        const sampleGlass = select(depths.y.greaterThan(0.0), float(1.0), float(0.0));
        const mismatch = abs(sampleGlass.sub(underGlass)).mul(1e9);
        const score = abs(depths.x.sub(through.w)).add(mismatch);
        If(score.lessThan(bestScore), () => {
          bestScore.assign(score);
          sample.assign(at);
        });
      }
    });
    const front = textureLoad(frontTex, sample).toVar();
    const back = textureLoad(backTex, sample).toVar();
    const behindGlass = through.xyz.mul(back.xyz).add(scene.sub(glass.xyz).mul(back.w));
    const color = front.xyz.add(glass.xyz.add(behindGlass).mul(front.w));
    return vec4(max(color, vec3(0.0)), 1.0);
  })();
  return new QuadMesh(mat);
}
