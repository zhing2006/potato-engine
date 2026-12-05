import {
  abs,
  atan,
  attribute,
  Break,
  clamp,
  cos,
  cross,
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
  pow,
  property,
  screenCoordinate,
  select,
  sin,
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
import { cloudSunShadow } from '../gi/lumen-cloud-shadow.ts';
import { createGpuRayHelpers } from '../gi/lumen-ray-trace.ts';
import { LUMEN_PROBE_SAMPLE_CONFIG, type LumenPassContext } from '../gi/lumen-types.ts';
import { createVoxelSamplingHelpers } from '../gi/lumen-voxel-sampling.ts';
import { CONNECTIVITY_UNITS_PER_CELL, CONNECTIVITY_UNREACHED } from './connectivity.ts';
import { CONNECTIVITY_TICKS_PER_SECOND } from './connectivity-field.ts';
import { GROWTH_PAGE_SLOTS_X, GROWTH_SLOT_CELLS, GROWTH_SLOT_DIMS } from './volume-atlas.ts';

/** vec4s per volume in the parameter buffer (layout in `readVolume`). */
export const VOLUME_PARAM_VEC4S = 14;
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
const VOLUME_SUN_SCATTER = 0.55;
/** Cells a cell looks through its own volume toward the Sun for what shades it. */
const SELF_SHADOW_REACH_CELLS = 32;
/** Optical depth past which a line toward the light lets under 1% through; it is not walked any further. */
const OPAQUE_OPTICAL_DEPTH = 4.6;
/** Scales a sum of value noise octaves to a standard deviation of about 0.5. */
const NOISE_SPREAD = 1.45;
/** Cells a cell looks up through its own volume, along each of five lines, to see how much sky light it keeps. */
const SKY_OCCLUSION_REACH_CELLS = 10;
/** Share of the ambient light a cell keeps however much of its volume lies above it. */
const SKY_OCCLUSION_FLOOR = 0.3;
/** How far a cell looks for something between it and the Sun, in meters and in voxel steps. */
const SUN_RAY_METERS = 48;
const SUN_RAY_STEPS = 128;
/** Transmittance below which a view ray has nothing more to gain. */
const MIN_TRANSMITTANCE = 0.01;

/** The pair of 3D textures and brick occupancy bitmap a set of volumes lives in. */
export interface VolumePage {
  /** Extinction coefficient per cell, per meter (r32float). */
  extinction: Storage3DTexture;
  /** Radiance each cell sends toward the eye (rgba16float; alpha = 1 for live air cells, 0 for walls/pad). */
  lighting: Storage3DTexture;
  /** Most cells a view ray crosses in a volume of this page. */
  maxRaySteps: number;
  /** Dimensions of this page in 8x8x8 bricks. */
  brickDims: readonly [number, number, number];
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
  const v13 = at(13);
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
    colorSteps: v9.w,
    growthFront: v10.x,
    growthSoftness: v10.y,
    age: v10.z,
    fadeInSeconds: v10.w,
    /** The part of the box that may hold smoke, in its cells: all that is drawn. */
    drawLo: v11.xyz,
    noiseWarp: v11.w,
    drawHi: v12.xyz,
    densityFloor: v12.w,
    shapeWarp: v13.x,
    shapeWarpScale: v13.y,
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
 * - `sphere` (0): radius `extent.x`.
 * - `cylinder` (1) / `cone` (2): stands on `center` along `up`, `extent.y` tall, radius `extent.x..extent.z`.
 * - `ring` (3): torus in plane perpendicular to `up`, major radius `extent.x`, radial tube half-width `extent.y`,
 *   vertical half-height `extent.z`.
 * - `plume` (4): mushroom column joining a vertical stem (`extent.y` tall) and an oblate cap of horizontal
 *   radius `extent.x` and vertical half-height `extent.z` via smooth union.
 * - `flame` (5): grounded teardrop crown ringed by leaping azimuthal flame tongues.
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
  const perp = rel.sub(volume.shapeUp.mul(along)).toVar();
  const radial = length(perp).toVar();
  const hFrac = clamp(along.div(height), float(0.0), float(1.0));
  const radius = mix(volume.shapeExtent.x, volume.shapeExtent.z, hFrac);
  const column = min(edge(radius.sub(radial)), min(edge(along), edge(height.sub(along))));

  const tubeR = max(volume.shapeExtent.y, float(1e-4));
  const tubeH = max(volume.shapeExtent.z, float(1e-4));
  const ringDx = abs(radial.sub(volume.shapeExtent.x)).div(tubeR);
  const ringDy = abs(along).div(tubeH);
  const ringDist = sqrt(ringDx.mul(ringDx).add(ringDy.mul(ringDy)));
  const ring = edge(float(1.0).sub(ringDist).mul(min(tubeR, tubeH)));

  // Plume / mushroom SDF: smooth union of flared stem and wide oblate cap sitting at `along = height`
  const capR = max(volume.shapeExtent.x, float(1e-4));
  const capH = max(volume.shapeExtent.z, float(1e-4));
  const stemR = mix(capR.mul(0.5), capR.mul(0.32), hFrac);
  const dStem = max(radial.sub(stemR), max(along.negate(), along.sub(height)));
  const capDx = radial.div(capR);
  const capDy = along.sub(height).div(capH);
  const dCap = sqrt(capDx.mul(capDx).add(capDy.mul(capDy)))
    .sub(1.0)
    .mul(min(capR, capH));
  const k = max(capR.mul(0.38), float(1e-4));
  const hMix = clamp(float(0.5).add(dStem.sub(dCap).mul(0.5).div(k)), float(0.0), float(1.0));
  const dPlume = mix(dStem, dCap, hMix).sub(k.mul(hMix).mul(float(1.0).sub(hMix)));
  const plume = edge(dPlume.negate());

  // Flame crown SDF: grounded teardrop belly ringed by sculpted, leaping azimuthal tongues
  const helper = select(
    abs(volume.shapeUp.y).lessThan(0.9),
    vec3(0.0, 1.0, 0.0),
    vec3(1.0, 0.0, 0.0),
  );
  const tangentX = normalize(cross(helper, volume.shapeUp)).toVar();
  const tangentZ = cross(volume.shapeUp, tangentX).toVar();
  const ang = atan(dot(perp, tangentZ), dot(perp, tangentX)).toVar();
  const phase = volume.noiseOffset.y.mul(-1.45).add(volume.seed.mul(0.017)).toVar();
  const waveA = sin(ang.mul(3.0).add(phase.mul(0.85)));
  const waveB = cos(ang.mul(5.0).sub(phase.mul(1.3)).add(1.1));
  const tongueWave = waveA.mul(0.58).add(waveB.mul(0.42)).toVar();
  const leapGust = max(float(0.0), sin(ang.mul(2.0).add(phase.mul(1.75))).sub(0.32)).mul(0.5);
  const baseR = max(volume.shapeExtent.x, float(1e-4));
  const rOuter = clamp(radial.div(baseR), float(0.0), float(1.0));
  const perimScale = clamp(
    float(0.72).add(tongueWave.mul(0.32)).add(leapGust),
    float(0.38),
    float(1.24),
  );
  const localHeight = height
    .mul(mix(float(0.96).add(leapGust.mul(0.42)), perimScale, rOuter.mul(0.9)))
    .toVar();
  const flameH = clamp(along.div(max(localHeight, float(1e-4))), float(0.0), float(1.0)).toVar();
  // Smooth teardrop silhouette: fuller lower-mid belly tapering cleanly without a sudden shelf,
  // with subtle azimuthal flutes that separate neighboring tongues as they climb.
  const belly = mix(float(0.8), float(1.0), clamp(flameH.mul(4.5), float(0.0), float(1.0)));
  const taper = pow(max(float(1.0).sub(flameH), float(0.0)), float(0.7));
  const flute = float(1.0).add(
    tongueWave.mul(0.22).mul(clamp(flameH.mul(2.4), float(0.0), float(1.0))),
  );
  const flameR = mix(volume.shapeExtent.z, baseR.mul(belly).mul(flute), taper);
  const flameBaseCut = edge(along.mul(3.5).add(softness.mul(0.22)));
  const flameTopCut = edge(localHeight.sub(along));
  const flame = min(edge(flameR.sub(radial)), min(flameBaseCut, flameTopCut));

  const ringOrCol = select(volume.shapeType.greaterThan(2.5), ring, column);
  const plumeOrBelow = select(volume.shapeType.greaterThan(3.5), plume, ringOrCol);
  const flameOrBelow = select(volume.shapeType.greaterThan(4.5), flame, plumeOrBelow);
  return select(volume.shapeType.lessThan(0.5), sphere, flameOrBelow);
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
 * shape, optional domain-warped fractal noise, and density floor. Cells inside a solid voxel of the static
 * world hold nothing.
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
          const scale = volume.densityScale.toVar();
          if (growth) scale.mulAssign(growthFactor(growth, volume, item.cell));
          If(scale.greaterThan(0.0), () => {
            const seedU = volume.seed.toUint().toVar();
            const shapePos = position.toVar();
            // Spatial SDF displacement BEFORE `shapeDensity`: pushes organic lobes & flame tongues outward
            // so silhouettes break free of rigid spheres, cylinders and pyramid cones.
            If(volume.shapeWarp.greaterThan(1e-4), () => {
              const spFreq = volume.noiseFrequency.mul(max(volume.shapeWarpScale, float(0.1)));
              const sp = position.add(volume.noiseOffset).mul(spFreq).toVar();
              const oct = (p: Node<'vec3'>, salt: number) =>
                valueNoise(p, seedU.add(uint(salt)))
                  .mul(2.0)
                  .sub(1.0)
                  .mul(0.7)
                  .add(
                    valueNoise(p.mul(2.03).add(vec3(5.2, 9.7, 3.4)), seedU.add(uint(salt + 101)))
                      .mul(2.0)
                      .sub(1.0)
                      .mul(0.3),
                  );
              const disp = vec3(
                oct(sp, 71),
                oct(sp.add(vec3(17.3, 6.1, 11.9)), 83),
                oct(sp.add(vec3(4.9, 19.1, 7.3)), 97),
              ).toVar();
              // Pointed cones and flame crowns stay anchored at the fuel base while whipping wider toward the tips
              const isFlame = volume.shapeType.greaterThan(4.5);
              const isPointedCone = volume.shapeType
                .greaterThan(1.5)
                .and(volume.shapeType.lessThan(2.5))
                .and(volume.shapeExtent.z.lessThan(volume.shapeExtent.x.mul(0.35)));
              If(isPointedCone.or(isFlame), () => {
                const h = clamp(
                  dot(position.sub(volume.shapeCenter), volume.shapeUp).div(
                    max(volume.shapeExtent.y, float(1e-4)),
                  ),
                  float(0.0),
                  float(1.0),
                );
                const alongComp = volume.shapeUp.mul(dot(disp, volume.shapeUp));
                const lateralComp = disp.sub(alongComp);
                const lateralBoost = select(
                  isFlame,
                  mix(float(0.2), float(1.55), pow(h, float(0.85))),
                  mix(float(0.28), float(1.35), h),
                );
                const verticalBoost = select(
                  isFlame,
                  mix(float(0.16), float(1.05), h),
                  mix(float(0.2), float(0.85), h),
                );
                disp.assign(lateralComp.mul(lateralBoost).add(alongComp.mul(verticalBoost)));
              });
              shapePos.addAssign(disp.mul(volume.shapeWarp));
            });
            // Gentle quadratic draft sway for flame crowns: anchored at base, whipping smoothly at tips
            If(volume.shapeType.greaterThan(4.5), () => {
              const h = clamp(
                dot(position.sub(volume.shapeCenter), volume.shapeUp).div(
                  max(volume.shapeExtent.y, float(1e-4)),
                ),
                float(0.0),
                float(1.15),
              );
              const swayTime = volume.noiseOffset.y.mul(-0.35).add(volume.seed.mul(0.031));
              const swayX = valueNoise(vec3(swayTime, float(1.7), float(0.3)), seedU.add(uint(131)))
                .mul(2.0)
                .sub(1.0);
              const swayZ = valueNoise(vec3(swayTime, float(5.3), float(2.9)), seedU.add(uint(149)))
                .mul(2.0)
                .sub(1.0);
              const swayAmt = volume.shapeExtent.x.mul(0.4).mul(h).mul(h);
              shapePos.addAssign(vec3(swayX, float(0.0), swayZ).mul(swayAmt));
            });
            const shape = shapeDensity(shapePos, volume).toVar();
            If(shape.greaterThan(0.0), () => {
              const samplePos = position.add(volume.noiseOffset).toVar();
              If(volume.noiseWarp.greaterThan(1e-4), () => {
                const wp = samplePos.mul(volume.noiseFrequency.mul(0.55));
                const wx = valueNoise(wp, seedU.add(uint(17)))
                  .mul(2.0)
                  .sub(1.0);
                const wy = valueNoise(wp.add(vec3(11.3, 4.7, 8.1)), seedU.add(uint(31)))
                  .mul(2.0)
                  .sub(1.0);
                const wz = valueNoise(wp.add(vec3(3.1, 13.7, 5.9)), seedU.add(uint(53)))
                  .mul(2.0)
                  .sub(1.0);
                samplePos.addAssign(vec3(wx, wy, wz).mul(volume.noiseWarp));
              });
              const noise = fractalNoise(
                samplePos.mul(volume.noiseFrequency),
                volume.noiseOctaves.toInt(),
                seedU,
              );
              const rawDensity = max(
                shape.mul(float(1.0).add(volume.noiseStrength.mul(noise))),
                0.0,
              );
              const floorVal = clamp(volume.densityFloor, float(0.0), float(0.95));
              const carved = max(
                rawDensity.sub(floorVal).div(max(float(1.0).sub(floorVal), float(1e-3))),
                0.0,
              );
              const density = select(floorVal.greaterThan(1e-4), carved, rawDensity);
              sigma.assign(density.mul(scale).mul(volume.extinction));
            });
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
 * looks its colour up by temperature (optionally quantized into discrete bands); any other is lit by the world
 * radiance cache and by the Sun, with optional self-shadowing. Alpha stores 1 for live air cells and 0 for
 * padded/solid cells so raymarch lighting interpolation never bleeds black out of walls.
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

    const voxel = floor(volume.originCell.add(cellF).div(volume.cellsPerVoxel));
    const live = cellF.x
      .lessThan(volume.dims.x)
      .and(cellF.y.lessThan(volume.dims.y))
      .and(cellF.z.lessThan(volume.dims.z))
      .and(sampleVoxel(voxel.x.toInt(), voxel.y.toInt(), voxel.z.toInt()).equal(uint(0)))
      .toVar();

    If(live, () => {
      const hasGlow = volume.gradientRow.greaterThanEqual(0.0);
      const hasAlbedo = dot(volume.albedo, volume.albedo).greaterThan(1e-5);
      // Emissive contribution (fire, flash, or hot core of a hybrid fire-to-smoke cloud)
      If(hasGlow, () => {
        const sigma = texture3DLoad(page.extinction, texel).x;
        If(sigma.greaterThan(0.0).and(volume.temperatureScale.greaterThan(1e-4)), () => {
          const rawTemp = float(0.0).toVar();
          If(volume.shapeType.greaterThan(4.5), () => {
            // Concentric core-to-rim heat field for flame crowns: compact white-hot basal heart stepping
            // cleanly through yellow, amber-gold and fiery orange to a vivid crimson rim and cool tips.
            const rel = position.sub(volume.shapeCenter).toVar();
            const hMax = max(volume.shapeExtent.y, float(1e-4));
            const along = max(dot(rel, volume.shapeUp), float(0.0));
            const radial = length(rel.sub(volume.shapeUp.mul(along)));
            const hFrac = clamp(along.div(hMax), float(0.0), float(1.2));
            const belly = mix(
              float(0.8),
              float(1.0),
              clamp(hFrac.mul(4.5), float(0.0), float(1.0)),
            );
            const taper = pow(
              max(float(1.0).sub(clamp(hFrac, float(0.0), float(1.0))), float(0.0)),
              float(0.7),
            );
            const refR = max(
              mix(volume.shapeExtent.z, volume.shapeExtent.x.mul(belly), taper),
              float(0.08),
            );
            const rFrac = clamp(radial.div(refR), float(0.0), float(1.15));
            const radialDrop = pow(rFrac, float(1.32)).mul(0.76);
            const heightCool = pow(hFrac, float(0.82)).mul(
              clamp(volume.heightFalloff.mul(hMax), float(0.42), float(1.15)),
            );
            const coreHeat = clamp(
              float(1.0).sub(radialDrop).sub(heightCool),
              float(0.0),
              float(1.0),
            );
            const densityFrac = clamp(sigma.div(volume.extinction), float(0.0), float(1.0));
            const blended = coreHeat.mul(0.8).add(densityFrac.mul(0.2));
            rawTemp.assign(clamp(blended.mul(volume.temperatureScale), float(0.0), float(1.0)));
          }).Else(() => {
            const above = max(dot(position.sub(volume.shapeCenter), volume.shapeUp), float(0.0));
            const cooling = clamp(float(1.0).sub(above.mul(volume.heightFalloff)), 0.0, 1.0);
            rawTemp.assign(
              clamp(
                sigma.div(volume.extinction).mul(cooling).mul(volume.temperatureScale),
                0.0,
                1.0,
              ),
            );
          });
          const temperature = rawTemp.toVar();
          If(volume.colorSteps.greaterThan(1.5), () => {
            const n = floor(volume.colorSteps.add(0.5));
            const band = min(n.sub(1.0), floor(rawTemp.mul(n)));
            temperature.assign(band.div(max(n.sub(1.0), float(1.0))));
          });
          const at = temperature.mul(VOLUME_GRADIENT_WIDTH - 1);
          const lower = floor(at);
          const row = volume.gradientRow.toInt();
          const cold = textureLoad(shared.gradients, ivec2(lower.toInt(), row)).xyz;
          const hot = textureLoad(
            shared.gradients,
            ivec2(min(lower.add(1.0), float(VOLUME_GRADIENT_WIDTH - 1)).toInt(), row),
          ).xyz;
          radiance.addAssign(mix(cold, hot, at.sub(lower)).mul(volume.brightness));
        });
      });
      // Scene-lit contribution (pure smoke/fog, or the cooled smoke body of a hybrid explosion plume)
      If(hasAlbedo, () => {
        const ambient = sampleProbeCache(position, vec3(0.0), LUMEN_PROBE_SAMPLE_CONFIG).toVar();
        const sun = vec3(0.0).toVar();
        const sunRay = traceVisibilityRay(
          position,
          ctx.uSunDir,
          float(SUN_RAY_METERS),
          SUN_RAY_STEPS,
        );
        If(sunRay.clear.equal(uint(1)), () => {
          sun.assign(
            ctx.uSunColor
              .mul(sunRay.transmittance)
              .mul(VOLUME_SUN_SCATTER)
              .mul(cloudSunShadow(ctx, position)),
          );
        });
        If(volume.selfShadow.mul(shared.uSelfShadow).greaterThan(0.5), () => {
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
          const skyThrough = float(0.0).toVar();
          for (const [x, z] of [
            [0, 0],
            [0.85, 0.52],
            [-0.52, 0.85],
            [-0.85, -0.52],
            [0.52, -0.85],
          ]) {
            const dir = normalize(vec3(x, 1.0, z));
            skyThrough.addAssign(exp(depthAlong(dir, SKY_OCCLUSION_REACH_CELLS).negate()));
          }
          ambient.mulAssign(mix(float(SKY_OCCLUSION_FLOOR), float(1.0), skyThrough.div(5.0)));
        });
        radiance.addAssign(volume.albedo.mul(ambient.add(sun)));
      });
    });

    const liveAlpha = select(live, float(1.0), float(0.0));
    textureStore(page.lighting, uvec3(texel), vec4(min(radiance, vec3(60000.0)), liveAlpha));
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
 * inside it. Each pixel walks its view ray through cells via DDA, skipping unoccupied 8x8x8 bricks in one
 * leap via `brickMask`. Extinction stays per-cell for crisp voxel edges; non-glowing volumes interpolate
 * lighting across live neighbour cells at the ray segment midpoint to remove self-shadow vertical striping.
 */
export function createVolumeRaymarchMaterial(
  ctx: LumenPassContext,
  shared: VolumeShared,
  page: VolumePage,
  brickMask: StorageBufferNode<'uint'>,
): MeshBasicNodeMaterial {
  const frontOut = property('vec4', 'volumeFrontOut');
  const backOut = property('vec4', 'volumeBackOut');
  const [pageBricksX, pageBricksY] = page.brickDims;
  const pageBricksXY = pageBricksX * pageBricksY;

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
    const splitDist = select(
      glassDist.greaterThan(0.0).and(glassDist.lessThan(opaqueDist)),
      glassDist,
      float(1e9),
    ).toVar();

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

    const isBrickOccupied = (localCell: Node<'vec3'>) => {
      const pageBrick = floor(localCell.add(volume.pageOffset).mul(0.125));
      const brickIdx = pageBrick.x
        .toUint()
        .add(pageBrick.y.toUint().mul(uint(pageBricksX)))
        .add(pageBrick.z.toUint().mul(uint(pageBricksXY)));
      const maskWord = brickMask.element(brickIdx.shiftRight(uint(5)));
      return maskWord.bitAnd(uint(1).shiftLeft(brickIdx.bitAnd(uint(31)))).notEqual(uint(0));
    };

    // Valid-neighbor trilinear lighting lookup at a local cell-space point, avoiding solid-wall and
    // unoccupied-brick bleed from previously owned slots or cleared bricks.
    const sampleSmoothLighting = (posLocal: Node<'vec3'>) => {
      const maxC = volume.dims.sub(1.0);
      const p = clamp(posLocal.sub(0.5), vec3(0.0), maxC).toVar();
      const b = floor(p).toVar();
      const f = p.sub(b).toVar();
      const sum = vec3(0.0).toVar();
      const weight = float(0.0).toVar();
      for (const dz of [0, 1]) {
        const wz = dz === 0 ? float(1.0).sub(f.z) : f.z;
        for (const dy of [0, 1]) {
          const wy = dy === 0 ? float(1.0).sub(f.y) : f.y;
          for (const dx of [0, 1]) {
            const wx = dx === 0 ? float(1.0).sub(f.x) : f.x;
            const c = min(b.add(vec3(dx, dy, dz)), maxC);
            const sample = texture3DLoad(page.lighting, ivec3(c.add(volume.pageOffset)));
            const valid = select(isBrickOccupied(c), sample.w, float(0.0));
            const w = wx.mul(wy).mul(wz).mul(valid);
            sum.addAssign(sample.xyz.mul(w));
            weight.addAssign(w);
          }
        }
      }
      return vec4(sum, weight);
    };

    If(tStart.lessThan(tEnd), () => {
      const t = tStart.toVar();
      const start = origin.add(dirCells.mul(t.add(cellSize.mul(1e-3))));
      const cell = clamp(floor(start), lo, hi.sub(1.0)).toVar();
      const stepSign = vec3(
        select(safeDir.x.greaterThan(0.0), float(1.0), float(-1.0)),
        select(safeDir.y.greaterThan(0.0), float(1.0), float(-1.0)),
        select(safeDir.z.greaterThan(0.0), float(1.0), float(-1.0)),
      ).toVar();
      const stepPos = max(stepSign, vec3(0.0)).toVar();
      const tDelta = abs(invDirCells).toVar();
      const tMax = cell.add(stepPos).sub(origin).mul(invDirCells).toVar();
      // Pure lit smoke/fog always uses smooth analytical integration; hybrid fire-to-smoke stays crisp while
      // burning and switches to smooth smoke shading once cooled.
      const isLitVolume = volume.gradientRow
        .lessThan(0.0)
        .or(volume.temperatureScale.lessThan(0.1));
      // Helper: evaluates smooth lighting at `distMeters` along the ray, falling back to `fallback`
      const evalSmoothAt = (distMeters: Node<'float'>, fallback: Node<'vec3'>) => {
        const pos = origin.add(dirCells.mul(distMeters));
        const s = sampleSmoothLighting(pos);
        return select(s.w.greaterThan(1e-4), s.xyz.div(max(s.w, float(1e-4))), fallback);
      };
      // Exact integral of linear radiance R0..R1 under constant extinction sigma across segment length `segLen`
      const integrateSegment = (
        r0: Node<'vec3'>,
        r1: Node<'vec3'>,
        sigmaVal: Node<'float'>,
        segLen: Node<'float'>,
        accColor: Node<'vec3'>,
        accThrough: Node<'float'>,
      ) => {
        const tau = sigmaVal.mul(segLen).toVar();
        const through = exp(tau.negate()).toVar();
        const wTotal = float(1.0).sub(through).toVar();
        const wSlope = select(
          tau.greaterThan(1e-3),
          wTotal.div(max(tau, float(1e-3))).sub(through),
          tau.mul(0.5),
        );
        const contrib = r0.mul(wTotal).add(r1.sub(r0).mul(wSlope));
        accColor.addAssign(contrib.mul(accThrough));
        accThrough.mulAssign(through);
      };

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

        // Empty-brick skip: leap across unoccupied 8x8x8 bricks without touching 3D textures
        const occupied = isBrickOccupied(cell);

        If(occupied.not(), () => {
          const brickLo = floor(cell.mul(0.125)).mul(8.0).toVar();
          const brickHi = brickLo.add(7.0);
          const brickExit = brickLo.add(stepPos.mul(8.0)).sub(origin).mul(invDirCells).toVar();
          If(brickExit.x.lessThan(brickExit.y).and(brickExit.x.lessThan(brickExit.z)), () => {
            t.assign(brickExit.x);
            cell.x.assign(
              brickLo.x.add(select(stepSign.x.greaterThan(0.0), float(8.0), float(-1.0))),
            );
            cell.y.assign(clamp(floor(origin.y.add(dirCells.y.mul(t))), brickLo.y, brickHi.y));
            cell.z.assign(clamp(floor(origin.z.add(dirCells.z.mul(t))), brickLo.z, brickHi.z));
          })
            .ElseIf(brickExit.y.lessThan(brickExit.z), () => {
              t.assign(brickExit.y);
              cell.y.assign(
                brickLo.y.add(select(stepSign.y.greaterThan(0.0), float(8.0), float(-1.0))),
              );
              cell.x.assign(clamp(floor(origin.x.add(dirCells.x.mul(t))), brickLo.x, brickHi.x));
              cell.z.assign(clamp(floor(origin.z.add(dirCells.z.mul(t))), brickLo.z, brickHi.z));
            })
            .Else(() => {
              t.assign(brickExit.z);
              cell.z.assign(
                brickLo.z.add(select(stepSign.z.greaterThan(0.0), float(8.0), float(-1.0))),
              );
              cell.x.assign(clamp(floor(origin.x.add(dirCells.x.mul(t))), brickLo.x, brickHi.x));
              cell.y.assign(clamp(floor(origin.y.add(dirCells.y.mul(t))), brickLo.y, brickHi.y));
            });
          tMax.assign(cell.add(stepPos).sub(origin).mul(invDirCells));
        }).Else(() => {
          const tExit = min(min(tMax.x, tMax.y), min(tMax.z, tEnd)).toVar();
          const texel = ivec3(cell.add(volume.pageOffset)).toVar();
          const sigma = texture3DLoad(page.extinction, texel).x.toVar();
          If(sigma.greaterThan(0.0), () => {
            const cellRadiance = texture3DLoad(page.lighting, texel).xyz.toVar();
            const radStart = cellRadiance.toVar();
            const radEnd = cellRadiance.toVar();
            If(isLitVolume, () => {
              radStart.assign(evalSmoothAt(t, cellRadiance));
              radEnd.assign(evalSmoothAt(tExit, cellRadiance));
            });
            const segLen = max(tExit.sub(t), float(1e-6));
            const frontEnd = min(tExit, splitDist);
            const frontLength = max(frontEnd.sub(t), float(0.0));
            const backStart = max(t, splitDist);
            const backLength = max(tExit.sub(backStart), float(0.0));
            If(frontLength.greaterThan(0.0), () => {
              const fracEnd = frontEnd.sub(t).div(segLen);
              const rEnd = mix(radStart, radEnd, fracEnd);
              integrateSegment(radStart, rEnd, sigma, frontLength, frontColor, frontThrough);
            });
            If(backLength.greaterThan(0.0), () => {
              const fracStart = backStart.sub(t).div(segLen);
              const rStart = mix(radStart, radEnd, fracStart);
              integrateSegment(rStart, radEnd, sigma, backLength, backColor, backThrough);
            });
          });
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
