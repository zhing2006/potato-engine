import { VOXEL_SIZE_METERS } from '@potato-engine/core';
import {
  abs,
  clamp,
  dot,
  exp2,
  float,
  floor,
  fract,
  int,
  ivec2,
  max,
  min,
  normalize,
  select,
  sin,
  textureLoad,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  type ComputeNode,
  type Node,
  type RenderTarget,
  type StorageBufferNode,
  type StorageTexture,
  type Texture,
  Vector2,
  Vector3,
  Vector4,
  type WebGPURenderer,
} from 'three/webgpu';
import type { AtmosphereSky } from '../sky/atmosphere-sky.ts';
import { solveToneCurveToe } from '../sky/tone-curve.ts';
import type { GpuVoxelBufferSync } from './gpu-voxel-buffer.ts';
import type { WorldCacheGridSpec } from './world-cache-grid.ts';

/**
 * What the composite shows instead of the lit frame: the indirect reflection alone (tone mapped), the weight
 * the reflection is multiplied by (the environment BRDF), or the surface roughness.
 */
export type ReflectionDebugView = 'off' | 'reflection' | 'reflectionWeight' | 'roughness';

export const REFLECTION_DEBUG_VIEW_INDEX: Record<ReflectionDebugView, number> = {
  off: 0,
  reflection: 1,
  reflectionWeight: 2,
  roughness: 3,
};

export interface ScanPulseState {
  active: boolean;
  /** World-space pulse origin in meters. */
  origin: readonly [number, number, number];
  /** Current expanding spherical wavefront radius in meters. */
  radiusMeters: number;
  /** Width of the glowing voxel-grid trail behind the wavefront in meters (default 2.4). */
  bandWidthMeters?: number;
  /** Linear HDR RGB color of the scan pulse (default warm gold [2.8, 1.85, 0.35]). */
  color?: readonly [number, number, number];
  /** World-space fine grid spacing in meters (default 0.1). */
  gridScaleMeters?: number;
}

export interface LumenGiOptions {
  /** World-Space Radiance Cache cell spacing in meters (default 1.0m). */
  worldProbeCellMeters?: number;
  /** World-Space Radiance Cache grid dimensions (default [48, 24, 48]). */
  worldProbeDims?: readonly [number, number, number];
  /** World-Space Radiance Cache origin in meters (default [0, 0, 0]). */
  worldProbeOriginMeters?: readonly [number, number, number];
  /**
   * Balances GI temporal convergence and spatial denoising smoothness against responsiveness and GPU cost.
   * Range 0..1 (0 = fastest response / lightest filter, 0.5 = balanced default, 1 = smoothest dim-room GI).
   */
  giSmoothness?: number;
  /**
   * Whether glossy finishes (between mirror-like and rough) trace rays drawn from their GGX lobe, filtered and
   * accumulated over time (default true). Off, only mirror-like finishes are traced and glossy ones reflect what
   * rough ones do.
   */
  glossyReflections?: boolean;
  /**
   * Whether textured meshes darken the ambient light around them and in their own crevices (default true; see
   * `lumen-mesh-ao-passes.ts`). Off, a mesh receives light but occludes none.
   */
  meshOcclusion?: boolean;
  /**
   * Whether textured meshes cast sun shadows, onto the voxels and onto each other (default true; see
   * `lumen-mesh-shadow.ts`). Off, the sun reaches through every mesh.
   */
  meshShadows?: boolean;
}

/** The options a pipeline can switch while it runs (see `LumenGiPipeline.setRuntimeOptions`). */
export type LumenGiRuntimeOptions = Pick<
  LumenGiOptions,
  'giSmoothness' | 'glossyReflections' | 'meshOcclusion' | 'meshShadows'
>;

// 1D 3x3 Ā-Trous wavelet weights: [1/4, 1/2, 1/4]
export const ATROUS_KERNEL_1D = [0.25, 0.5, 0.25] as const;

export interface ProbeCacheSampleConfig {
  sampleOffsetMeters: number;
  rayOriginOffsetMeters: number;
  frontBias: number;
}

export const LUMEN_PROBE_SAMPLE_CONFIG: ProbeCacheSampleConfig = {
  sampleOffsetMeters: 0.22,
  rayOriginOffsetMeters: 0.02,
  frontBias: 0.2,
};

/** Finishes smoother than this get a traced reflection ray; rougher ones reflect the diffuse irradiance. */
export const REFLECTION_TRACE_MAX_ROUGHNESS = 0.45;
/** Finishes smoother than this mirror the Sun's disc itself instead of showing an analytic highlight. */
export const MIRROR_MAX_ROUGHNESS = 0.08;
/** Roughness from which a glossy reflection fades from its traced rays to what a rough finish reflects. */
export const GLOSSY_FADE_START_ROUGHNESS = 0.35;
/** Most luminance one glossy ray may bring back; mirror rays are not capped. */
export const GLOSSY_RAY_LUMINANCE_MAX = 16;
/**
 * Ray length written for a glossy pixel with no ray of its own this frame (as its negative, like any glossy ray
 * length): glossy rays are traced for one pixel of each 2x2 block per frame. Anything beyond the threshold is
 * pending; real ray lengths end at `REFLECTION_SKY_DISTANCE`.
 */
export const GLOSSY_PENDING_DISTANCE = 4000;
export const GLOSSY_PENDING_THRESHOLD = 2000;
/** The pixel of each 2x2 block that gets the block's glossy ray, frame after frame. */
export const GLOSSY_BLOCK_OFFSETS = [
  [0, 0],
  [1, 1],
  [1, 0],
  [0, 1],
] as const;
export const GLOSSY_FILTER_TAPS = 8;
/** Radius of the spatial filter relative to the angle the lobe opens by (about its roughness squared). */
export const GLOSSY_FILTER_LOBE_SCALE = 1.0;
export const GLOSSY_FILTER_MAX_RADIUS_PX = 24;
/** Frames of history a stochastic glossy reflection accumulates at most. */
export const GLOSSY_HISTORY_MAX_FRAMES = 64;
/** Frames the short history follows, which the long one is held to while the reflection changes. */
export const GLOSSY_FAST_HISTORY_FRAMES = 4;
/**
 * How far, in standard deviations of the short history, the long history may stray from it: while the
 * reflection moves on screen (`GLOSSY_ANTI_LAG_MOTION_PX` and more) and while it holds still. Still, there is
 * no reprojection to trail behind and the samples of a glossy finish seen edge-on spread too unevenly for a
 * tight bound: it would keep cutting the history short.
 */
export const GLOSSY_ANTI_LAG_SIGMAS = 3;
export const GLOSSY_ANTI_LAG_SIGMAS_STILL = 8;
export const GLOSSY_ANTI_LAG_MOTION_PX = 2;
/** Frames the variance of what one frame brings in is measured over. */
export const GLOSSY_VARIANCE_FRAMES = 16;
/** How far above the short history, in standard deviations, a frame's value may go into the histories. */
export const GLOSSY_FIREFLY_SIGMAS = 4;
/** Taps of the blur after the accumulation, and its radius relative to the spatial filter's. */
export const GLOSSY_POST_BLUR_TAPS = 8;
export const GLOSSY_POST_BLUR_RADIUS_SCALE = 0.5;
/** History length up to which the post-accumulation blur keeps its full radius; it shrinks beyond. */
export const GLOSSY_POST_BLUR_FULL_FRAMES = 16;
/** Frames of history kept while voxels change or bodies move, so what they no longer reflect is gone at once. */
export const GLOSSY_HISTORY_EDIT_FRAMES = 4;
/** How far a reflection ray is traced, in metres. */
export const REFLECTION_RAY_RANGE = 64;
/** Distance recorded for a reflection ray that escaped to the sky, in metres. */
export const REFLECTION_SKY_DISTANCE = 1000;
/** Reflectance at normal incidence of non-metals (glass, stone, paint). */
export const DIELECTRIC_F0 = 0.04;
/** Time between exposure meter readings; the eye's adaptation is far slower than this. */
export const EXPOSURE_METER_INTERVAL_MS = 50;
/** Shadow toe of the tone curve: at most this many stops on screen per stop of scene darkening. */
export const TONE_CURVE_TOE = solveToneCurveToe(1.2);

export function pow5(x: Node<'float'>): Node<'float'> {
  const x2 = x.mul(x);
  return x2.mul(x2).mul(x);
}

export function pow16(x: Node<'float'>): Node<'float'> {
  const x2 = x.mul(x);
  const x4 = x2.mul(x2);
  const x8 = x4.mul(x4);
  return x8.mul(x8);
}

export function pow24(x: Node<'float'>): Node<'float'> {
  const x2 = x.mul(x);
  const x4 = x2.mul(x2);
  const x8 = x4.mul(x4);
  return x8.mul(x8).mul(x8);
}

/** Lattice steps per axis of the octahedral normal in the glossy history; an even count keeps axes exact. */
const GLOSSY_NORMAL_STEPS = 44;

/**
 * The glossy history's surface flag with the pixel's normal folded in: 1 + the normal's octahedral encoding on a
 * 45 x 45 lattice (about 5.5 degrees apart at most), 0 off a glossy pixel. Half precision holds every integer up to 2048
 * exactly, so the flag test (`> 0.5`) still works and the normal needs no texture of its own.
 */
export function encodeGlossyNormal(n: Node<'vec3'>): Node<'float'> {
  const p = n.xy.div(abs(n.x).add(abs(n.y)).add(abs(n.z))).toVar();
  const folded = select(
    n.z.lessThan(0.0),
    vec2(
      float(1.0)
        .sub(abs(p.y))
        .mul(select(p.x.greaterThanEqual(0.0), float(1.0), float(-1.0))),
      float(1.0)
        .sub(abs(p.x))
        .mul(select(p.y.greaterThanEqual(0.0), float(1.0), float(-1.0))),
    ),
    p,
  );
  const q = floor(folded.mul(0.5).add(0.5).mul(GLOSSY_NORMAL_STEPS).add(0.5));
  return q.x.add(q.y.mul(GLOSSY_NORMAL_STEPS + 1)).add(1.0);
}

/** The normal `encodeGlossyNormal` folded into a glossy history flag. */
export function decodeGlossyNormal(flag: Node<'float'>): Node<'vec3'> {
  const code = flag.sub(1.0);
  // Offset by half a step: a division of two integers may land just below the exact quotient
  const qy = floor(code.add(0.5).div(GLOSSY_NORMAL_STEPS + 1));
  const qx = code.sub(qy.mul(GLOSSY_NORMAL_STEPS + 1));
  const f = vec2(qx, qy)
    .mul(2 / GLOSSY_NORMAL_STEPS)
    .sub(1.0);
  const z = float(1.0).sub(abs(f.x)).sub(abs(f.y));
  const t = max(z.negate(), float(0.0));
  return normalize(
    vec3(
      f.x.add(select(f.x.greaterThanEqual(0.0), t.negate(), t)),
      f.y.add(select(f.y.greaterThanEqual(0.0), t.negate(), t)),
      z,
    ),
  );
}

/** Two uncorrelated noise values in [0, 1) per pixel: interleaved gradient noise and a white-noise hash. */
export function pixelNoise2(x: Node<'float'>, y: Node<'float'>): Node<'vec2'> {
  return vec2(
    fract(float(52.9829189).mul(fract(x.mul(0.06711056).add(y.mul(0.00583715))))),
    fract(sin(x.mul(12.9898).add(y.mul(78.233))).mul(43758.5453)),
  );
}

/**
 * Multi-bounce ambient occlusion (Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate Indirect
 * Occlusion"): the occluding walls of a crease reflect light back into it, so a light surface loses far less
 * than its `visibility` while a black one loses all of it. The surface's own albedo stands in for its neighbours'.
 */
export function multiBounceAo(visibility: Node<'float'>, albedo: Node<'vec3'>): Node<'vec3'> {
  const a = albedo.mul(2.0404).sub(0.3324);
  const b = albedo.mul(-4.7951).add(0.6417);
  const c = albedo.mul(2.7552).add(0.6903);
  const x = vec3(visibility);
  return max(x, a.mul(x).add(b).mul(x).add(c).mul(x));
}

/**
 * How much of the fitted change of light along the normal a rough reflection follows. The fit of that
 * component is ill-conditioned (a small error in the mean direction is multiplied by 18), so it is damped.
 */
const DIRECTIONAL_NORMAL_DAMPING = 0.35;
/** Most a rough reflection is brightened toward the side the light comes from. */
const DIRECTIONAL_GAIN_MAX = 4;

/**
 * Light arriving around `lobeDir` relative to its mean over the hemisphere, from the mean direction of the
 * light over cosine-distributed rays (`meanDir`, whose length times `mean` is the first moment). Fits the light
 * as linear in direction: over the hemisphere around `normal` the cosine-weighted mean of a direction is 2/3 of
 * the normal, and its covariance is 1/4 across the normal and 1/2 along it. `lobeSpread` is the mean cosine of
 * the lobe the light is gathered over (1 for a ray, 2/3 for a cosine lobe).
 */
export function directionalGain(
  firstMoment: Node<'vec3'>,
  mean: Node<'float'>,
  normal: Node<'vec3'>,
  lobeDir: Node<'vec3'>,
  lobeSpread: Node<'float'>,
): Node<'float'> {
  const meanDir = firstMoment.div(max(mean, float(1e-6)));
  const alongNormal = dot(meanDir, normal);
  const acrossNormal = meanDir.sub(normal.mul(alongNormal));
  const lobeAlong = dot(lobeDir, normal);
  const lobeAcross = lobeDir.sub(normal.mul(lobeAlong));
  const slopeAlong = clamp(
    alongNormal.sub(2 / 3).mul(18 * DIRECTIONAL_NORMAL_DAMPING),
    float(-1.0),
    float(1.5),
  );
  const gain = float(1.0)
    .sub(slopeAlong.mul(2 / 3))
    .add(lobeSpread.mul(dot(acrossNormal, lobeAcross).mul(4.0).add(slopeAlong.mul(lobeAlong))));
  return select(
    mean.greaterThan(1e-6),
    clamp(gain, float(0.0), float(DIRECTIONAL_GAIN_MAX)),
    float(1.0),
  );
}

/**
 * Environment BRDF: the share of the light arriving over a GGX lobe that a surface of specular colour `f0`
 * reflects toward the viewer, by the analytic fit of Karis 2014 ("Physically Based Shading on Mobile") to the
 * split-sum integral.
 */
export function environmentBrdf(
  f0: Node<'vec3'>,
  roughness: Node<'float'>,
  nDotV: Node<'float'>,
): Node<'vec3'> {
  const r = roughness.mul(vec4(-1.0, -0.0275, -0.572, 0.022)).add(vec4(1.0, 0.0425, 1.04, -0.04));
  const a004 = min(r.x.mul(r.x), exp2(nDotV.mul(-9.28)))
    .mul(r.x)
    .add(r.y);
  const scale = a004.mul(-1.04).add(r.z);
  const bias = a004.mul(1.04).add(r.w);
  return f0.mul(scale).add(bias);
}

/**
 * The half-resolution screen GI, as four textures that are accumulated and filtered together with one set of
 * weights. `total` is the irradiance the diffuse term uses; the other three split it by where the light came
 * from, which is what gives rough reflections a direction:
 * - `total`: irradiance in rgb. a = history length out of the temporal pass, variance out of an a-trous pass.
 * - `sky`: the share of `total` that came straight from the sky in rgb, the sky's visibility in a.
 * - `sceneDir`: mean ray direction weighted by the luminance the scene bounced back (rgb). Out of the temporal
 *   pass, a = second luminance moment.
 * - `skyDir`: mean ray direction weighted by the sky's visibility (rgb). Out of the temporal pass, a = variance.
 * All are means over cosine-distributed rays, so a mean direction of 2/3 of the normal is light from everywhere.
 */
export interface GiTextureSet {
  total: StorageTexture;
  sky: StorageTexture;
  sceneDir: StorageTexture;
  skyDir: StorageTexture;
}

export const GI_TEXTURE_KEYS = ['total', 'sky', 'sceneDir', 'skyDir'] as const;

/**
 * What the glossy reflections keep from one frame to the next, at full resolution:
 * - `radiance`: accumulated reflection in rgb, history length in a (32-bit: a long history blends each frame
 *   in with a weight below half precision).
 * - `surface`: what the pixel showed, to tell whether the next frame shows the same: r = distance from the
 *   camera, g = accumulated ray length, b = roughness, a = the pixel's normal where it was glossy, 0 elsewhere
 *   (see `encodeGlossyNormal`).
 * - `moments`: the short history in rgb, the standard deviation of the luminance one frame brings in a. Kept as
 *   the deviation rather than the variance: half precision rounds a variance below 6e-8 to zero, which on a
 *   reflection that was black would hold the firefly ceiling shut against a real brightening.
 */
export interface ReflectionHistory {
  radiance: StorageTexture;
  surface: StorageTexture;
  moments: StorageTexture;
}

/** Textures and passes of the stochastic glossy reflections. */
export interface StochasticGlossy {
  /** The glossy rays after the spatial filter. */
  filtered: StorageTexture;
  historyA: ReflectionHistory;
  historyB: ReflectionHistory;
  traceFromA: ComputeNode;
  traceFromB: ComputeNode;
  filter: ComputeNode;
  temporalAtoB: ComputeNode;
  temporalBtoA: ComputeNode;
  /** Blur after the accumulation, reading the history the temporal pass just wrote. */
  postBlurFromA: ComputeNode;
  postBlurFromB: ComputeNode;
  /**
   * The reflection passes of a frame, mirror pass first, dispatched in one compute pass: index 2 x (1 when the
   * radiance cache last written is B) + the history ping-pong.
   */
  batches: ComputeNode[][];
}

export function createLumenUniforms() {
  return {
    uCameraPos: uniform(new Vector3()),
    uCamForward: uniform(new Vector3(0, 0, -1)),
    uCamRight: uniform(new Vector3(1, 0, 0)),
    uCamUp: uniform(new Vector3(0, 1, 0)),
    uTanHalfFov: uniform(0.577),
    uAspect: uniform(1.777),

    uSunDir: uniform(new Vector3(0.58, 0.56, 0.59).normalize()),
    uSunColor: uniform(new Vector3(3.6, 3.3, 2.85)),

    uWorldVoxDims: uniform(new Vector3(256, 128, 256)),
    uBrickDims: uniform(new Vector3(32, 16, 32)),
    uMacroDims: uniform(new Vector3(8, 4, 8)),
    uCacheOrigin: uniform(new Vector3(0, 0, 0)),
    uCacheCellMeters: uniform(1.0),
    uCacheDims: uniform(new Vector3(48, 24, 48)),

    uDynamicObbCount: uniform(0),
    uFrameIndex: uniform(0),
    uScreenSize: uniform(new Vector2(1280, 720)),
    uGiSize: uniform(new Vector2(640, 360)),
    uResetScreenHistory: uniform(0),
    uCacheBlendAlpha: uniform(0.18),
    uMaxHistoryFrames: uniform(96.0),
    uAtrousSigmaScale: uniform(3.2),
    uAtrousRelFloor: uniform(0.65),
    uExposure: uniform(1.1),
    /** Angle one pixel subtends, for softening the edges of the Sun's and the Moon's discs. */
    uPixelAngle: uniform(0.0015),
    uMeterSkyWeight: uniform(0.3),
    /** 1 when the composite writes linear HDR for the exposure meter, 0 when it tone maps to the output itself. */
    uCompositeHdr: uniform(0),
    uFgAnchor: uniform(new Vector3()),
    uScanActive: uniform(0.0),
    uScanOrigin: uniform(new Vector3()),
    uScanRadius: uniform(0.0),
    uScanBandWidth: uniform(2.4),
    uScanColor: uniform(new Vector3(2.8, 1.85, 0.35)),
    uScanGridScale: uniform(VOXEL_SIZE_METERS),
    /** Reference exposure over the current one, for overlays whose colours are authored for the reference exposure. */
    uOverlayGain: uniform(1.0),
    uReflectionDebugView: uniform(0),
    // Last frame's camera, for finding where a reflection was on screen
    uPrevCameraPos: uniform(new Vector3()),
    uPrevCamForward: uniform(new Vector3(0, 0, -1)),
    uPrevCamRight: uniform(new Vector3(1, 0, 0)),
    uPrevCamUp: uniform(new Vector3(0, 1, 0)),
    uPrevTanHalfFov: uniform(0.577),
    uPrevAspect: uniform(1.777),
    uReflectionMaxHistory: uniform(GLOSSY_HISTORY_MAX_FRAMES),
    /** Roughness below which a surface gets a reflection ray: the glossy range's end, or the mirror range's. */
    uTraceMaxRoughness: uniform(REFLECTION_TRACE_MAX_ROUGHNESS),
    /** Counts the frames glossy rays were traced in; picks the pixel of each 2x2 block that gets the ray. */
    uGlossyFrame: uniform(0),
    uGlossySampleOffset: uniform(new Vector2(0, 0)),
    /** 1 while the mesh occlusion passes run, 0 while `meshAoTex` holds nothing to read. */
    uMeshAoEnabled: uniform(1),
    // Mesh sun shadow map (see `lumen-mesh-shadow.ts`): 1 while it holds casters this frame; how a world
    // point maps to its texel column and row (dot with xyz, plus w, in 0..1 across the map); toward the Sun in
    // xyz and the shadow camera's plane along it in w; texels per side, meters per texel and the camera
    // distance over which the shadows fade out
    uMeshShadowEnabled: uniform(0),
    uMeshShadowAxisX: uniform(new Vector4(0, 0, 0, 0)),
    uMeshShadowAxisY: uniform(new Vector4(0, 0, 0, 0)),
    uMeshShadowDepth: uniform(new Vector4(0, 1, 0, 0)),
    uMeshShadowParams: uniform(new Vector4(1, 1, 0, 1)),
    /** How many lights of `localLights` are lit this frame (see `lumen-local-lights.ts`). */
    uLocalLightCount: uniform(0),
  };
}

export type LumenUniforms = ReturnType<typeof createLumenUniforms>;

export interface LumenPassContext extends LumenUniforms {
  readonly gpuBuffers: GpuVoxelBufferSync;
  readonly sky: AtmosphereSky;
  readonly cacheGrid: WorldCacheGridSpec;
  readonly gbuffer: RenderTarget;
  readonly glassTarget: RenderTarget;
  readonly hdrTarget: RenderTarget;
  readonly prevWorldPosTex: StorageTexture;
  readonly prevNormalTex: StorageTexture;
  readonly reflectionTex: StorageTexture;
  /** Share of the ambient light meshes leave each pixel, in r (see `lumen-mesh-ao-passes.ts`). */
  readonly meshAoTex: StorageTexture;
  /** Distance of the nearest caster from the shadow camera's plane, 0 where none (see `lumen-mesh-shadow.ts`). */
  readonly meshShadowTex: Texture;
  /** Point and spot lights, `LOCAL_LIGHT_VEC4_COUNT` vec4s each (layout in `packLocalLights`). */
  readonly localLights: StorageBufferNode<'vec4'>;
  materialProp(mat: Node<'uint'>, slot: 0 | 1 | 2 | 3): Node<'vec4'>;
}

/**
 * Makes the next draws clear their target's color and depth as they start, whatever the host set, and returns
 * a function that puts the host's settings back. A draw that clears is one pass; a separate `clear()` before
 * it would be a pass of its own.
 */
export function clearOnDraw(renderer: WebGPURenderer): () => void {
  const { autoClear, autoClearColor, autoClearDepth } = renderer;
  renderer.autoClear = true;
  renderer.autoClearColor = true;
  renderer.autoClearDepth = true;
  return () => {
    renderer.autoClear = autoClear;
    renderer.autoClearColor = autoClearColor;
    renderer.autoClearDepth = autoClearDepth;
  };
}

/** Reads vec4 slot `slot` (layout in `MaterialRegistry.packGpuLut`) of material `mat` from the lookup texture. */
export function readMaterialProp(
  gpuBuffers: GpuVoxelBufferSync,
  mat: Node<'uint'>,
  slot: 0 | 1 | 2 | 3,
): Node<'vec4'> {
  return textureLoad(gpuBuffers.materialLutTexture, ivec2(int(slot), mat.toInt()));
}
