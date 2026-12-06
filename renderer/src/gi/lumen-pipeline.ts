import { type SimulationWorld, VOXEL_SIZE_METERS } from '@potato-engine/core';
import {
  attribute,
  cameraPosition,
  computeKernel,
  dot,
  float,
  floor,
  instanceIndex,
  length,
  max,
  mrt,
  normalWorld,
  positionView,
  positionWorld,
  screenCoordinate,
  storage,
  texture,
  uint,
  uniform,
  uv,
  vec3,
  vec4,
  velocity,
} from 'three/tsl';
import {
  Color,
  type ComputeNode,
  type DataArrayTexture,
  DoubleSide,
  FloatType,
  Frustum,
  HalfFloatType,
  type InstancedMesh,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  MeshBasicNodeMaterial,
  type MRTNode,
  NearestFilter,
  NoBlending,
  type Node,
  type PerspectiveCamera,
  type QuadMesh,
  RenderTarget,
  type Scene,
  Sphere,
  StorageBufferAttribute,
  type StorageBufferNode,
  StorageTexture,
  type Texture,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import type { GpuPassTimer } from '../gpu-pass-timer.ts';
import type { AtmosphereSky } from '../sky/atmosphere-sky.ts';
import {
  type AutoExposureParams,
  DEFAULT_AUTO_EXPOSURE_PARAMS,
  EXPOSURE_METER_HEIGHT,
  EXPOSURE_METER_WIDTH,
  exposureForLuminance,
  reduceExposureMeter,
  stepExposure,
} from '../sky/auto-exposure.ts';
import { VolumeRenderer } from '../vfx/volume-renderer.ts';
import type { GpuVoxelBufferSync } from './gpu-voxel-buffer.ts';
import { BloomChain, type BloomParams, DEFAULT_BLOOM_PARAMS } from './lumen-bloom.ts';
import { type CloudShadowParams, DEFAULT_CLOUD_SHADOW_PARAMS } from './lumen-cloud-shadow.ts';
import {
  createCompositeQuad,
  createMeterQuad,
  createPresentQuad,
  createProbeDebugMesh,
} from './lumen-composite.ts';
import {
  createAtrousComputeFn,
  createForegroundProbeSampleComputeFn,
  createGuideHistoryComputeFn,
  createProbeMaskComputeFn,
  createScreenGiComputeFn,
  createWorldCacheComputeFn,
} from './lumen-gi-passes.ts';
import { DEFAULT_HEIGHT_FOG_PARAMS, type HeightFogParams } from './lumen-height-fog.ts';
import {
  DEFAULT_LOCAL_FOG_PARAMS,
  LOCAL_FOG_FLOATS,
  LOCAL_FOG_VEC4_COUNT,
  type LocalFogParams,
  type LocalFogVolume,
  localFogReach,
  MAX_LOCAL_FOG_VOLUMES,
  packLocalFogVolumes,
} from './lumen-local-fog.ts';
import {
  compareLocalLights,
  computePackedLocalLightBounds,
  LOCAL_LIGHT_FLOATS,
  LOCAL_LIGHT_GAIN_FLOAT,
  LOCAL_LIGHT_VEC4_COUNT,
  type LocalLight,
  MAX_LOCAL_LIGHTS,
  packLocalLights,
} from './lumen-local-lights.ts';
import {
  createMeshAoBlurComputeFn,
  createMeshAoTileComputeFn,
  createMeshAoTileSpreadComputeFn,
  createMeshAoTraceComputeFn,
  MESH_AO_RADIUS_METERS,
  MESH_AO_TILE_PX,
} from './lumen-mesh-ao-passes.ts';
import {
  collectSceneMeshes,
  MESH_GBUFFER_MATERIAL_FLAG,
  MESH_SHADOW_MATERIAL_FACTORY_KEY,
  type SceneMesh,
} from './lumen-mesh-scene.ts';
import { MeshSunShadowMap } from './lumen-mesh-shadow.ts';
import {
  createReflectionComputeFn,
  createReflectionFilterComputeFn,
  createReflectionPostBlurComputeFn,
  createReflectionTemporalComputeFn,
} from './lumen-reflection-passes.ts';
import {
  clearOnDraw,
  createLumenUniforms,
  DEFAULT_SCREEN_GI_RAYS,
  DEFAULT_SHADOW_TRACED_LIGHTS,
  EXPOSURE_METER_INTERVAL_MS,
  GI_TEXTURE_KEYS,
  type GiTextureSet,
  GLOSSY_BLOCK_OFFSETS,
  GLOSSY_HISTORY_EDIT_FRAMES,
  GLOSSY_HISTORY_MAX_FRAMES,
  type GuideTexturePair,
  type LumenGiOptions,
  type LumenGiRuntimeOptions,
  type LumenPassContext,
  MAX_SCREEN_GI_RAYS,
  MAX_SHADOW_TRACED_LIGHTS,
  MIRROR_MAX_ROUGHNESS,
  REFLECTION_DEBUG_VIEW_INDEX,
  REFLECTION_TRACE_MAX_ROUGHNESS,
  type ReflectionDebugView,
  type ReflectionHistory,
  readMaterialProp,
  type ScanPulseState,
  type StochasticGlossy,
} from './lumen-types.ts';
import type { WorldCacheGridSpec } from './world-cache-grid.ts';

export { type BloomParams, DEFAULT_BLOOM_PARAMS } from './lumen-bloom.ts';
export { type CloudShadowParams, DEFAULT_CLOUD_SHADOW_PARAMS } from './lumen-cloud-shadow.ts';
export {
  DEFAULT_HEIGHT_FOG_PARAMS,
  HEIGHT_FOG_SKY_DISTANCE_METERS,
  type HeightFogParams,
} from './lumen-height-fog.ts';
export {
  DEFAULT_LOCAL_FOG_PARAMS,
  type LocalFogParams,
  type LocalFogVolume,
  localFogOpticalDepth,
  MAX_LOCAL_FOG_VOLUMES,
} from './lumen-local-fog.ts';
export { type LocalLight, MAX_LOCAL_LIGHTS } from './lumen-local-lights.ts';

/** A whole number from 1 to `max`; anything else falls back to the nearest end. */
function clampCount(value: number, max: number): number {
  return Number.isFinite(value) ? Math.max(1, Math.min(max, Math.round(value))) : 1;
}

/** Most lights of effects lit at once (see `LumenGiPipeline.setEffectLights`). */
export const MAX_EFFECT_LIGHTS = 8;

/** Up to `max` of `lights` whose reach comes nearest `cameraPos`, in their original order. */
function nearestLights(
  lights: readonly LocalLight[],
  cameraPos: readonly [number, number, number],
  max: number,
): readonly LocalLight[] {
  if (lights.length <= max) return lights;
  const gap = (l: LocalLight) =>
    Math.hypot(
      l.positionMeters[0] - cameraPos[0],
      l.positionMeters[1] - cameraPos[1],
      l.positionMeters[2] - cameraPos[2],
    ) - l.rangeMeters;
  return lights
    .map((light, index) => ({ light, index, gap: gap(light) }))
    .sort((a, b) => a.gap - b.gap)
    .slice(0, max)
    .sort((a, b) => a.index - b.index)
    .map((e) => e.light);
}

export type {
  LumenGiOptions,
  LumenGiRuntimeOptions,
  ReflectionDebugView,
  ScanPulseState,
} from './lumen-types.ts';

/**
 * Kind of surface a G-Buffer pixel holds, stored in the `velocity` target's w channel. The target clears to 0,
 * which is the sky.
 */
export const GBUFFER_SURFACE_VOXEL = 1;
export const GBUFFER_SURFACE_MESH = 2;

export interface MeshGBufferMaterialOptions {
  /** Color texture in sRGB. Its filters are set here: nearest when magnified, mipmapped when minified. */
  map: Texture;
  /** Defaults to 0.6. */
  roughness?: number;
  /** Defaults to 0.3. */
  metallic?: number;
  /** How strongly the surface glows in its own color; 0 (the default) is no glow. */
  emissiveStrength?: number;
  /**
   * Set true for non-moving meshes so velocity is computed from shared camera matrices in the vertex stage
   * without per-object `VelocityNode` matrix updates or per-pixel matrix multiplications.
   */
  staticWorldSpace?: boolean;
}

export interface RigidSkinnedGBufferMaterialOptions {
  /** Color texture in sRGB. Its filters are set here: nearest when magnified, mipmapped when minified. */
  map: Texture;
  /** Number of rigid bones per instance. */
  bonesPerInstance: number;
  /** Maximum instance capacity of the bone buffers. */
  maxInstances: number;
  /** Current-frame 3x4 affine bone matrices (`3 * vec4` per bone, row-major). */
  currBonesAttr: StorageBufferAttribute;
  /** Previous-frame 3x4 affine bone matrices (`3 * vec4` per bone, row-major) for exact vertex motion vectors. */
  prevBonesAttr: StorageBufferAttribute;
  /** Defaults to 0.6. */
  roughness?: number;
  /** Defaults to 0.3. */
  metallic?: number;
  /** How strongly the surface glows in its own color; 0 (the default) is no glow. */
  emissiveStrength?: number;
  /** Enables per-instance `aInstanceUvTransform` (`vec4(scaleU, scaleV, offsetU, offsetV)`). */
  useInstanceUvTransform?: boolean;
  /** Enables per-instance `aInstanceFade` (`float` in [0, 1]) Bayer 4x4 screen-door dither fade. */
  useInstanceFade?: boolean;
}

function buildBayer4x4Threshold(): Node<'float'> {
  const px = floor(screenCoordinate.x).toUint().bitAnd(uint(3));
  const py = floor(screenCoordinate.y).toUint().bitAnd(uint(3));
  const pxy = px.bitXor(py);
  return pxy
    .bitAnd(uint(1))
    .shiftLeft(uint(3))
    .bitOr(py.bitAnd(uint(1)).shiftLeft(uint(2)))
    .bitOr(pxy.bitAnd(uint(2)))
    .bitOr(py.shiftRight(uint(1)))
    .toFloat()
    .add(0.5)
    .div(16.0);
}

const SHARED_CURR_VIEW_PROJ = uniform(new Matrix4());
const SHARED_PREV_VIEW_PROJ = uniform(new Matrix4());

export class LumenGiPipeline {
  readonly voxelMaterial: MeshBasicNodeMaterial;
  /** World-space static voxel G-Buffer material (computes velocity from camera matrices without per-object updates). */
  readonly staticVoxelMaterial: MeshBasicNodeMaterial;
  /** Material for see-through (glass) meshes, which live in a scene of their own and are drawn in their own pass. */
  readonly glassMaterial: MeshBasicNodeMaterial;
  /** Toward the body the direct light comes from (the Sun, or the Moon at night). Mirrors the sky each frame. */
  readonly sunDirection = new Vector3(0.58, 0.56, 0.59).normalize();
  /** Direct light on a surface facing `sunDirection`, as a luminance factor. Mirrors the sky each frame. */
  readonly sunColor = new Vector3(3.6, 3.3, 2.85);
  /** Sky light on level ground, as a luminance factor. Mirrors the sky each frame. */
  readonly skyColor = new Vector3(0.36, 0.52, 0.82);
  readonly sky: AtmosphereSky;

  private showProbeDebug = false;
  private probeMasksDirty = true;
  private prevAnyDynamicAwake = false;
  private lumenWarmupFrames = 2;
  private resetScreenHistoryNextFrame = true;

  private readonly gpuBuffers: GpuVoxelBufferSync;
  readonly cacheGrid: WorldCacheGridSpec;

  // Ping-pong World-Space Radiance Cache buffers (vec4 per 3D probe cell: rgb = irradiance, w = validAirMask)
  private readonly cacheArrayA: Float32Array;
  private readonly cacheArrayB: Float32Array;
  private readonly cacheAttrA: StorageBufferAttribute;
  private readonly cacheAttrB: StorageBufferAttribute;
  private readonly cacheReadANode: StorageBufferNode<'vec4'>;
  private readonly cacheWriteBNode: StorageBufferNode<'vec4'>;
  private readonly cacheReadBNode: StorageBufferNode<'vec4'>;
  private readonly cacheWriteANode: StorageBufferNode<'vec4'>;
  private cachePingPong = 0;

  // Screen-Space G-Buffer (MRT) & SVGF Temporal + Ā-Trous StorageTextures
  private width = 1;
  private height = 1;
  private giWidth = 1;
  private giHeight = 1;
  private readonly giDispatch2D: [number, number, number] = [1, 1, 1];
  private gbuffer: RenderTarget;
  private readonly gbufferMrtNode: MRTNode;
  // Nearest see-through surface per pixel: xyz = world normal, w = distance from the camera (0 = none)
  private glassTarget: RenderTarget;
  private readonly glassMrtNode: MRTNode;

  // Temporal accumulation ping-pong (Float32: rgb = indirect irradiance, w = accumulated history frame count)
  private giHistoryA: GiTextureSet;
  private giHistoryB: GiTextureSet;
  // Ping-pong half-resolution camera-relative position and unit world normal guides
  private guideA: GuideTexturePair;
  private guideB: GuideTexturePair;
  private giPingPong = 0;

  // SVGF A-Trous wavelet spatial denoising ping-pong targets
  private atrousPing: GiTextureSet;
  private atrousPong: GiTextureSet;
  /**
   * Full-resolution reflection. The trace pass writes it (radiance, ray length in a: negative on glossy pixels,
   * 0 with no ray); the glossy passes then write the resolved reflection of the glossy pixels back into it, which
   * the composite reads. There a > 0 where the pixel has a reflection.
   */
  private reflectionTex: StorageTexture;
  /** Resources of the glossy reflections; not allocated while they are off. */
  private stochasticGlossy: StochasticGlossy | null = null;
  private reflectionPingPong = 0;
  /** What the mesh occlusion passes resolve to and the composite reads; r = share of the ambient light left. */
  private meshAoTex: StorageTexture;
  /** Tile mask of active mesh occlusion tiles (1x1 while mesh occlusion is off). */
  private meshAoMaskTex: StorageTexture;
  /** Resources of the mesh occlusion passes; not allocated while they are off. */
  private meshAo: { textures: StorageTexture[]; passes: ComputeNode[] } | null = null;
  private meshAoEnabled = true;
  private meshShadowsEnabled = true;
  /** The meshes drawn with a mesh G-Buffer material this frame, for the occlusion and the shadow map. */
  private readonly sceneMeshes: SceneMesh[] = [];
  private readonly viewFrustum = new Frustum();
  /** Sun shadow map of the textured meshes; shrunk to one texel while mesh shadows are off. */
  private readonly meshShadow: MeshSunShadowMap;
  private readonly cacheDispatch3D: [number, number, number] = [1, 1, 1];
  private readonly screenDispatch2D: [number, number, number] = [1, 1, 1];
  private readonly glossyDispatch2D: [number, number, number] = [1, 1, 1];
  private hasPrevViewProj = false;
  private prevDynUnionValid = false;
  private readonly prevDynUnionMin = new Vector3();
  private readonly prevDynUnionMax = new Vector3();

  // Point and spot lights (see `lumen-local-lights.ts`): what the host set, and the packed copy the shaders read
  private localLights: readonly LocalLight[] = [];
  private effectLights: readonly LocalLight[] = [];
  private localLightsDirty = false;
  private readonly localLightArray = new Float32Array(MAX_LOCAL_LIGHTS * LOCAL_LIGHT_FLOATS);
  private readonly localLightScratch = new Float32Array(MAX_LOCAL_LIGHTS * LOCAL_LIGHT_FLOATS);
  // Index in `localLights` of each packed light, so a different light in a slot is not taken for one moving
  private readonly localLightSources = new Int32Array(MAX_LOCAL_LIGHTS);
  private readonly localLightSourceScratch = new Int32Array(MAX_LOCAL_LIGHTS);
  private readonly effectSourceScratch = new Int32Array(MAX_LOCAL_LIGHTS);
  private readonly localLightAttr = new StorageBufferAttribute(this.localLightArray, 4);
  private readonly localLightNode = storage(
    this.localLightAttr,
    'vec4',
    MAX_LOCAL_LIGHTS * LOCAL_LIGHT_VEC4_COUNT,
  ).toReadOnly();

  // Local fog banks (see `lumen-local-fog.ts`)
  private localFogVolumes: readonly LocalFogVolume[] = [];
  private localFogParams: LocalFogParams = {
    ...DEFAULT_LOCAL_FOG_PARAMS,
    albedo: [...DEFAULT_LOCAL_FOG_PARAMS.albedo],
    windMetersPerSecond: [...DEFAULT_LOCAL_FOG_PARAMS.windMetersPerSecond],
  };
  private readonly localFogArray = new Float32Array(MAX_LOCAL_FOG_VOLUMES * LOCAL_FOG_FLOATS);
  private readonly localFogAttr = new StorageBufferAttribute(this.localFogArray, 4);
  private readonly localFogNode = storage(
    this.localFogAttr,
    'vec4',
    MAX_LOCAL_FOG_VOLUMES * LOCAL_FOG_VEC4_COUNT,
  ).toReadOnly();
  private cloudShadowParams: CloudShadowParams = {
    ...DEFAULT_CLOUD_SHADOW_PARAMS,
    windMetersPerSecond: [...DEFAULT_CLOUD_SHADOW_PARAMS.windMetersPerSecond],
  };
  private readonly envClockStartMs = performance.now();
  /** Bit i set when bank i was in view and packed last frame; banks out of view cost the shader nothing. */
  private localFogInView = 0;
  private localFogDirty = true;

  private _giSmoothness = 0.5;
  private cacheSteadyAlpha = 0.0387;
  private targetMaxHistory = 96.0;
  private atrousPassCount: 4 | 5 = 5;

  // Shared Uniforms
  private readonly uniforms = createLumenUniforms();
  private glossyEnabled = true;

  private computeProbeMasksA?: ComputeNode;
  private computeProbeMasksB?: ComputeNode;
  private computeCacheAtoB?: ComputeNode;
  private computeCacheBtoA?: ComputeNode;

  private computeGuideWriteA?: ComputeNode;
  private computeGuideWriteB?: ComputeNode;
  private computeScreenGiAtoBFromA?: ComputeNode;
  private computeScreenGiAtoBFromB?: ComputeNode;
  private computeScreenGiBtoAFromA?: ComputeNode;
  private computeScreenGiBtoAFromB?: ComputeNode;
  private screenGiBatches: ComputeNode[][] = [];

  // Multi-pass SVGF Ā-Trous wavelet spatial denoiser nodes & pre-built compute batches (output always lands in `atrousPing`)
  private atrousComputeNodes: ComputeNode[] = [];
  private atrousBatches4: ComputeNode[][] = [];
  private atrousBatches5: ComputeNode[][] = [];

  private computeReflectionFromA?: ComputeNode;
  private computeReflectionFromB?: ComputeNode;

  private compositeQuadA?: QuadMesh;
  private compositeQuadB?: QuadMesh;

  // The composite writes the lit frame here in linear HDR, before exposure. The meter samples it, layers drawn
  // after the pipeline's own passes add to it, and `presentQuad` exposes and tone maps it to the output.
  private hdrTarget: RenderTarget;
  private presentQuad?: QuadMesh;
  private readonly bloom = new BloomChain();
  /** The effect volumes (see `vfx/volume-renderer.ts`); hand it what to draw with `submit`. */
  readonly volumes = new VolumeRenderer();
  /**
   * On frames with effect volumes in view the composite draws here instead (see `createCompositeQuad`), and the
   * volumes are laid over it into `hdrTarget`. One texel until the first such frame.
   */
  private readonly sceneLayersTarget: RenderTarget;
  private compositeLayersQuadA?: QuadMesh;
  private compositeLayersQuadB?: QuadMesh;
  private bloomEnabled = true;
  private bloomParams: BloomParams = { ...DEFAULT_BLOOM_PARAMS };
  private heightFogParams: HeightFogParams = {
    ...DEFAULT_HEIGHT_FOG_PARAMS,
    color: [...DEFAULT_HEIGHT_FOG_PARAMS.color],
  };
  private readonly meterTarget: RenderTarget;
  private meterQuad?: QuadMesh;

  private autoExposureParams: AutoExposureParams = { ...DEFAULT_AUTO_EXPOSURE_PARAMS };
  private autoExposureEnabled = true;
  private manualExposure = DEFAULT_AUTO_EXPOSURE_PARAMS.baseExposure;
  private currentExposure = DEFAULT_AUTO_EXPOSURE_PARAMS.baseExposure;
  private targetExposure = DEFAULT_AUTO_EXPOSURE_PARAMS.baseExposure;
  private meteredLuminanceValue = 0;
  private meterInFlight = false;
  private snapExposureOnNextMeter = true;
  private lastMeterTimeMs = Number.NEGATIVE_INFINITY;
  private lastFrameTimeMs = -1;
  private glassTargetHasContent = false;
  private appliedSkyRevision = -1;
  private appliedSkyLightSerial = -1;
  private disposed = false;

  private readonly fgProbeComputeByTarget = new Map<
    StorageBufferNode<'vec4'>,
    { fromA: ComputeNode; fromB: ComputeNode }
  >();

  private probeDebugMesh: InstancedMesh | null = null;
  private probeDebugScene: Scene | null = null;

  private frameCounter = 0;
  private _lastGBufferDrawCalls = 0;
  private _lastShadowDrawCalls = 0;

  get lastGBufferDrawCalls(): number {
    return this._lastGBufferDrawCalls;
  }

  get lastShadowDrawCalls(): number {
    return this._lastShadowDrawCalls;
  }

  constructor(
    simWorld: SimulationWorld,
    gpuBuffers: GpuVoxelBufferSync,
    voxelTextureArray: DataArrayTexture,
    initialWidth: number,
    initialHeight: number,
    sky: AtmosphereSky,
    options: LumenGiOptions = {},
  ) {
    this.gpuBuffers = gpuBuffers;
    this.sky = sky;
    this.syncSkyLight();

    const vol = simWorld.staticVolume;
    this.uniforms.uWorldVoxDims.value.set(vol.sizeX, vol.sizeY, vol.sizeZ);
    this.uniforms.uBrickDims.value.set(vol.bricksX, vol.bricksY, vol.bricksZ);
    this.uniforms.uMacroDims.value.set(vol.macrosX, vol.macrosY, vol.macrosZ);

    const worldMetersX = vol.sizeX * VOXEL_SIZE_METERS;
    const worldMetersY = vol.sizeY * VOXEL_SIZE_METERS;
    const worldMetersZ = vol.sizeZ * VOXEL_SIZE_METERS;

    const cellM =
      options.worldProbeCellMeters ??
      Math.max(0.8, Math.min(1.6, Math.max(worldMetersX, worldMetersZ) / 48));
    const dims: [number, number, number] = options.worldProbeDims
      ? [options.worldProbeDims[0], options.worldProbeDims[1], options.worldProbeDims[2]]
      : [
          Math.min(64, Math.max(8, Math.ceil(worldMetersX / cellM))),
          Math.min(32, Math.max(8, Math.ceil(worldMetersY / cellM))),
          Math.min(64, Math.max(8, Math.ceil(worldMetersZ / cellM))),
        ];
    const origin: [number, number, number] = options.worldProbeOriginMeters
      ? [
          options.worldProbeOriginMeters[0],
          options.worldProbeOriginMeters[1],
          options.worldProbeOriginMeters[2],
        ]
      : [0, 0, 0];

    this.cacheGrid = {
      originMeters: origin,
      cellSizeMeters: cellM,
      dims,
    };

    this.uniforms.uCacheOrigin.value.set(origin[0], origin[1], origin[2]);
    this.uniforms.uCacheCellMeters.value = cellM;
    this.uniforms.uCacheDims.value.set(dims[0], dims[1], dims[2]);

    const totalProbes = dims[0] * dims[1] * dims[2];
    const cacheGroupsX = Math.ceil(dims[0] / 4);
    this.cacheDispatch3D[0] = Math.ceil(cacheGroupsX / 4);
    this.cacheDispatch3D[1] = Math.ceil(dims[1] / 4);
    this.cacheDispatch3D[2] = Math.ceil(dims[2] / 4);
    this.cacheArrayA = new Float32Array(totalProbes * 4);
    this.cacheArrayB = new Float32Array(totalProbes * 4);
    this.cacheAttrA = new StorageBufferAttribute(this.cacheArrayA, 4);
    this.cacheAttrB = new StorageBufferAttribute(this.cacheArrayB, 4);

    this.cacheReadANode = storage(this.cacheAttrA, 'vec4', totalProbes).toReadOnly();
    this.cacheWriteBNode = storage(this.cacheAttrB, 'vec4', totalProbes);
    this.cacheReadBNode = storage(this.cacheAttrB, 'vec4', totalProbes).toReadOnly();
    this.cacheWriteANode = storage(this.cacheAttrA, 'vec4', totalProbes);

    const { dynamicMaterial, staticMaterial, mrtNode } =
      this.buildVoxelGBufferMaterials(voxelTextureArray);
    this.voxelMaterial = dynamicMaterial;
    this.staticVoxelMaterial = staticMaterial;
    this.gbufferMrtNode = mrtNode;
    this.glassMaterial = new MeshBasicNodeMaterial();
    this.glassMrtNode = mrt({
      glassSurface: vec4(normalWorld.xyz, length(positionView)),
    });

    this.width = Math.max(1, initialWidth);
    this.height = Math.max(1, initialHeight);
    this.giWidth = Math.max(1, Math.floor(this.width / 2));
    this.giHeight = Math.max(1, Math.floor(this.height / 2));
    this.giDispatch2D[0] = Math.ceil(this.giWidth / 8);
    this.giDispatch2D[1] = Math.ceil(this.giHeight / 8);
    this.giDispatch2D[2] = 1;
    this.screenDispatch2D[0] = Math.ceil(this.width / 8);
    this.screenDispatch2D[1] = Math.ceil(this.height / 8);
    this.glossyDispatch2D[0] = Math.ceil(this.width / 16);
    this.glossyDispatch2D[1] = Math.ceil(this.height / 16);
    this.uniforms.uScreenSize.value.set(this.width, this.height);
    this.uniforms.uGiSize.value.set(this.giWidth, this.giHeight);

    this.gbuffer = this.createGBufferTarget(this.width, this.height);
    this.glassTarget = this.createGlassTarget(this.width, this.height);
    this.hdrTarget = this.createHdrTarget(this.width, this.height);
    this.sceneLayersTarget = new RenderTarget(1, 1, {
      count: 3,
      type: HalfFloatType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: false,
    });
    this.sceneLayersTarget.textures[0].name = 'output';
    this.sceneLayersTarget.textures[1].name = 'glassReflection';
    this.sceneLayersTarget.textures[2].name = 'glassTransmittance';
    this.volumes.resize(this.width, this.height);
    this.meterTarget = new RenderTarget(EXPOSURE_METER_WIDTH, EXPOSURE_METER_HEIGHT, {
      type: FloatType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: false,
    });
    this.giHistoryA = this.createGiTextureSet(true);
    this.giHistoryB = this.createGiTextureSet(true);
    this.guideA = this.createGuideTexturePair();
    this.guideB = this.createGuideTexturePair();
    this.atrousPing = this.createGiTextureSet(false);
    this.atrousPong = this.createGiTextureSet(false);
    this.reflectionTex = this.createGiStorageTex(this.width, this.height);
    this.meshAoTex = this.createMeshAoStorageTex(this.width, this.height);
    this.meshAoMaskTex = this.createMeshAoStorageTex(
      Math.ceil(this.width / MESH_AO_TILE_PX),
      Math.ceil(this.height / MESH_AO_TILE_PX),
    );
    this.meshShadow = new MeshSunShadowMap(this.uniforms);
    this.bloomEnabled = options.bloom ?? true;
    this.bloom.setSize(this.width, this.height, this.bloomEnabled);
    this.setBloomParams({});

    this.setRuntimeOptions({
      giSmoothness: options.giSmoothness ?? 0.5,
      glossyReflections: options.glossyReflections ?? true,
      meshOcclusion: options.meshOcclusion ?? true,
      meshShadows: options.meshShadows ?? true,
      volumeHalfResolution: options.volumeHalfResolution ?? false,
      volumeSelfShadow: options.volumeSelfShadow ?? true,
      screenGiRays: options.screenGiRays ?? DEFAULT_SCREEN_GI_RAYS,
      shadowTracedLights: options.shadowTracedLights ?? DEFAULT_SHADOW_TRACED_LIGHTS,
    });
    this.buildComputeAndCompositePipelines();
  }

  get giSmoothness(): number {
    return this._giSmoothness;
  }

  /**
   * Applies the options that can change while the pipeline runs, such as a quality preset's. Options left out
   * keep their current values.
   */
  setRuntimeOptions(options: LumenGiRuntimeOptions): void {
    if (options.giSmoothness !== undefined) this.setGiSmoothness(options.giSmoothness);
    if (options.glossyReflections !== undefined) {
      this.setGlossyReflections(options.glossyReflections);
    }
    if (options.meshOcclusion !== undefined) this.setMeshOcclusion(options.meshOcclusion);
    if (options.meshShadows !== undefined) this.setMeshShadows(options.meshShadows);
    if (options.bloom !== undefined) this.setBloom(options.bloom);
    if (options.volumeHalfResolution !== undefined) {
      this.volumes.setHalfResolution(options.volumeHalfResolution);
    }
    if (options.volumeSelfShadow !== undefined) {
      this.volumes.setSelfShadow(options.volumeSelfShadow);
    }
    if (options.screenGiRays !== undefined) {
      this.uniforms.uScreenGiRays.value = clampCount(options.screenGiRays, MAX_SCREEN_GI_RAYS);
    }
    if (options.shadowTracedLights !== undefined) {
      this.uniforms.uShadowTracedLights.value = clampCount(
        options.shadowTracedLights,
        MAX_SHADOW_TRACED_LIGHTS,
      );
    }
  }

  get glossyReflections(): boolean {
    return this.glossyEnabled;
  }

  /**
   * Turns the glossy reflections on or off (see `LumenGiOptions.glossyReflections`). Turning them off frees their
   * textures; turning them back on builds their passes again, which compile on first use.
   */
  setGlossyReflections(enabled: boolean): void {
    this.uniforms.uTraceMaxRoughness.value = enabled
      ? REFLECTION_TRACE_MAX_ROUGHNESS
      : MIRROR_MAX_ROUGHNESS;
    if (enabled === this.glossyEnabled) return;
    this.glossyEnabled = enabled;
    // Before the first build there is nothing to replace
    if (this.computeReflectionFromA) this.buildGlossyResources();
  }

  get meshOcclusion(): boolean {
    return this.meshAoEnabled;
  }

  /**
   * Turns the occlusion by meshes on or off (see `LumenGiOptions.meshOcclusion`). Turning it off frees the
   * textures its passes work in; turning it back on builds the passes again, which compile on first use.
   */
  setMeshOcclusion(enabled: boolean): void {
    this.uniforms.uMeshAoEnabled.value = enabled ? 1 : 0;
    if (enabled === this.meshAoEnabled) return;
    this.meshAoEnabled = enabled;
    // Off, the texture the composite reads shrinks to one texel, which it then does not read. The typings
    // ask for a depth, which a 2D texture ignores.
    this.meshAoTex.setSize(enabled ? this.width : 1, enabled ? this.height : 1, 1);
    this.meshAoMaskTex.setSize(
      enabled ? Math.ceil(this.width / MESH_AO_TILE_PX) : 1,
      enabled ? Math.ceil(this.height / MESH_AO_TILE_PX) : 1,
      1,
    );
    // Before the first build there is nothing to replace
    if (this.computeReflectionFromA) this.buildMeshAoResources();
  }

  get meshShadows(): boolean {
    return this.meshShadowsEnabled;
  }

  /**
   * Turns the sun shadows of meshes on or off (see `LumenGiOptions.meshShadows`). Off, the shadow map shrinks
   * to one texel; back on, it is allocated again at full size.
   */
  setMeshShadows(enabled: boolean): void {
    this.meshShadowsEnabled = enabled;
    this.meshShadow.setEnabled(enabled);
  }

  get bloomOn(): boolean {
    return this.bloomEnabled;
  }

  /** Turns the bloom on or off (see `LumenGiOptions.bloom`). Off, its blur targets shrink to one texel. */
  setBloom(enabled: boolean): void {
    this.bloomEnabled = enabled;
    this.bloom.setEnabled(enabled);
  }

  /** Changes how the bloom looks; parameters left out keep their current values. */
  setBloomParams(params: Partial<BloomParams>): void {
    this.bloomParams = { ...this.bloomParams, ...params };
    this.uniforms.uBloomThreshold.value = this.bloomParams.threshold;
    this.uniforms.uBloomKnee.value = this.bloomParams.threshold * this.bloomParams.knee;
    this.uniforms.uBloomRadius.value = this.bloomParams.radius;
  }

  get heightFog(): Readonly<HeightFogParams> {
    return this.heightFogParams;
  }

  /** Changes the exponential height fog (off by default); parameters left out keep their current values. */
  setHeightFog(params: Partial<HeightFogParams>): void {
    const next = { ...this.heightFogParams, ...params };
    next.color = [...(params.color ?? this.heightFogParams.color)];
    this.heightFogParams = next;
    const u = this.uniforms;
    u.uFogEnabled.value = next.enabled ? 1 : 0;
    u.uFogDensity.value = Math.max(0, next.density);
    u.uFogBaseHeight.value = next.baseHeightMeters;
    u.uFogFalloff.value = Math.max(0, next.heightFalloff);
    u.uFogStart.value = Math.max(0, next.startDistanceMeters);
    u.uFogColor.value.set(next.color[0], next.color[1], next.color[2]);
    u.uFogSunScatter.value = Math.max(0, next.sunScatter);
    u.uFogAnisotropy.value = Math.max(-0.95, Math.min(0.95, next.sunAnisotropy));
    u.uFogMaxOpacity.value = Math.max(0, Math.min(1, next.maxOpacity));
  }

  get localFog(): Readonly<LocalFogParams> {
    return this.localFogParams;
  }

  /** The local fog banks drawn, up to `MAX_LOCAL_FOG_VOLUMES`. */
  get localFogBanks(): readonly LocalFogVolume[] {
    return this.localFogVolumes;
  }

  /** Replaces the local fog banks (see `lumen-local-fog.ts`); those past `MAX_LOCAL_FOG_VOLUMES` are dropped. */
  setLocalFogVolumes(volumes: readonly LocalFogVolume[]): void {
    this.localFogVolumes = volumes.slice(0, MAX_LOCAL_FOG_VOLUMES);
    this.uploadLocalFog();
  }

  /** Changes how the local fog banks look; parameters left out keep their current values. */
  setLocalFog(params: Partial<LocalFogParams>): void {
    const next = { ...this.localFogParams, ...params };
    next.albedo = [...(params.albedo ?? this.localFogParams.albedo)];
    next.windMetersPerSecond = [
      ...(params.windMetersPerSecond ?? this.localFogParams.windMetersPerSecond),
    ];
    this.localFogParams = next;
    const u = this.uniforms;
    u.uLocalFogAlbedo.value.set(next.albedo[0], next.albedo[1], next.albedo[2]);
    u.uLocalFogSunScatter.value = Math.max(0, next.sunScatter);
    u.uLocalFogNoiseStrength.value = Math.max(0, Math.min(1, next.noiseStrength));
    u.uLocalFogNoiseInvScale.value = 1 / Math.max(0.1, next.noiseScaleMeters);
    u.uLocalFogWind.value.set(next.windMetersPerSecond[0], next.windMetersPerSecond[1]);
    this.uploadLocalFog();
  }

  private uploadLocalFog(): void {
    this.localFogDirty = true;
    this.syncLocalFogInView();
  }

  /** Packs the banks whose reach touches the view frustum, when that set changed since last time. */
  private syncLocalFogInView(): void {
    let inView = 0;
    if (this.localFogParams.enabled) {
      for (let i = 0; i < this.localFogVolumes.length; i++) {
        const v = this.localFogVolumes[i];
        _fogReach.center.set(v.center[0], v.center[1], v.center[2]);
        _fogReach.radius = localFogReach(v);
        if (this.viewFrustum.intersectsSphere(_fogReach)) inView |= 1 << i;
      }
    }
    if (inView === this.localFogInView && !this.localFogDirty) return;
    this.localFogInView = inView;
    this.localFogDirty = false;
    const count = packLocalFogVolumes(
      this.localFogVolumes,
      this.localFogArray,
      (_, i) => (inView & (1 << i)) !== 0,
    );
    this.localFogAttr.needsUpdate = true;
    this.uniforms.uLocalFogCount.value = count;
  }

  get cloudShadow(): Readonly<CloudShadowParams> {
    return this.cloudShadowParams;
  }

  /** Changes the drifting cloud shadows (off by default); parameters left out keep their current values. */
  setCloudShadow(params: Partial<CloudShadowParams>): void {
    const next = { ...this.cloudShadowParams, ...params };
    next.windMetersPerSecond = [
      ...(params.windMetersPerSecond ?? this.cloudShadowParams.windMetersPerSecond),
    ];
    this.cloudShadowParams = next;
    const u = this.uniforms;
    u.uCloudEnabled.value = next.enabled ? 1 : 0;
    u.uCloudCoverage.value = Math.max(0, Math.min(1, next.coverage));
    u.uCloudDensity.value = Math.max(0, Math.min(1, next.density));
    u.uCloudInvScale.value = 1 / Math.max(1, next.scaleMeters);
    u.uCloudSoftness.value = Math.max(0.001, Math.min(1, next.softness));
    u.uCloudHeight.value = next.heightMeters;
    u.uCloudWind.value.set(next.windMetersPerSecond[0], next.windMetersPerSecond[1]);
  }

  /**
   * The lit frame in linear HDR, before exposure, with a depth buffer of its own. Between `renderFrame` and
   * `presentFrame` a host may draw more into it (the foreground layer does); what is drawn there is not metered.
   */
  get sceneHdrTarget(): RenderTarget {
    return this.hdrTarget;
  }

  /**
   * Adjusts Lumen GI temporal convergence and spatial denoising strength (0..1) without rebuilding pipelines.
   * Default 0.5 balances dim-room wall smoothness, hole-punch responsiveness, and GPU cost.
   */
  setGiSmoothness(value: number): void {
    const s = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0.5;
    this._giSmoothness = s;
    this.cacheSteadyAlpha = 0.1 * 0.15 ** s;
    this.targetMaxHistory = 32 + s * 128;
    this.uniforms.uAtrousSigmaScale.value = 1.2 + s * 4.8;
    this.uniforms.uAtrousRelFloor.value = 0.25 + s * 1.15;
    // 3x3 Ā-Trous needs 4 passes (radius 15px) for fast tier and 5 passes (radius 31px) to match 4-pass 5x5 coverage
    this.atrousPassCount = s < 0.25 ? 4 : 5;
  }

  get probeDebugEnabled(): boolean {
    return this.showProbeDebug;
  }

  setProbeDebugEnabled(enabled: boolean): void {
    this.showProbeDebug = enabled;
  }

  setReflectionDebugView(view: ReflectionDebugView): void {
    this.uniforms.uReflectionDebugView.value = REFLECTION_DEBUG_VIEW_INDEX[view];
  }

  /** Places the Sun by hand with no Moon (see `AtmosphereSky.setManualSun`); `sky.setDateTime` returns to the ephemeris. */
  setSunAngles(azimuthRad: number, elevationRad: number): void {
    this.sky.setManualSun(azimuthRad, elevationRad);
  }

  /** Fixes the exposure and turns the meter off. */
  setExposure(exposure: number): void {
    this.manualExposure = exposure;
    this.autoExposureEnabled = false;
  }

  /** Lets the meter drive the exposure again (the default), optionally with other parameters. */
  setAutoExposure(enabled: boolean, params?: Partial<AutoExposureParams>): void {
    if (params) this.autoExposureParams = { ...this.autoExposureParams, ...params };
    if (enabled && !this.autoExposureEnabled) this.snapExposureOnNextMeter = true;
    this.autoExposureEnabled = enabled;
  }

  get autoExposure(): boolean {
    return this.autoExposureEnabled;
  }

  /** The exposure the last frame was drawn with. */
  get exposure(): number {
    return this.currentExposure;
  }

  /** The exposure as a multiple of the reference view's, for layers that light themselves outside this pipeline. */
  get exposureScale(): number {
    return this.currentExposure / this.autoExposureParams.baseExposure;
  }

  /** Sky-weighted log-average scene luminance of the last meter reading, in engine radiance units (0 before the first). */
  get meteredLuminance(): number {
    return this.meteredLuminanceValue;
  }

  /** Copies the sky's light into this pipeline's uniforms and CPU mirrors; true when the placement changed. */
  private syncSkyLight(): boolean {
    const state = this.sky.lightState;
    this.sunDirection.set(state.keyDirection[0], state.keyDirection[1], state.keyDirection[2]);
    this.sunColor.copy(this.sky.keyLightColor);
    this.skyColor.copy(this.sky.skyAmbientColor);
    this.uniforms.uSunDir.value.copy(this.sunDirection);
    this.uniforms.uSunColor.value.copy(this.sunColor);
    const skyWeight = this.autoExposureParams.skyWeight;
    // At dusk the sky is the bright thing left and the eye is on it
    this.uniforms.uMeterSkyWeight.value = skyWeight + (1 - skyWeight) * state.dusk;
    const changed = this.appliedSkyRevision !== this.sky.revision;
    this.appliedSkyRevision = this.sky.revision;
    return changed;
  }

  /** Configures or clears the world-space spherical reconstruction scan pulse overlay. */
  setScanPulse(state: ScanPulseState | null): void {
    if (!state?.active) {
      this.uniforms.uScanActive.value = 0.0;
      return;
    }
    this.uniforms.uScanActive.value = 1.0;
    this.uniforms.uScanOrigin.value.set(state.origin[0], state.origin[1], state.origin[2]);
    this.uniforms.uScanRadius.value = Math.max(0, state.radiusMeters);
    this.uniforms.uScanBandWidth.value = Math.max(0.2, state.bandWidthMeters ?? 2.4);
    const color = state.color ?? [2.8, 1.85, 0.35];
    this.uniforms.uScanColor.value.set(color[0], color[1], color[2]);
    this.uniforms.uScanGridScale.value = Math.max(0.02, state.gridScaleMeters ?? VOXEL_SIZE_METERS);
  }

  /** Fast-adapts temporal history cap so newly opened holes illuminate rooms rapidly without ghosting, then re-converges to 48 frames. */
  markWorldEdited(): void {
    this.uniforms.uCacheBlendAlpha.value = 0.32;
    this.uniforms.uMaxHistoryFrames.value = 8.0;
  }

  /**
   * Replaces the point and spot lights; call again whenever one of them changes. Up to `MAX_LOCAL_LIGHTS` are
   * lit, the ones reaching nearest the camera when there are more. A light is known by its index, so keep each
   * at the same index from call to call. A light that comes or goes, jumps more than half its range in one
   * call, or changes its colour, brightness, reach, cone or shadows, shortens the GI and reflection histories
   * for a while so the bounced and reflected light catch up. One that only moves or turns does not: its bounced
   * light trails it as the history catches up, rather than the bounced light of the whole screen turning noisy
   * for as long as it moves.
   */
  setLocalLights(lights: readonly LocalLight[]): void {
    this.localLights = lights;
    this.localLightsDirty = true;
  }

  /**
   * Replaces the lights of effects (see `MAX_EFFECT_LIGHTS`). They are lit after the lights of
   * `setLocalLights`, which keep their indices; with more than fit, the ones reaching nearest the camera are
   * kept. Call again whenever they change; a change of `gain` alone does not disturb the GI.
   */
  setEffectLights(lights: readonly LocalLight[]): void {
    if (lights.length === 0 && this.effectLights.length === 0) return;
    this.effectLights = lights;
    this.localLightsDirty = true;
  }

  get localLightCount(): number {
    return this.uniforms.uLocalLightCount.value;
  }

  /**
   * Packs the lights for this frame and uploads them when they changed; unless they only moved, the GI is also
   * told to adapt quickly. With more lights than fit, which ones are lit depends on the camera, so they are
   * packed every frame.
   */
  private syncLocalLights(): void {
    const lightCount = this.localLights.length + this.effectLights.length;
    if (!this.localLightsDirty && lightCount <= MAX_LOCAL_LIGHTS) return;
    this.localLightsDirty = false;
    const cam = this.uniforms.uCameraPos.value;
    const camPos: [number, number, number] = [cam.x, cam.y, cam.z];
    const scratch = this.localLightScratch;
    scratch.fill(0);
    // Effect lights take the last slots: the nearest `MAX_EFFECT_LIGHTS` of them, after the scene's lights
    const effects = nearestLights(this.effectLights, camPos, MAX_EFFECT_LIGHTS);
    const sceneCapacity = MAX_LOCAL_LIGHTS - effects.length;
    const sceneCount = packLocalLights(
      this.localLights,
      camPos,
      scratch.subarray(0, sceneCapacity * LOCAL_LIGHT_FLOATS),
      this.localLightSourceScratch,
    );
    const effectCount = packLocalLights(
      effects,
      camPos,
      scratch.subarray(sceneCount * LOCAL_LIGHT_FLOATS),
      this.effectSourceScratch,
    );
    // Effect lights are known by their index after all the scene's lights
    for (let i = 0; i < effectCount; i++) {
      this.localLightSourceScratch[sceneCount + i] =
        this.localLights.length + this.effectSourceScratch[i];
    }
    const count = sceneCount + effectCount;
    const change = compareLocalLights(
      {
        data: this.localLightArray,
        sources: this.localLightSources,
        count: this.uniforms.uLocalLightCount.value,
      },
      { data: scratch, sources: this.localLightSourceScratch, count },
    );
    if (change === 'same') {
      // Only a gain may differ; it is uploaded without telling the GI
      let gainsMatch = true;
      for (let i = 0; i < count; i++) {
        const at = i * LOCAL_LIGHT_FLOATS + LOCAL_LIGHT_GAIN_FLOAT;
        if (scratch[at] !== this.localLightArray[at]) {
          gainsMatch = false;
          break;
        }
      }
      if (gainsMatch) return;
    }
    this.localLightArray.set(scratch);
    this.localLightSources.set(this.localLightSourceScratch);
    this.localLightAttr.needsUpdate = true;
    this.uniforms.uLocalLightCount.value = count;
    this.uniforms.uSceneLightCount.value = sceneCount;
    const [lMinX, lMinY, lMinZ, lMaxX, lMaxY, lMaxZ] = computePackedLocalLightBounds(
      scratch,
      count,
    );
    this.uniforms.uLocalLightMin.value.set(lMinX, lMinY, lMinZ);
    this.uniforms.uLocalLightMax.value.set(lMaxX, lMaxY, lMaxZ);
    if (change === 'changed') {
      this.markWorldEdited();
      // The glossy reflections too: their own check for a change compares brightness only, and would keep
      // a light's old colour for most of their history when only its colour changed
      this.uniforms.uReflectionMaxHistory.value = GLOSSY_HISTORY_EDIT_FRAMES;
    }
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height) return;

    this.width = w;
    this.height = h;
    this.giWidth = Math.max(1, Math.floor(w / 2));
    this.giHeight = Math.max(1, Math.floor(h / 2));
    this.giDispatch2D[0] = Math.ceil(this.giWidth / 8);
    this.giDispatch2D[1] = Math.ceil(this.giHeight / 8);
    this.giDispatch2D[2] = 1;
    this.screenDispatch2D[0] = Math.ceil(w / 8);
    this.screenDispatch2D[1] = Math.ceil(h / 8);
    this.glossyDispatch2D[0] = Math.ceil(w / 16);
    this.glossyDispatch2D[1] = Math.ceil(h / 16);
    this.uniforms.uScreenSize.value.set(w, h);
    this.uniforms.uGiSize.value.set(this.giWidth, this.giHeight);

    this.disposeScreenTargets();

    this.gbuffer = this.createGBufferTarget(w, h);
    this.glassTarget = this.createGlassTarget(w, h);
    this.glassTargetHasContent = false;
    this.hdrTarget = this.createHdrTarget(w, h);
    this.bloom.setSize(w, h, this.bloomEnabled);
    if (this.sceneLayersTarget.width > 1) this.sceneLayersTarget.setSize(w, h);
    this.volumes.resize(w, h);
    this.giHistoryA = this.createGiTextureSet(true);
    this.giHistoryB = this.createGiTextureSet(true);
    this.guideA = this.createGuideTexturePair();
    this.guideB = this.createGuideTexturePair();
    this.atrousPing = this.createGiTextureSet(false);
    this.atrousPong = this.createGiTextureSet(false);
    this.reflectionTex = this.createGiStorageTex(w, h);
    this.meshAoTex = this.meshAoEnabled
      ? this.createMeshAoStorageTex(w, h)
      : this.createMeshAoStorageTex(1, 1);
    this.meshAoMaskTex = this.meshAoEnabled
      ? this.createMeshAoStorageTex(Math.ceil(w / MESH_AO_TILE_PX), Math.ceil(h / MESH_AO_TILE_PX))
      : this.createMeshAoStorageTex(1, 1);
    this.frameCounter = 0;
    this.hasPrevViewProj = false;
    this.resetScreenHistoryNextFrame = true;

    this.buildComputeAndCompositePipelines();
  }

  /**
   * Draws the lit frame into the linear HDR target (`sceneHdrTarget`) and meters it; `presentFrame` then brings
   * it to the output.
   *
   * `glassScene` holds the see-through (glass) meshes, apart from `scene` so that neither pass has to walk the
   * other's objects; pass null while there are none and the see-through pass is skipped.
   */
  renderFrame(
    renderer: WebGPURenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    simWorld: SimulationWorld,
    glassScene: Scene | null = null,
    gpuTimer: GpuPassTimer | null = null,
  ): void {
    camera.updateMatrixWorld();
    this.uniforms.uCameraPos.value.setFromMatrixPosition(camera.matrixWorld);
    _viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.uniforms.uCurrViewProj.value.copy(_viewProjection);
    SHARED_CURR_VIEW_PROJ.value.copy(_viewProjection);
    if (!this.hasPrevViewProj) {
      this.uniforms.uPrevViewProj.value.copy(_viewProjection);
      SHARED_PREV_VIEW_PROJ.value.copy(_viewProjection);
      this.hasPrevViewProj = true;
    } else {
      SHARED_PREV_VIEW_PROJ.value.copy(this.uniforms.uPrevViewProj.value);
    }

    const syncRes = this.gpuBuffers.sync(simWorld, [
      this.uniforms.uCameraPos.value.x,
      this.uniforms.uCameraPos.value.y,
      this.uniforms.uCameraPos.value.z,
    ]);
    if (syncRes.uploadedBrickCount > 0) {
      this.markWorldEdited();
    }

    this.uniforms.uDynamicObbCount.value = syncRes.activeDynamicCount;
    const dynBox =
      syncRes.activeDynamicCount > 0 &&
      syncRes.dynUnionAabb !== null &&
      syncRes.dynUnionAabb[0] <= syncRes.dynUnionAabb[3]
        ? syncRes.dynUnionAabb
        : null;
    if (dynBox) {
      this.uniforms.uDynUnionMin.value.set(dynBox[0], dynBox[1], dynBox[2]);
      this.uniforms.uDynUnionMax.value.set(dynBox[3], dynBox[4], dynBox[5]);
    } else {
      this.uniforms.uDynUnionMin.value.set(1e9, 1e9, 1e9);
      this.uniforms.uDynUnionMax.value.set(-1e9, -1e9, -1e9);
    }
    const settledThisFrame = this.prevAnyDynamicAwake && !syncRes.anyDynamicAwake;
    this.prevAnyDynamicAwake = syncRes.anyDynamicAwake;
    if (syncRes.anyDynamicAwake) {
      // Keep responsive indirect light while dynamic walls are actively falling, then smoothly settle once asleep
      this.uniforms.uMaxHistoryFrames.value = Math.min(this.uniforms.uMaxHistoryFrames.value, 14.0);
    }
    // A reflection shows other surfaces than the one it is on, so no per-pixel check tells when they changed
    this.uniforms.uReflectionMaxHistory.value =
      syncRes.uploadedBrickCount > 0 || syncRes.anyDynamicAwake
        ? GLOSSY_HISTORY_EDIT_FRAMES
        : Math.min(GLOSSY_HISTORY_MAX_FRAMES, this.uniforms.uReflectionMaxHistory.value + 1);

    _forward.set(0, 0, -1).transformDirection(camera.matrixWorld).normalize();
    _right.set(1, 0, 0).transformDirection(camera.matrixWorld).normalize();
    _up.set(0, 1, 0).transformDirection(camera.matrixWorld).normalize();
    this.uniforms.uCamForward.value.copy(_forward);
    this.uniforms.uCamRight.value.copy(_right);
    this.uniforms.uCamUp.value.copy(_up);
    this.uniforms.uTanHalfFov.value =
      Math.tan((camera.fov * Math.PI) / 360) / Math.max(1e-4, camera.zoom);
    this.uniforms.uAspect.value = camera.aspect;
    this.uniforms.uPixelAngle.value = (2 * this.uniforms.uTanHalfFov.value) / this.height;

    // Re-bake the sky probe when the light moved, then follow its light values as their readback arrives.
    // Both change what the GI converges to, so the caches are told to adapt quickly.
    gpuTimer?.mark('sky');
    void this.sky.update(renderer);
    const skyMoved = this.syncSkyLight();
    if (skyMoved || this.appliedSkyLightSerial !== this.sky.lightSerial) {
      this.appliedSkyLightSerial = this.sky.lightSerial;
      this.markWorldEdited();
    }
    this.uniforms.uFrameIndex.value = this.frameCounter++;
    // Wrapped well before float precision runs out; a wrap is a jump in the drift once an hour
    this.uniforms.uEnvTime.value = ((performance.now() - this.envClockStartMs) / 1000) % 3600;
    this.syncLocalLights();

    // Smoothly relax back to configured steady-state probe blend & SVGF history depth
    this.uniforms.uCacheBlendAlpha.value = Math.max(
      this.cacheSteadyAlpha,
      this.uniforms.uCacheBlendAlpha.value * 0.95,
    );
    const historyRelaxStep = 1.2 + this._giSmoothness * 1.3;
    this.uniforms.uMaxHistoryFrames.value = Math.min(
      this.targetMaxHistory,
      this.uniforms.uMaxHistoryFrames.value + historyRelaxStep,
    );

    // 1. G-Buffer MRT Pass
    gpuTimer?.mark('gbuffer');
    const prevTarget = renderer.getRenderTarget();
    const prevMrt = renderer.getMRT();
    const prevClearColor = renderer.getClearColor(_clearCol);
    const prevClearAlpha = renderer.getClearAlpha();
    const restoreClear = clearOnDraw(renderer);
    renderer.setRenderTarget(this.gbuffer);
    renderer.setMRT(this.gbufferMrtNode);
    renderer.setClearColor(0x000000, 0);
    const gbCallsBefore = renderer.info.render.drawCalls;
    renderer.render(scene, camera);
    this._lastGBufferDrawCalls = Math.max(0, renderer.info.render.drawCalls - gbCallsBefore);

    // 1b. Nearest see-through surface per pixel. With no glass around, the target only needs clearing once
    // after the last pane went away.
    this.uniforms.uHasGlass.value = glassScene !== null ? 1 : 0;
    if (glassScene || this.glassTargetHasContent) {
      renderer.setRenderTarget(this.glassTarget);
      renderer.setMRT(this.glassMrtNode);
      if (glassScene) renderer.render(glassScene, camera);
      else renderer.clear(true, true, false);
      this.glassTargetHasContent = glassScene !== null;
    }

    // 1c. Sun shadow map of the meshes
    gpuTimer?.mark('meshShadow');
    if (this.meshAoEnabled || this.meshShadowsEnabled) {
      collectSceneMeshes(scene, this.sceneMeshes);
    } else {
      this.sceneMeshes.length = 0;
    }
    this._lastShadowDrawCalls = this.meshShadow.render(renderer, scene, this.sceneMeshes);

    renderer.setMRT(prevMrt);
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(prevClearColor, prevClearAlpha);
    restoreClear();

    // 2. GI Evaluation + Configurable Multi-Pass SVGF Ā-Trous Wavelet Denoising
    gpuTimer?.mark('worldCache');
    // Update 6-axis probe passability masks in-place on the active read buffer before WorldCache
    const needProbeMaskUpdate =
      this.probeMasksDirty ||
      syncRes.uploadedBrickCount > 0 ||
      syncRes.anyDynamicAwake ||
      settledThisFrame ||
      syncRes.dynamicLayoutChanged;
    if (needProbeMaskUpdate) {
      if (this.probeMasksDirty || syncRes.dynamicLayoutChanged) {
        this.uniforms.uProbeUpdateMin.value.set(-1e9, -1e9, -1e9);
        this.uniforms.uProbeUpdateMax.value.set(1e9, 1e9, 1e9);
      } else {
        let uMinX = Infinity;
        let uMinY = Infinity;
        let uMinZ = Infinity;
        let uMaxX = -Infinity;
        let uMaxY = -Infinity;
        let uMaxZ = -Infinity;
        const sb = syncRes.dirtyStaticAabb;
        if (sb) {
          uMinX = Math.min(uMinX, sb[0]);
          uMinY = Math.min(uMinY, sb[1]);
          uMinZ = Math.min(uMinZ, sb[2]);
          uMaxX = Math.max(uMaxX, sb[3]);
          uMaxY = Math.max(uMaxY, sb[4]);
          uMaxZ = Math.max(uMaxZ, sb[5]);
        }
        if (dynBox) {
          uMinX = Math.min(uMinX, dynBox[0]);
          uMinY = Math.min(uMinY, dynBox[1]);
          uMinZ = Math.min(uMinZ, dynBox[2]);
          uMaxX = Math.max(uMaxX, dynBox[3]);
          uMaxY = Math.max(uMaxY, dynBox[4]);
          uMaxZ = Math.max(uMaxZ, dynBox[5]);
        }
        if (this.prevDynUnionValid) {
          uMinX = Math.min(uMinX, this.prevDynUnionMin.x);
          uMinY = Math.min(uMinY, this.prevDynUnionMin.y);
          uMinZ = Math.min(uMinZ, this.prevDynUnionMin.z);
          uMaxX = Math.max(uMaxX, this.prevDynUnionMax.x);
          uMaxY = Math.max(uMaxY, this.prevDynUnionMax.y);
          uMaxZ = Math.max(uMaxZ, this.prevDynUnionMax.z);
        }
        const pad = this.cacheGrid.cellSizeMeters * 1.5;
        if (uMinX <= uMaxX) {
          this.uniforms.uProbeUpdateMin.value.set(uMinX - pad, uMinY - pad, uMinZ - pad);
          this.uniforms.uProbeUpdateMax.value.set(uMaxX + pad, uMaxY + pad, uMaxZ + pad);
        } else {
          this.uniforms.uProbeUpdateMin.value.set(1e9, 1e9, 1e9);
          this.uniforms.uProbeUpdateMax.value.set(-1e9, -1e9, -1e9);
        }
      }
      renderer.compute(
        this.cachePingPong === 0 ? this.computeProbeMasksA! : this.computeProbeMasksB!,
      );
      this.probeMasksDirty = false;
    }
    if (dynBox) {
      this.prevDynUnionMin.set(dynBox[0], dynBox[1], dynBox[2]);
      this.prevDynUnionMax.set(dynBox[3], dynBox[4], dynBox[5]);
      this.prevDynUnionValid = true;
    } else {
      this.prevDynUnionValid = false;
    }

    // Warm-up all 4 slices of the World-Space Radiance Cache on startup and mode switchback
    const cacheIterations = this.lumenWarmupFrames > 0 ? 4 : 1;
    if (this.lumenWarmupFrames > 0) this.lumenWarmupFrames--;
    for (let c = 0; c < cacheIterations; c++) {
      if (this.cachePingPong === 0) {
        renderer.compute(this.computeCacheAtoB!, this.cacheDispatch3D);
        this.cachePingPong = 1;
      } else {
        renderer.compute(this.computeCacheBtoA!, this.cacheDispatch3D);
        this.cachePingPong = 0;
      }
      if (cacheIterations > 1) {
        this.uniforms.uFrameIndex.value = this.frameCounter++;
      }
    }

    const latestCacheIsB = this.cachePingPong === 1;
    const cacheIndex = latestCacheIsB ? 1 : 0;
    this.uniforms.uResetScreenHistory.value = this.resetScreenHistoryNextFrame ? 1 : 0;
    this.resetScreenHistoryNextFrame = false;
    const wroteB = this.giPingPong === 0;
    const guideIndex = wroteB ? 1 : 0;
    gpuTimer?.mark('screenGi');
    renderer.compute(this.screenGiBatches[cacheIndex * 2 + guideIndex]!);
    this.giPingPong = wroteB ? 1 : 0;

    gpuTimer?.mark('giDenoise');
    renderer.compute(
      this.atrousPassCount === 4
        ? this.atrousBatches4[guideIndex]!
        : this.atrousBatches5[guideIndex]!,
    );

    // Reflection rays read the radiance cache the composite reads. The mirror pass comes first; then glossy
    // pixels get their resolved reflection written back over what it left for them (with glossy reflections
    // off, what it wrote is already what the composite reads). All of it is one compute pass: its small
    // passes would otherwise spend more on starting and ending a pass each than on their work.
    gpuTimer?.mark('reflection');
    const stochastic = this.stochasticGlossy;
    if (stochastic) {
      // Glossy rays are filtered over their neighbourhood, accumulated over time, then blurred a little
      const frame = this.uniforms.uGlossyFrame.value;
      const [offsetX, offsetY] = GLOSSY_BLOCK_OFFSETS[frame % GLOSSY_BLOCK_OFFSETS.length];
      this.uniforms.uGlossySampleOffset.value.set(offsetX, offsetY);
      renderer.compute(stochastic.batches[cacheIndex * 2 + this.reflectionPingPong]!);
      this.reflectionPingPong = 1 - this.reflectionPingPong;
      this.uniforms.uGlossyFrame.value = frame + 1;
    } else {
      renderer.compute(
        latestCacheIsB ? this.computeReflectionFromB! : this.computeReflectionFromA!,
      );
    }

    // With no mesh near the view the occlusion is 1 everywhere, and the composite is told not to read it
    const meshAoActive = this.meshAo !== null && this.anyMeshNearView(camera);
    this.uniforms.uMeshAoEnabled.value = meshAoActive ? 1 : 0;
    if (meshAoActive) {
      gpuTimer?.mark('meshAo');
      renderer.compute(this.meshAo!.passes);
    }

    // 3. The effect volumes' cells for this frame, lit by the radiance cache just written
    this.volumes.update(renderer, camera, latestCacheIsB, gpuTimer);
    this.viewFrustum.setFromProjectionMatrix(
      this.uniforms.uCurrViewProj.value,
      camera.coordinateSystem,
    );
    this.syncLocalFogInView();
    const drawVolumes =
      this.uniforms.uReflectionDebugView.value === 0 && this.volumes.prepareDraw(this.viewFrustum);

    // 4. Full-Res Crisp Sun Shadow + Demodulated GI Upsample Composite, into the linear HDR target; with volumes
    // in view into the layers they are laid over, then the volumes
    gpuTimer?.mark('composite');
    const meterNow = this.stepExposureAndCheckMeter();
    if (drawVolumes) {
      if (
        this.sceneLayersTarget.width !== this.width ||
        this.sceneLayersTarget.height !== this.height
      ) {
        this.sceneLayersTarget.setSize(this.width, this.height);
      }
      const layersComposite = latestCacheIsB
        ? this.compositeLayersQuadB!
        : this.compositeLayersQuadA!;
      renderer.setRenderTarget(this.sceneLayersTarget);
      renderer.render(layersComposite, layersComposite.camera);
      gpuTimer?.mark('vfxDraw');
      this.volumes.draw(renderer, camera, this.hdrTarget);
    } else {
      const activeComposite = latestCacheIsB ? this.compositeQuadB! : this.compositeQuadA!;
      renderer.setRenderTarget(this.hdrTarget);
      renderer.render(activeComposite, activeComposite.camera);
    }
    // A few times a second the exposure meter reads the frame, before anything else is drawn into it. A debug
    // view is not a lit frame, so it is not metered.
    if (meterNow && this.uniforms.uReflectionDebugView.value === 0) this.meterExposure(renderer);
    renderer.setRenderTarget(prevTarget);

    this.uniforms.uPrevViewProj.value.copy(this.uniforms.uCurrViewProj.value);
    SHARED_PREV_VIEW_PROJ.value.copy(this.uniforms.uCurrViewProj.value);
    this.uniforms.uPrevCameraPos.value.copy(this.uniforms.uCameraPos.value);
    this.uniforms.uPrevCamForward.value.copy(this.uniforms.uCamForward.value);
    this.uniforms.uPrevCamRight.value.copy(this.uniforms.uCamRight.value);
    this.uniforms.uPrevCamUp.value.copy(this.uniforms.uCamUp.value);
    this.uniforms.uPrevTanHalfFov.value = this.uniforms.uTanHalfFov.value;
    this.uniforms.uPrevAspect.value = this.uniforms.uAspect.value;
  }

  /**
   * Brings the HDR frame to the current render target: blurs its brightest parts into the bloom, then exposes
   * and tone maps it. Call once per frame after `renderFrame` and after whatever the host drew into
   * `sceneHdrTarget`.
   */
  presentFrame(
    renderer: WebGPURenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    gpuTimer: GpuPassTimer | null = null,
  ): void {
    const outputTarget = renderer.getRenderTarget();
    gpuTimer?.mark('bloom');
    // The debug views show something other than the lit frame, which has nothing to glow
    const bloomNow = this.bloomEnabled && this.uniforms.uReflectionDebugView.value === 0;
    this.uniforms.uBloomIntensity.value = bloomNow ? this.bloomParams.intensity : 0;
    if (bloomNow) {
      this.bloom.render(renderer);
      renderer.setRenderTarget(outputTarget);
    }

    gpuTimer?.mark('present');
    renderer.render(this.presentQuad!, this.presentQuad!.camera);

    // Optional 3D Probe Debug Spheres (clear depth so overlay spheres aren't rejected by stale depth)
    gpuTimer?.mark('debug');
    if (this.showProbeDebug) {
      this.ensureProbeDebugMesh(scene);
      if (this.probeDebugScene) {
        const prevAuto = renderer.autoClear;
        renderer.autoClear = false;
        renderer.clearDepth();
        renderer.render(this.probeDebugScene, camera);
        renderer.autoClear = prevAuto;
      }
    }
  }

  /** Whether a mesh, or the reach of its occlusion around it, is within the camera's view. */
  private anyMeshNearView(camera: PerspectiveCamera): boolean {
    if (this.sceneMeshes.length === 0) return false;
    this.viewFrustum.setFromProjectionMatrix(
      this.uniforms.uCurrViewProj.value,
      camera.coordinateSystem,
    );
    for (const { sphere } of this.sceneMeshes) {
      _meshReach.copy(sphere);
      _meshReach.radius += MESH_AO_RADIUS_METERS;
      if (this.viewFrustum.intersectsSphere(_meshReach)) return true;
    }
    return false;
  }

  private getPassContext(): LumenPassContext {
    return {
      ...this.uniforms,
      gpuBuffers: this.gpuBuffers,
      sky: this.sky,
      cacheGrid: this.cacheGrid,
      gbuffer: this.gbuffer,
      glassTarget: this.glassTarget,
      hdrTarget: this.hdrTarget,
      bloomTexture: this.bloom.texture,
      sceneLayersTarget: this.sceneLayersTarget,
      guideA: this.guideA,
      guideB: this.guideB,
      reflectionTex: this.reflectionTex,
      meshAoTex: this.meshAoTex,
      meshAoMaskTex: this.meshAoMaskTex,
      meshShadowTex: this.meshShadow.target.texture,
      localLights: this.localLightNode,
      localFogVolumes: this.localFogNode,
      materialProp: (mat, slot) => readMaterialProp(this.gpuBuffers, mat, slot),
    };
  }

  private getOrCreateForegroundProbePair(targetWriteNode: StorageBufferNode<'vec4'>): {
    fromA: ComputeNode;
    fromB: ComputeNode;
  } {
    let pair = this.fgProbeComputeByTarget.get(targetWriteNode);
    if (!pair) {
      const ctx = this.getPassContext();
      pair = {
        fromA: createForegroundProbeSampleComputeFn(
          ctx,
          this.cacheReadANode,
          targetWriteNode,
        )().compute(1, [1]),
        fromB: createForegroundProbeSampleComputeFn(
          ctx,
          this.cacheReadBNode,
          targetWriteNode,
        )().compute(1, [1]),
      };
      this.fgProbeComputeByTarget.set(targetWriteNode, pair);
    }
    return pair;
  }

  /**
   * Asynchronously precompiles all Lumen GI compute and render pipelines via WebGPU async pipeline creation,
   * yielding to the browser main thread between shaders so loading UI and progress bars remain responsive.
   */
  async precompileAsync(
    renderer: WebGPURenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    simWorld: SimulationWorld,
    options: {
      foregroundProbeWriteNode?: StorageBufferNode<'vec4'>;
      /** Scene of the see-through meshes (see `renderFrame`), compiled against the see-through pass. */
      glassScene?: Scene | null;
      onProgress?: (completed: number, total: number) => void;
    } = {},
  ): Promise<void> {
    camera.updateMatrixWorld();
    this.uniforms.uCameraPos.value.setFromMatrixPosition(camera.matrixWorld);
    this.gpuBuffers.sync(simWorld, [
      this.uniforms.uCameraPos.value.x,
      this.uniforms.uCameraPos.value.y,
      this.uniforms.uCameraPos.value.z,
    ]);

    _forward.set(0, 0, -1).transformDirection(camera.matrixWorld).normalize();
    _right.set(1, 0, 0).transformDirection(camera.matrixWorld).normalize();
    _up.set(0, 1, 0).transformDirection(camera.matrixWorld).normalize();
    this.uniforms.uCamForward.value.copy(_forward);
    this.uniforms.uCamRight.value.copy(_right);
    this.uniforms.uCamUp.value.copy(_up);
    this.uniforms.uTanHalfFov.value =
      Math.tan((camera.fov * Math.PI) / 360) / Math.max(1e-4, camera.zoom);
    this.uniforms.uAspect.value = camera.aspect;
    this.syncSkyLight();

    const computeNodes: ComputeNode[] = [
      this.computeProbeMasksA!,
      this.computeProbeMasksB!,
      this.computeCacheAtoB!,
      this.computeCacheBtoA!,
      this.computeGuideWriteA!,
      this.computeGuideWriteB!,
      this.computeScreenGiAtoBFromA!,
      this.computeScreenGiAtoBFromB!,
      this.computeScreenGiBtoAFromA!,
      this.computeScreenGiBtoAFromB!,
      ...this.atrousComputeNodes,
      this.computeReflectionFromA!,
      this.computeReflectionFromB!,
      ...this.glossyComputeNodes(),
      ...(this.meshAo?.passes ?? []),
    ];

    if (options.foregroundProbeWriteNode) {
      const fgPair = this.getOrCreateForegroundProbePair(options.foregroundProbeWriteNode);
      computeNodes.push(fgPair.fromA, fgPair.fromB);
    }

    const total = computeNodes.length + 8;
    options.onProgress?.(0, total);

    // Compile compute shaders in bounded chunks so WebGPU / Metal compiler XPC services never drop the device
    const compileChunkSize = 6;
    for (let start = 0; start < computeNodes.length; start += compileChunkSize) {
      const slice = computeNodes.slice(start, start + compileChunkSize);
      await renderer.compileComputeAsync(slice, (ev) => {
        options.onProgress?.(start + ev.loaded, total);
      });
    }

    const prevTarget = renderer.getRenderTarget();
    const prevMrt = renderer.getMRT();
    try {
      renderer.setRenderTarget(this.gbuffer);
      renderer.setMRT(this.gbufferMrtNode);
      await renderer.compileAsync(scene, camera);

      if (options.glassScene) {
        renderer.setRenderTarget(this.glassTarget);
        renderer.setMRT(this.glassMrtNode);
        await renderer.compileAsync(options.glassScene, camera);
      }
      collectSceneMeshes(scene, this.sceneMeshes);
      await this.meshShadow.compileAsync(renderer, scene, this.sceneMeshes);
    } finally {
      renderer.setMRT(prevMrt);
      renderer.setRenderTarget(prevTarget);
    }
    options.onProgress?.(computeNodes.length + 1, total);

    // Compile each quad against the target it is drawn into, so the pipeline cache key matches at draw time
    try {
      renderer.setRenderTarget(this.hdrTarget);
      await renderer.compileAsync(this.compositeQuadA!, this.compositeQuadA!.camera);
      options.onProgress?.(computeNodes.length + 2, total);

      await renderer.compileAsync(this.compositeQuadB!, this.compositeQuadB!.camera);
      options.onProgress?.(computeNodes.length + 3, total);

      renderer.setRenderTarget(this.meterTarget);
      await renderer.compileAsync(this.meterQuad!, this.meterQuad!.camera);
      options.onProgress?.(computeNodes.length + 4, total);

      await this.bloom.compileAsync(renderer);
      options.onProgress?.(computeNodes.length + 5, total);

      renderer.setRenderTarget(this.sceneLayersTarget);
      await renderer.compileAsync(this.compositeLayersQuadA!, this.compositeLayersQuadA!.camera);
      await renderer.compileAsync(this.compositeLayersQuadB!, this.compositeLayersQuadB!.camera);
      options.onProgress?.(computeNodes.length + 6, total);

      await this.volumes.compileAsync(renderer, camera, this.hdrTarget);
      options.onProgress?.(computeNodes.length + 7, total);
    } finally {
      renderer.setRenderTarget(prevTarget);
    }

    await renderer.compileAsync(this.presentQuad!, this.presentQuad!.camera);
    options.onProgress?.(total, total);
  }

  /** Steps the exposure toward its target; returns true when this frame should be metered. */
  private stepExposureAndCheckMeter(): boolean {
    const now = performance.now();
    const dt =
      this.lastFrameTimeMs < 0
        ? 0
        : Math.min(0.25, Math.max(0, (now - this.lastFrameTimeMs) / 1000));
    this.lastFrameTimeMs = now;

    let meterNow = false;
    if (!this.autoExposureEnabled) {
      this.currentExposure = this.manualExposure;
      this.targetExposure = this.manualExposure;
    } else {
      const meterDue = now - this.lastMeterTimeMs >= EXPOSURE_METER_INTERVAL_MS;
      if (!this.meterInFlight && (this.snapExposureOnNextMeter || meterDue)) {
        this.lastMeterTimeMs = now;
        meterNow = true;
      }
      this.currentExposure = stepExposure(
        this.currentExposure,
        this.targetExposure,
        dt,
        this.autoExposureParams,
      );
    }
    this.uniforms.uExposure.value = this.currentExposure;
    this.uniforms.uOverlayGain.value = 1 / this.exposureScale;
    return meterNow;
  }

  /** Reduces the HDR frame just drawn to the meter target and reads it back; the exposure follows the reading. */
  private meterExposure(renderer: WebGPURenderer): void {
    this.meterInFlight = true;
    renderer.setRenderTarget(this.meterTarget);
    renderer.render(this.meterQuad!, this.meterQuad!.camera);
    renderer
      .readRenderTargetPixelsAsync(
        this.meterTarget,
        0,
        0,
        EXPOSURE_METER_WIDTH,
        EXPOSURE_METER_HEIGHT,
      )
      .then(
        (data) => {
          this.meterInFlight = false;
          if (this.disposed) return;
          const metered = reduceExposureMeter(data as unknown as ArrayLike<number>);
          if (metered === null) return;
          this.meteredLuminanceValue = metered;
          this.targetExposure = exposureForLuminance(metered, this.autoExposureParams);
          if (this.snapExposureOnNextMeter) {
            // The first reading of a new pipeline has no earlier adaptation to ease from
            this.snapExposureOnNextMeter = false;
            this.currentExposure = this.targetExposure;
          }
        },
        () => {
          this.meterInFlight = false;
        },
      );
  }

  /**
   * Samples indirect irradiance and direct sunlight visibility directly on the GPU (1-thread compute)
   * into `targetWriteNode` (element 0 = indirect irradiance, element 1 = direct sun; zero CPU raycast).
   */
  updateForegroundProbe(
    renderer: WebGPURenderer,
    worldAnchor: Vector3,
    targetWriteNode: StorageBufferNode<'vec4'>,
  ): void {
    this.uniforms.uFgAnchor.value.copy(worldAnchor);

    const pair = this.getOrCreateForegroundProbePair(targetWriteNode);
    const activeNode = this.cachePingPong === 1 ? pair.fromB : pair.fromA;
    renderer.compute(activeNode);
  }

  dispose(): void {
    this.disposed = true;
    this.disposeComputeAndCompositePipelines();
    this.disposeScreenTargets();
    this.meterTarget.dispose();
    this.bloom.dispose();
    this.volumes.dispose();
    this.sceneLayersTarget.dispose();
    this.meshShadow.dispose();
    this.voxelMaterial.dispose();
    this.staticVoxelMaterial.dispose();
    this.glassMaterial.dispose();
    if (this.probeDebugMesh) {
      this.probeDebugMesh.geometry.dispose();
      (this.probeDebugMesh.material as MeshBasicNodeMaterial).dispose();
    }
  }

  private disposeComputeAndCompositePipelines(): void {
    this.computeProbeMasksA?.dispose();
    this.computeProbeMasksB?.dispose();
    this.computeCacheAtoB?.dispose();
    this.computeCacheBtoA?.dispose();
    this.computeGuideWriteA?.dispose();
    this.computeGuideWriteB?.dispose();
    this.computeScreenGiAtoBFromA?.dispose();
    this.computeScreenGiAtoBFromB?.dispose();
    this.computeScreenGiBtoAFromA?.dispose();
    this.computeScreenGiBtoAFromB?.dispose();
    for (const node of this.atrousComputeNodes) node.dispose();
    this.computeReflectionFromA?.dispose();
    this.computeReflectionFromB?.dispose();
    this.disposeGlossyResources();
    this.disposeMeshAoResources();

    this.computeProbeMasksA = undefined;
    this.computeProbeMasksB = undefined;
    this.computeCacheAtoB = undefined;
    this.computeCacheBtoA = undefined;
    this.computeGuideWriteA = undefined;
    this.computeGuideWriteB = undefined;
    this.computeScreenGiAtoBFromA = undefined;
    this.computeScreenGiAtoBFromB = undefined;
    this.computeScreenGiBtoAFromA = undefined;
    this.computeScreenGiBtoAFromB = undefined;
    this.screenGiBatches = [];
    this.atrousComputeNodes = [];
    this.atrousBatches4 = [];
    this.atrousBatches5 = [];
    this.computeReflectionFromA = undefined;
    this.computeReflectionFromB = undefined;

    if (this.compositeQuadA) {
      (this.compositeQuadA.material as MeshBasicNodeMaterial).dispose();
      this.compositeQuadA.dispose();
      this.compositeQuadA = undefined;
    }
    if (this.compositeQuadB) {
      (this.compositeQuadB.material as MeshBasicNodeMaterial).dispose();
      this.compositeQuadB.dispose();
      this.compositeQuadB = undefined;
    }

    for (const pair of this.fgProbeComputeByTarget.values()) {
      pair.fromA.dispose();
      pair.fromB.dispose();
    }
    this.fgProbeComputeByTarget.clear();

    for (const quad of [
      this.presentQuad,
      this.meterQuad,
      this.compositeLayersQuadA,
      this.compositeLayersQuadB,
    ]) {
      if (!quad) continue;
      (quad.material as MeshBasicNodeMaterial).dispose();
      quad.dispose();
    }
    this.presentQuad = undefined;
    this.meterQuad = undefined;
    this.compositeLayersQuadA = undefined;
    this.compositeLayersQuadB = undefined;
  }

  private disposeScreenTargets(): void {
    this.gbuffer.dispose();
    this.glassTarget.dispose();
    this.hdrTarget.dispose();
    for (const set of [this.giHistoryA, this.giHistoryB, this.atrousPing, this.atrousPong]) {
      for (const key of GI_TEXTURE_KEYS) set[key].dispose();
    }
    for (const guide of [this.guideA, this.guideB]) {
      guide.worldPos.dispose();
      guide.normal.dispose();
    }
    this.reflectionTex.dispose();
    this.meshAoTex.dispose();
    this.meshAoMaskTex.dispose();
  }

  private createGBufferTarget(w: number, h: number): RenderTarget {
    const rt = new RenderTarget(w, h, {
      count: 4,
      type: HalfFloatType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: true,
    });
    rt.textures[0].name = 'albedo';
    rt.textures[1].name = 'normal';
    rt.textures[2].name = 'worldRelPos';
    rt.textures[3].name = 'velocity';
    return rt;
  }

  private createGlassTarget(w: number, h: number): RenderTarget {
    const rt = new RenderTarget(w, h, {
      type: HalfFloatType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: true,
    });
    rt.texture.name = 'glassSurface';
    return rt;
  }

  /**
   * Filtered linearly for the bloom's downsampling taps (the meter and the present pass load texels). The
   * depth buffer is for what a host draws in after the composite; the pipeline's own passes do not use it.
   */
  private createHdrTarget(w: number, h: number): RenderTarget {
    const rt = new RenderTarget(w, h, {
      type: HalfFloatType,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      generateMipmaps: false,
      depthBuffer: true,
    });
    rt.texture.name = 'sceneHdr';
    return rt;
  }

  private createGiStorageTex(w: number, h: number): StorageTexture {
    const st = new StorageTexture(w, h);
    st.type = HalfFloatType;
    st.minFilter = NearestFilter;
    st.magFilter = NearestFilter;
    st.generateMipmaps = false;
    st.mipmapsAutoUpdate = false;
    return st;
  }

  /** 8 bits per channel: the texture holds a share between 0 and 1. */
  private createMeshAoStorageTex(w: number, h: number): StorageTexture {
    const st = new StorageTexture(w, h);
    st.minFilter = NearestFilter;
    st.magFilter = NearestFilter;
    st.generateMipmaps = false;
    st.mipmapsAutoUpdate = false;
    return st;
  }

  private createReflectionHistory(): ReflectionHistory {
    return {
      radiance: this.createGiFloatStorageTex(this.width, this.height),
      surface: this.createGiStorageTex(this.width, this.height),
      moments: this.createGiStorageTex(this.width, this.height),
    };
  }

  private createGuideTexturePair(): GuideTexturePair {
    return {
      worldPos: this.createGiStorageTex(this.giWidth, this.giHeight),
      normal: this.createGiStorageTex(this.giWidth, this.giHeight),
    };
  }

  /** The temporal history is 32-bit: a long history blends each frame in with a weight below half precision. */
  private createGiTextureSet(history: boolean): GiTextureSet {
    const create = () =>
      history
        ? this.createGiFloatStorageTex(this.giWidth, this.giHeight)
        : this.createGiStorageTex(this.giWidth, this.giHeight);
    return { total: create(), sky: create(), sceneDir: create(), skyDir: create() };
  }

  private createGiFloatStorageTex(w: number, h: number): StorageTexture {
    const st = new StorageTexture(w, h);
    st.type = FloatType;
    st.minFilter = NearestFilter;
    st.magFilter = NearestFilter;
    st.generateMipmaps = false;
    st.mipmapsAutoUpdate = false;
    return st;
  }

  /**
   * Material for a textured triangle mesh placed in the main scene next to the voxels. It writes the same
   * G-Buffer the voxel material does, so the mesh receives sunlight, shadows, sky light, bounce light and
   * exposure exactly like a voxel surface. Every ray traces voxels only: the mesh bounces no light and does not
   * show up in reflections. Its sun shadow comes from a shadow map of the meshes (see
   * `LumenGiOptions.meshShadows`), which picks up every mesh drawn with this material by itself; the ambient
   * light it keeps from the surfaces around it and from its own crevices is added in screen space (see
   * `LumenGiOptions.meshOcclusion`).
   *
   * The material does not depend on a pipeline instance, so it stays valid across `replaceSimulation`.
   * The caller owns it and the texture and disposes both.
   */
  static createMeshGBufferMaterial(options: MeshGBufferMaterialOptions): MeshBasicNodeMaterial {
    const map = options.map;
    // Crisp texels up close, mipmaps further away where a 1cm texel grid would otherwise shimmer
    map.magFilter = NearestFilter;
    map.minFilter = LinearMipmapLinearFilter;
    map.generateMipmaps = true;
    map.needsUpdate = true;

    const texel = texture(map, uv());
    const roughness = float(options.roughness ?? 0.6);
    const metallic = float(options.metallic ?? 0.3);
    const emissiveLuma = float(options.emissiveStrength ?? 0);
    const velNode = options.staticWorldSpace
      ? (() => {
          const wp4 = vec4(positionWorld, 1.0);
          const cc = SHARED_CURR_VIEW_PROJ.mul(wp4).toVertexStage();
          const pc = SHARED_PREV_VIEW_PROJ.mul(wp4).toVertexStage();
          return cc.xy.div(cc.w).sub(pc.xy.div(pc.w));
        })()
      : (velocity as unknown as Node<'vec2'>);

    const material = new MeshBasicNodeMaterial();
    material.userData[MESH_GBUFFER_MATERIAL_FLAG] = true;
    material.colorNode = vec4(texel.xyz, 1.0);
    material.mrtNode = mrt({
      // A mesh has no baked vertex AO; the mesh occlusion passes find its occlusion on screen
      albedo: vec4(texel.xyz, 1.0),
      normal: vec4(normalWorld.xyz.mul(0.5).add(0.5), roughness),
      worldRelPos: vec4(positionWorld.xyz.sub(cameraPosition), emissiveLuma.add(1.0)),
      velocity: vec4(velNode, metallic, float(GBUFFER_SURFACE_MESH)),
    });
    return material;
  }

  /**
   * G-Buffer material for rigid-skinned instanced meshes (see `RigidInstancedMesh`). Each vertex selects one
   * rigid bone index from `aBoneIndex` and transforms its bone-local position and normal by the instance's
   * current and previous 3x4 affine bone matrices in storage buffers, producing exact per-vertex motion vectors
   * for Lumen GI temporal reprojection and matching sun-shadow depth via `MESH_SHADOW_MATERIAL_FACTORY_KEY`.
   */
  static createRigidSkinnedGBufferMaterial(
    options: RigidSkinnedGBufferMaterialOptions,
  ): MeshBasicNodeMaterial {
    const map = options.map;
    map.magFilter = NearestFilter;
    map.minFilter = LinearMipmapLinearFilter;
    map.generateMipmaps = true;
    map.needsUpdate = true;

    const bonesPerInstance = Math.max(1, Math.floor(options.bonesPerInstance));
    const maxInstances = Math.max(1, Math.floor(options.maxInstances));
    const totalVec4s = maxInstances * bonesPerInstance * 3;
    const currBones = storage(options.currBonesAttr, 'vec4', totalVec4s).toReadOnly();
    const prevBones = storage(options.prevBonesAttr, 'vec4', totalVec4s).toReadOnly();

    const boneIdx = floor(attribute('aBoneIndex', 'float').add(0.5)).toUint();
    const baseVec4 = instanceIndex.mul(uint(bonesPerInstance)).add(boneIdx).mul(uint(3));
    const localPos4 = vec4(attribute('position', 'vec3'), 1.0);
    const localNorm = attribute('normal', 'vec3');

    const r0 = currBones.element(baseVec4);
    const r1 = currBones.element(baseVec4.add(uint(1)));
    const r2 = currBones.element(baseVec4.add(uint(2)));
    const currWorldPos = vec3(dot(r0, localPos4), dot(r1, localPos4), dot(r2, localPos4));
    const rawNorm = vec3(dot(r0.xyz, localNorm), dot(r1.xyz, localNorm), dot(r2.xyz, localNorm));
    const currWorldNorm = rawNorm.div(max(length(rawNorm), float(1e-6)));

    const p0 = prevBones.element(baseVec4);
    const p1 = prevBones.element(baseVec4.add(uint(1)));
    const p2 = prevBones.element(baseVec4.add(uint(2)));
    const prevWorldPos = vec3(dot(p0, localPos4), dot(p1, localPos4), dot(p2, localPos4));

    const worldPosV = currWorldPos.toVertexStage();
    const worldNormV = currWorldNorm.toVertexStage();
    const currClip = SHARED_CURR_VIEW_PROJ.mul(vec4(currWorldPos, 1.0)).toVertexStage();
    const prevClip = SHARED_PREV_VIEW_PROJ.mul(vec4(prevWorldPos, 1.0)).toVertexStage();
    const velNode = currClip.xy.div(currClip.w).sub(prevClip.xy.div(prevClip.w));

    const sampledUv = options.useInstanceUvTransform
      ? (() => {
          const xform = attribute('aInstanceUvTransform', 'vec4').toVertexStage();
          return uv().mul(xform.xy).add(xform.zw);
        })()
      : uv();

    const texel = texture(map, sampledUv);
    const roughness = float(options.roughness ?? 0.6);
    const metallic = float(options.metallic ?? 0.3);
    const emissiveLuma = float(options.emissiveStrength ?? 0);

    const material = new MeshBasicNodeMaterial();
    material.userData[MESH_GBUFFER_MATERIAL_FLAG] = true;
    material.positionNode = currWorldPos;
    material.colorNode = vec4(texel.xyz, 1.0);
    if (options.useInstanceFade) {
      const fadeV = attribute('aInstanceFade', 'float').toVertexStage();
      material.maskNode = fadeV.greaterThan(buildBayer4x4Threshold());
    }
    material.mrtNode = mrt({
      albedo: vec4(texel.xyz, 1.0),
      normal: vec4(
        worldNormV
          .div(max(length(worldNormV), float(1e-6)))
          .mul(0.5)
          .add(0.5),
        roughness,
      ),
      worldRelPos: vec4(worldPosV.sub(cameraPosition), emissiveLuma.add(1.0)),
      velocity: vec4(velNode, metallic, float(GBUFFER_SURFACE_MESH)),
    });

    material.userData[MESH_SHADOW_MATERIAL_FACTORY_KEY] = (uMeshShadowDepth: Node<'vec4'>) => {
      const shadowMat = new MeshBasicNodeMaterial();
      shadowMat.side = DoubleSide;
      shadowMat.blending = NoBlending;
      const sBones = storage(options.currBonesAttr, 'vec4', totalVec4s).toReadOnly();
      const sBoneIdx = floor(attribute('aBoneIndex', 'float').add(0.5)).toUint();
      const sBase = instanceIndex.mul(uint(bonesPerInstance)).add(sBoneIdx).mul(uint(3));
      const sPos4 = vec4(attribute('position', 'vec3'), 1.0);
      const sr0 = sBones.element(sBase);
      const sr1 = sBones.element(sBase.add(uint(1)));
      const sr2 = sBones.element(sBase.add(uint(2)));
      const sWorldPos = vec3(dot(sr0, sPos4), dot(sr1, sPos4), dot(sr2, sPos4));
      shadowMat.positionNode = sWorldPos;
      const sWorldPosV = sWorldPos.toVertexStage();
      shadowMat.colorNode = vec4(
        uMeshShadowDepth.w.sub(dot(sWorldPosV, uMeshShadowDepth.xyz)),
        0.0,
        0.0,
        1.0,
      );
      if (options.useInstanceFade) {
        const sFadeV = attribute('aInstanceFade', 'float').toVertexStage();
        shadowMat.maskNode = sFadeV.greaterThan(buildBayer4x4Threshold());
      }
      return shadowMat;
    };

    return material;
  }

  /**
   * Material of the solid blocks of effects (sparks), drawn as instances into the same G-Buffer the voxels
   * write, so they are lit like voxels. Each instance gives its linear albedo in `aParticleColor` and how
   * strongly it glows in that colour in `aParticleGlow`. Their glow lights nothing around them, and they cast
   * no shadows. Like `createMeshGBufferMaterial` it does not depend on a pipeline instance.
   */
  static createParticleGBufferMaterial(): MeshBasicNodeMaterial {
    const color = attribute('aParticleColor', 'vec3');
    const glow = attribute('aParticleGlow', 'float');
    const wp4 = vec4(positionWorld, 1.0);
    const cc = SHARED_CURR_VIEW_PROJ.mul(wp4).toVertexStage();
    const pc = SHARED_PREV_VIEW_PROJ.mul(wp4).toVertexStage();
    const velNode = cc.xy.div(cc.w).sub(pc.xy.div(pc.w));

    const material = new MeshBasicNodeMaterial();
    material.colorNode = vec4(color, 1.0);
    material.mrtNode = mrt({
      albedo: vec4(color, 1.0),
      normal: vec4(normalWorld.xyz.mul(0.5).add(0.5), float(0.85)),
      worldRelPos: vec4(positionWorld.xyz.sub(cameraPosition), glow.add(1.0)),
      velocity: vec4(velNode, float(0.0), float(GBUFFER_SURFACE_VOXEL)),
    });
    return material;
  }

  private buildStaticScreenVelocityNode(): Node<'vec2'> {
    const worldPos4 = vec4(positionWorld, 1.0);
    const currClip = this.uniforms.uCurrViewProj.mul(worldPos4).toVertexStage();
    const prevClip = this.uniforms.uPrevViewProj.mul(worldPos4).toVertexStage();
    return currClip.xy.div(currClip.w).sub(prevClip.xy.div(prevClip.w));
  }

  private buildVoxelGBufferMaterials(voxelTextureArray: DataArrayTexture): {
    dynamicMaterial: MeshBasicNodeMaterial;
    staticMaterial: MeshBasicNodeMaterial;
    mrtNode: MRTNode;
  } {
    const aMatData = attribute('aMaterialData', 'vec3');
    const texLayer = floor(aMatData.x.add(0.5)).toInt();
    const vertAO = aMatData.y;
    const matIdUint = floor(aMatData.z.add(0.5)).toUint();

    const sampledTexel = texture(voxelTextureArray, uv()).depth(texLayer);
    const matProps0 = readMaterialProp(this.gpuBuffers, matIdUint, 0);
    const matProps1 = readMaterialProp(this.gpuBuffers, matIdUint, 1);

    const roughness = matProps0.w;
    const metallic = matProps1.w;
    const emissiveLuma = dot(matProps1.xyz, vec3(0.333, 0.333, 0.334));

    const dynamicMaterial = new MeshBasicNodeMaterial();
    dynamicMaterial.colorNode = vec4(sampledTexel.xyz, vertAO);

    const mrtNode = mrt({
      albedo: vec4(sampledTexel.xyz, vertAO),
      normal: vec4(normalWorld.xyz.mul(0.5).add(0.5), roughness),
      worldRelPos: vec4(positionWorld.xyz.sub(this.uniforms.uCameraPos), emissiveLuma.add(1.0)),
      // The motion vector only needs xy; z carries the surface's metallic factor
      velocity: vec4(velocity as unknown as Node<'vec2'>, metallic, float(GBUFFER_SURFACE_VOXEL)),
    });

    const staticVel = this.buildStaticScreenVelocityNode();
    const staticMaterial = new MeshBasicNodeMaterial();
    staticMaterial.colorNode = vec4(sampledTexel.xyz, vertAO);
    staticMaterial.mrtNode = mrt({
      albedo: vec4(sampledTexel.xyz, vertAO),
      normal: vec4(normalWorld.xyz.mul(0.5).add(0.5), roughness),
      worldRelPos: vec4(positionWorld.xyz.sub(this.uniforms.uCameraPos), emissiveLuma.add(1.0)),
      velocity: vec4(staticVel, metallic, float(GBUFFER_SURFACE_VOXEL)),
    });

    return { dynamicMaterial, staticMaterial, mrtNode };
  }

  private buildComputeAndCompositePipelines(): void {
    this.disposeComputeAndCompositePipelines();
    const ctx = this.getPassContext();
    const totalProbes = this.cacheGrid.dims[0] * this.cacheGrid.dims[1] * this.cacheGrid.dims[2];

    this.computeProbeMasksA = createProbeMaskComputeFn(
      ctx,
      this.cacheWriteANode,
      totalProbes,
    )().compute(totalProbes, [64]);

    this.computeProbeMasksB = createProbeMaskComputeFn(
      ctx,
      this.cacheWriteBNode,
      totalProbes,
    )().compute(totalProbes, [64]);

    this.computeCacheAtoB = computeKernel(
      createWorldCacheComputeFn(ctx, this.cacheReadANode, this.cacheWriteBNode)(),
      [4, 4, 4],
    );
    this.computeCacheBtoA = computeKernel(
      createWorldCacheComputeFn(ctx, this.cacheReadBNode, this.cacheWriteANode)(),
      [4, 4, 4],
    );

    this.computeGuideWriteA = computeKernel(
      createGuideHistoryComputeFn(ctx, this.guideA)(),
      [8, 8, 1],
    );
    this.computeGuideWriteB = computeKernel(
      createGuideHistoryComputeFn(ctx, this.guideB)(),
      [8, 8, 1],
    );
    this.computeGuideWriteA.dispatchSize = this.giDispatch2D;
    this.computeGuideWriteB.dispatchSize = this.giDispatch2D;

    const screenGi = (
      cacheReadNode: StorageBufferNode<'vec4'>,
      curGuide: GuideTexturePair,
      prevGuide: GuideTexturePair,
      history: GiTextureSet,
      write: GiTextureSet,
    ) => {
      const node = computeKernel(
        createScreenGiComputeFn(ctx, cacheReadNode, curGuide, prevGuide, history, write)(),
        [8, 8, 1],
      );
      node.dispatchSize = this.giDispatch2D;
      return node;
    };
    // wroteB = true (guideIndex = 1): curGuide = guideB, prevGuide = guideA, giHistoryA -> giHistoryB
    this.computeScreenGiAtoBFromA = screenGi(
      this.cacheReadANode,
      this.guideB,
      this.guideA,
      this.giHistoryA,
      this.giHistoryB,
    );
    this.computeScreenGiAtoBFromB = screenGi(
      this.cacheReadBNode,
      this.guideB,
      this.guideA,
      this.giHistoryA,
      this.giHistoryB,
    );
    // wroteB = false (guideIndex = 0): curGuide = guideA, prevGuide = guideB, giHistoryB -> giHistoryA
    this.computeScreenGiBtoAFromA = screenGi(
      this.cacheReadANode,
      this.guideA,
      this.guideB,
      this.giHistoryB,
      this.giHistoryA,
    );
    this.computeScreenGiBtoAFromB = screenGi(
      this.cacheReadBNode,
      this.guideA,
      this.guideB,
      this.giHistoryB,
      this.giHistoryA,
    );
    this.screenGiBatches = [
      [this.computeGuideWriteA, this.computeScreenGiBtoAFromA],
      [this.computeGuideWriteB, this.computeScreenGiAtoBFromA],
      [this.computeGuideWriteA, this.computeScreenGiBtoAFromB],
      [this.computeGuideWriteB, this.computeScreenGiAtoBFromB],
    ];

    // Multi-pass SVGF Ā-Trous Wavelet Spatial Denoiser (batched into 1 compute pass; always ends in `atrousPing`)
    const { atrousPing: ping, atrousPong: pong } = this;
    this.atrousComputeNodes = [];
    this.atrousBatches4 = [];
    this.atrousBatches5 = [];
    for (const [curGuide, giHist] of [
      [this.guideA, this.giHistoryA],
      [this.guideB, this.giHistoryB],
    ] as const) {
      const atrous = (
        input: GiTextureSet,
        output: GiTextureSet,
        step: number,
        fromHistory = false,
        isLastPass = false,
      ) => {
        const node = computeKernel(
          createAtrousComputeFn(ctx, curGuide, input, output, step, fromHistory, isLastPass)(),
          [8, 8, 1],
        );
        node.dispatchSize = this.giDispatch2D;
        this.atrousComputeNodes.push(node);
        return node;
      };
      const a1ToPong = atrous(giHist, pong, 1, true, false);
      const a2PongToPing = atrous(pong, ping, 2, false, false);
      const a4PingToPong = atrous(ping, pong, 4, false, false);
      const a8PongToPingLast = atrous(pong, ping, 8, false, true);
      this.atrousBatches4.push([a1ToPong, a2PongToPing, a4PingToPong, a8PongToPingLast]);

      const a1ToPing = atrous(giHist, ping, 1, true, false);
      const a2PingToPong = atrous(ping, pong, 2, false, false);
      const a4PongToPing = atrous(pong, ping, 4, false, false);
      const a8PingToPong = atrous(ping, pong, 8, false, false);
      const a16PongToPingLast = atrous(pong, ping, 16, false, true);
      this.atrousBatches5.push([
        a1ToPing,
        a2PingToPong,
        a4PongToPing,
        a8PingToPong,
        a16PongToPingLast,
      ]);
    }

    const reflection = (cacheReadNode: StorageBufferNode<'vec4'>, glossyPass: boolean) =>
      computeKernel(
        createReflectionComputeFn(ctx, cacheReadNode, this.reflectionTex, glossyPass)(),
        [8, 8, 1],
      );
    this.computeReflectionFromA = reflection(this.cacheReadANode, false);
    this.computeReflectionFromB = reflection(this.cacheReadBNode, false);
    // The reflection passes run in one compute pass, each with its own dispatch size (see `renderFrame`)
    this.computeReflectionFromA.dispatchSize = this.screenDispatch2D;
    this.computeReflectionFromB.dispatchSize = this.screenDispatch2D;
    this.buildGlossyResources();
    this.buildMeshAoResources();

    this.compositeQuadA = createCompositeQuad(ctx, this.atrousPing, this.cacheReadANode);
    this.compositeQuadB = createCompositeQuad(ctx, this.atrousPing, this.cacheReadBNode);
    this.compositeLayersQuadA = createCompositeQuad(
      ctx,
      this.atrousPing,
      this.cacheReadANode,
      true,
    );
    this.compositeLayersQuadB = createCompositeQuad(
      ctx,
      this.atrousPing,
      this.cacheReadBNode,
      true,
    );
    this.volumes.build(ctx, this.cacheReadANode, this.cacheReadBNode);
    this.meterQuad = createMeterQuad(ctx);
    this.presentQuad = createPresentQuad(ctx);
    this.bloom.build(ctx);
  }

  /** Frees the glossy reflection resources there are, then builds them again if glossy reflections are on. */
  private buildGlossyResources(): void {
    this.disposeGlossyResources();
    if (this.glossyEnabled) this.stochasticGlossy = this.createStochasticGlossy();
  }

  /** Frees the mesh occlusion resources there are, then builds them again if mesh occlusion is on. */
  private buildMeshAoResources(): void {
    this.disposeMeshAoResources();
    if (!this.meshAoEnabled) return;
    const ctx = this.getPassContext();
    const tilesX = Math.ceil(this.width / MESH_AO_TILE_PX);
    const tilesY = Math.ceil(this.height / MESH_AO_TILE_PX);
    // The dilated mask ends up in `this.meshAoMaskTex` (read by trace, blur, and composite)
    const mask = this.meshAoMaskTex;
    const maskSpread = this.createMeshAoStorageTex(tilesX, tilesY);
    const traced = this.createGiStorageTex(this.width, this.height);
    const kernel = (fn: ReturnType<typeof createMeshAoTileComputeFn>) =>
      computeKernel(fn(), [8, 8, 1]);
    const maskPasses = [
      kernel(createMeshAoTileComputeFn(ctx, mask)),
      kernel(createMeshAoTileSpreadComputeFn(ctx, mask, maskSpread, 'x')),
      kernel(createMeshAoTileSpreadComputeFn(ctx, maskSpread, mask, 'y')),
    ];
    const screenPasses = [
      kernel(createMeshAoTraceComputeFn(ctx, mask, traced)),
      kernel(createMeshAoBlurComputeFn(ctx, mask, traced, this.meshAoTex)),
    ];
    // All five run in one compute pass, each with its own dispatch size
    const tileDispatch: [number, number, number] = [
      Math.ceil(tilesX / 8),
      Math.ceil(tilesY / 8),
      1,
    ];
    for (const pass of maskPasses) pass.dispatchSize = tileDispatch;
    for (const pass of screenPasses) pass.dispatchSize = this.screenDispatch2D;
    this.meshAo = {
      textures: [maskSpread, traced],
      passes: [...maskPasses, ...screenPasses],
    };
  }

  private disposeMeshAoResources(): void {
    if (!this.meshAo) return;
    for (const pass of this.meshAo.passes) pass.dispose();
    for (const tex of this.meshAo.textures) tex.dispose();
    this.meshAo = null;
  }

  private disposeGlossyResources(): void {
    const stochastic = this.stochasticGlossy;
    if (stochastic) {
      stochastic.filtered.dispose();
      for (const history of [stochastic.historyA, stochastic.historyB]) {
        history.radiance.dispose();
        history.surface.dispose();
        history.moments.dispose();
      }
      this.stochasticGlossy = null;
    }
    for (const node of this.glossyComputeNodes(stochastic)) node.dispose();
  }

  /** The glossy reflection passes, of the current resources or of those given. */
  private glossyComputeNodes(stochastic = this.stochasticGlossy): ComputeNode[] {
    if (!stochastic) return [];
    return [
      stochastic.traceFromA,
      stochastic.traceFromB,
      stochastic.filter,
      stochastic.temporalAtoB,
      stochastic.temporalBtoA,
      stochastic.postBlurFromA,
      stochastic.postBlurFromB,
    ];
  }

  private createStochasticGlossy(): StochasticGlossy {
    const ctx = this.getPassContext();
    const filtered = this.createGiStorageTex(this.width, this.height);
    const historyA = this.createReflectionHistory();
    const historyB = this.createReflectionHistory();
    const trace = (cacheReadNode: StorageBufferNode<'vec4'>) =>
      computeKernel(
        createReflectionComputeFn(ctx, cacheReadNode, this.reflectionTex, true)(),
        [8, 8, 1],
      );
    const filter = computeKernel(
      createReflectionFilterComputeFn(ctx, this.reflectionTex, filtered)(),
      [8, 8, 1],
    );
    const temporal = (history: ReflectionHistory, write: ReflectionHistory) =>
      computeKernel(createReflectionTemporalComputeFn(ctx, filtered, history, write)(), [8, 8, 1]);
    const postBlur = (history: ReflectionHistory) =>
      computeKernel(createReflectionPostBlurComputeFn(ctx, filtered, history)(), [8, 8, 1]);
    // Fresh textures hold no history
    this.reflectionPingPong = 0;
    this.uniforms.uGlossyFrame.value = 0;
    const traceFromA = trace(this.cacheReadANode);
    const traceFromB = trace(this.cacheReadBNode);
    const temporalAtoB = temporal(historyA, historyB);
    const temporalBtoA = temporal(historyB, historyA);
    const postBlurFromA = postBlur(historyA);
    const postBlurFromB = postBlur(historyB);

    traceFromA.dispatchSize = this.glossyDispatch2D;
    traceFromB.dispatchSize = this.glossyDispatch2D;
    for (const node of [filter, temporalAtoB, temporalBtoA, postBlurFromA, postBlurFromB]) {
      node.dispatchSize = this.screenDispatch2D;
    }
    const batches: ComputeNode[][] = [];
    for (const [mirror, glossy] of [
      [this.computeReflectionFromA!, traceFromA],
      [this.computeReflectionFromB!, traceFromB],
    ] as const) {
      batches.push([mirror, glossy, filter, temporalAtoB, postBlurFromB]);
      batches.push([mirror, glossy, filter, temporalBtoA, postBlurFromA]);
    }
    return {
      filtered,
      historyA,
      historyB,
      traceFromA,
      traceFromB,
      filter,
      temporalAtoB,
      temporalBtoA,
      postBlurFromA,
      postBlurFromB,
      batches,
    };
  }

  private ensureProbeDebugMesh(mainScene: Scene): void {
    if (this.probeDebugMesh) return;
    const { mesh, scene } = createProbeDebugMesh(
      this.getPassContext(),
      this.cacheReadANode,
      mainScene,
    );
    this.probeDebugMesh = mesh;
    this.probeDebugScene = scene;
  }
}

const _forward = new Vector3();
const _right = new Vector3();
const _up = new Vector3();
const _clearCol = new Color();
const _viewProjection = new Matrix4();
const _meshReach = new Sphere();
const _fogReach = new Sphere();
