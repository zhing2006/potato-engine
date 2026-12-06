import {
  type DebrisParticle,
  FIXED_TIMESTEP_SEC,
  type SimulationWorld,
  VOXEL_SIZE_METERS,
} from '@potato-engine/core';
import {
  BoxGeometry,
  Color,
  type DataArrayTexture,
  Frustum,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  PerspectiveCamera,
  Scene,
  Timer,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import { AnimationTimelineDispatcher } from './animation/timeline-events.ts';
import { GltfAssetManager } from './assets/gltf-manager.ts';
import { SpatialAudioEngine } from './audio/spatial-audio.ts';
import { ForegroundRenderLayer } from './foreground/foreground-layer.ts';
import { GpuVoxelBufferSync } from './gi/gpu-voxel-buffer.ts';
import { type LumenGiOptions, LumenGiPipeline } from './gi/lumen-pipeline.ts';
import { GpuPassTimer, type GpuPassTimings } from './gpu-pass-timer.ts';
import { ChunkMeshManager } from './meshing/chunk-mesh-manager.ts';
import { AtmosphereSky, type AtmosphereSkyOptions } from './sky/atmosphere-sky.ts';
import { createProceduralVoxelTextureArray } from './textures/voxel-texture-array.ts';
import { ParticleRenderer } from './vfx/particle-renderer.ts';
import { VfxSystem } from './vfx/vfx-system.ts';
import { createStrictWebGPURenderer } from './webgpu-guard.ts';

/** A render size, as `EngineRenderer.resize` takes it. */
export interface EngineRenderSize {
  cssWidth: number;
  cssHeight: number;
  renderPixelWidth?: number;
  renderPixelHeight?: number;
}

export interface EngineTelemetry {
  fps: number;
  frameTimeMs: number;
  activeStaticChunks: number;
  staticQuads: number;
  dynamicBodies: number;
  debrisParticles: number;
  allocatedBricks: number;
  cpuVoxelMemoryMiB: number;
  gpuBufferMemoryMiB: number;
  chunkSize: 16 | 32;
  vertexAO: boolean;
  /** Smoothed GPU milliseconds per group of passes; null unless `trackGpuTimings` is on and supported. */
  gpuTimings: GpuPassTimings | null;
  /** Effects playing, effect volumes alive in the atlas, drawn last frame, and effect lights. */
  vfxEffects: number;
  vfxVolumes: number;
  vfxVolumesDrawn: number;
  vfxLights: number;
  /** Draw calls submitted to the G-Buffer pass, mesh shadow map pass, and their sum. */
  gbufferDrawCalls: number;
  shadowDrawCalls: number;
  drawCalls: number;
}

export type EnginePrecompileStage = 'meshing' | 'shaders' | 'warmup';

export interface EnginePrecompileProgress {
  stage: EnginePrecompileStage;
  completed: number;
  total: number;
  fraction: number;
}

export interface EngineRendererOptions {
  canvas: HTMLCanvasElement;
  simulation: SimulationWorld;
  giOptions?: LumenGiOptions;
  skyOptions?: AtmosphereSkyOptions;
  enableVertexAO?: boolean;
  workerCount?: number;
  /** Optional caller-authored texture array; defaults to built-in procedural textures. */
  textureArray?: DataArrayTexture;
  /** Optional explicit backbuffer width in physical pixels (decoupled from CSS size). */
  renderWidth?: number;
  /** Optional explicit backbuffer height in physical pixels (decoupled from CSS size). */
  renderHeight?: number;
  /** Collects per-pass GPU timings (WebGPU `timestamp-query`) into `EngineTelemetry.gpuTimings`. */
  trackGpuTimings?: boolean;
}

const MAX_RENDERED_DEBRIS = 512;

export class EngineRenderer {
  readonly renderer: WebGPURenderer;
  readonly scene = new Scene();
  /** See-through (glass) voxel surfaces, drawn in a pass of their own after the opaque `scene`. */
  private readonly glassScene = new Scene();
  readonly camera: PerspectiveCamera;
  readonly timer = new Timer();

  readonly foreground: ForegroundRenderLayer;
  readonly timelineEvents = new AnimationTimelineDispatcher();
  readonly gltfAssets = new GltfAssetManager();
  readonly audio = new SpatialAudioEngine();
  /** Plays voxel effects (see `vfx/vfx-system.ts`); outlives `replaceSimulation`. */
  readonly vfx = new VfxSystem();
  /**
   * Time the effects are drawn at, in seconds; null (the default) follows the simulation: its tick plus the
   * interpolation factor, in fixed steps. A viewer that plays effects at its own pace sets it every frame.
   */
  vfxClock: number | null = null;
  private vfxLightCount = 0;

  readonly textureArray: DataArrayTexture;
  /** Sun, Moon and atmosphere; outlives `replaceSimulation` so the time of day carries over. */
  readonly sky: AtmosphereSky;
  private simulation: SimulationWorld;
  private gpuBuffers: GpuVoxelBufferSync;
  private giPipeline: LumenGiPipeline;
  private chunkManager: ChunkMeshManager;

  private readonly particles: ParticleRenderer;
  private debrisMesh!: InstancedMesh;
  private debrisColorAttr!: InstancedBufferAttribute;

  private fpsSmoothed = 60;
  private frameMsSmoothed = 16.67;
  private readonly gpuTimer: GpuPassTimer;

  private constructor(
    renderer: WebGPURenderer,
    sky: AtmosphereSky,
    options: EngineRendererOptions,
  ) {
    this.renderer = renderer;
    this.gpuTimer = new GpuPassTimer(renderer);
    this.sky = sky;
    this.simulation = options.simulation;

    const width = Math.max(1, options.canvas.clientWidth || window.innerWidth || 1280);
    const height = Math.max(1, options.canvas.clientHeight || window.innerHeight || 720);
    const hasExplicitRenderSize =
      options.renderWidth !== undefined && options.renderHeight !== undefined;

    if (hasExplicitRenderSize) {
      const rw = Math.max(1, Math.floor(options.renderWidth!));
      const rh = Math.max(1, Math.floor(options.renderHeight!));
      this.renderer.setPixelRatio(1);
      this.renderer.setSize(rw, rh, false);
    } else {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setSize(width, height, false);
    }

    const drawBufW = Math.max(1, options.canvas.width);
    const drawBufH = Math.max(1, options.canvas.height);

    this.camera = new PerspectiveCamera(70, width / height, 0.05, 450);
    this.foreground = new ForegroundRenderLayer(62, width / height, 0.02, 20);

    this.textureArray = options.textureArray ?? createProceduralVoxelTextureArray();
    this.gpuBuffers = new GpuVoxelBufferSync(
      this.simulation.staticVolume,
      this.simulation.materials,
    );

    this.giPipeline = new LumenGiPipeline(
      this.simulation,
      this.gpuBuffers,
      this.textureArray,
      drawBufW,
      drawBufH,
      this.sky,
      options.giOptions,
    );

    this.chunkManager = new ChunkMeshManager({
      material: this.giPipeline.voxelMaterial,
      staticMaterial: this.giPipeline.staticVoxelMaterial,
      transmissiveMaterial: this.giPipeline.glassMaterial,
      registry: this.simulation.materials,
      enableVertexAO: options.enableVertexAO ?? true,
      workerCount: options.workerCount,
    });
    this.scene.add(this.chunkManager.rootGroup);
    this.glassScene.add(this.chunkManager.transmissiveRoot);

    this.initDebrisInstancedMesh();
    this.particles = new ParticleRenderer(this.scene);
    this.simulation.staticVolume.markAllNonEmptyChunksDirty();
  }

  static async create(options: EngineRendererOptions): Promise<EngineRenderer> {
    const webgpuRenderer = await createStrictWebGPURenderer({
      canvas: options.canvas,
      antialias: false,
      alpha: false,
      trackTimestamp: options.trackGpuTimings === true,
    });
    // The scattering tables must exist before the first frame samples the sky
    const sky = new AtmosphereSky(options.skyOptions);
    await sky.warmup(webgpuRenderer);
    return new EngineRenderer(webgpuRenderer, sky, options);
  }

  get gi(): LumenGiPipeline {
    return this.giPipeline;
  }

  get chunks(): ChunkMeshManager {
    return this.chunkManager;
  }

  /**
   * Replaces the active `SimulationWorld` (e.g. when switching sandbox scenes or testing 16^3 vs 32^3 chunk sizes).
   * With `size` (the arguments of `resize`), the new GI pipeline is built at that size straight away instead of
   * being built at the old one and resized after.
   */
  replaceSimulation(
    nextSim: SimulationWorld,
    giOptions?: LumenGiOptions,
    size?: EngineRenderSize,
  ): void {
    this.chunkManager.dispose();
    this.scene.remove(this.chunkManager.rootGroup);
    this.glassScene.remove(this.chunkManager.transmissiveRoot);
    this.giPipeline.dispose();
    this.gpuBuffers.dispose();
    if (size) {
      this.applyRendererSize(
        size.cssWidth,
        size.cssHeight,
        size.renderPixelWidth,
        size.renderPixelHeight,
      );
    }

    this.simulation = nextSim;
    this.gpuBuffers = new GpuVoxelBufferSync(nextSim.staticVolume, nextSim.materials);

    const canvas = this.renderer.domElement;
    const drawW = Math.max(1, canvas.width);
    const drawH = Math.max(1, canvas.height);

    this.giPipeline = new LumenGiPipeline(
      nextSim,
      this.gpuBuffers,
      this.textureArray,
      drawW,
      drawH,
      this.sky,
      giOptions,
    );

    this.chunkManager = new ChunkMeshManager({
      material: this.giPipeline.voxelMaterial,
      staticMaterial: this.giPipeline.staticVoxelMaterial,
      transmissiveMaterial: this.giPipeline.glassMaterial,
      registry: nextSim.materials,
      enableVertexAO: this.chunkManager.vertexAOEnabled,
    });
    this.debrisMesh.material = this.giPipeline.voxelMaterial;
    this.scene.add(this.chunkManager.rootGroup);
    this.glassScene.add(this.chunkManager.transmissiveRoot);
    nextSim.staticVolume.markAllNonEmptyChunksDirty();
  }

  resize(
    cssWidth: number,
    cssHeight: number,
    renderPixelWidth?: number,
    renderPixelHeight?: number,
  ): void {
    const [rw, rh] = this.applyRendererSize(
      cssWidth,
      cssHeight,
      renderPixelWidth,
      renderPixelHeight,
    );
    this.giPipeline.resize(rw, rh);
  }

  /** Sizes the canvas, camera and foreground layer; returns the render size in pixels for the GI pipeline. */
  private applyRendererSize(
    cssWidth: number,
    cssHeight: number,
    renderPixelWidth?: number,
    renderPixelHeight?: number,
  ): [number, number] {
    const w = Math.max(1, cssWidth);
    const h = Math.max(1, cssHeight);
    if (renderPixelWidth !== undefined && renderPixelHeight !== undefined) {
      const rw = Math.max(1, Math.floor(renderPixelWidth));
      const rh = Math.max(1, Math.floor(renderPixelHeight));
      this.renderer.setPixelRatio(1);
      this.renderer.setSize(rw, rh, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.foreground.resize(w, h);
      return [rw, rh];
    }

    const pr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.foreground.resize(w, h);
    return [Math.floor(w * pr), Math.floor(h * pr)];
  }

  /**
   * Asynchronously meshes all dirty static chunks in Workers, precompiles every WebGPU compute and render
   * shader pipeline without blocking the main thread, and renders two warmup ticks to prime multi-bounce GI.
   */
  async precompileAsync(onProgress?: (progress: EnginePrecompileProgress) => void): Promise<void> {
    await this.chunkManager.syncStaticVolumeAsync(
      this.simulation.staticVolume,
      (completed, total) => {
        onProgress?.({
          stage: 'meshing',
          completed,
          total,
          fraction: total > 0 ? completed / total : 1,
        });
      },
    );

    const hasForeground = this.foreground.enabled && this.foreground.scene.children.length > 0;
    const extraRenderStages = hasForeground ? 1 : 0;
    let totalShaders = 1;

    // Ensure debris InstancedMesh is visible during shader precompilation so its pipeline is cached
    const prevDebrisVis = this.debrisMesh.visible;
    this.debrisMesh.visible = true;
    this.particles.setAlwaysDrawn(true);
    try {
      await this.giPipeline.precompileAsync(
        this.renderer,
        this.scene,
        this.camera,
        this.simulation,
        {
          foregroundProbeWriteNode: this.foreground.probeWriteNode,
          glassScene: this.chunkManager.hasTransmissiveMeshes ? this.glassScene : null,
          onProgress: (completed, total) => {
            totalShaders = total + extraRenderStages;
            onProgress?.({
              stage: 'shaders',
              completed,
              total: totalShaders,
              fraction: totalShaders > 0 ? completed / totalShaders : 1,
            });
          },
        },
      );
    } finally {
      this.debrisMesh.visible = prevDebrisVis;
      this.particles.setAlwaysDrawn(false);
    }

    if (hasForeground) {
      await this.foreground.compileAsync(this.renderer, this.giPipeline);
      onProgress?.({
        stage: 'shaders',
        completed: totalShaders,
        total: totalShaders,
        fraction: 1,
      });
    }

    const warmupFrames = 2;
    onProgress?.({ stage: 'warmup', completed: 0, total: warmupFrames, fraction: 0 });
    for (let i = 0; i < warmupFrames; i++) {
      await new Promise<void>((resolve) => {
        if (typeof requestAnimationFrame === 'function') {
          requestAnimationFrame(() => resolve());
        } else {
          setTimeout(resolve, 0);
        }
      });
      this.renderTick(typeof performance !== 'undefined' ? performance.now() : undefined, false);
      onProgress?.({
        stage: 'warmup',
        completed: i + 1,
        total: warmupFrames,
        fraction: (i + 1) / warmupFrames,
      });
    }

    this.fpsSmoothed = 60;
    this.frameMsSmoothed = 16.67;
  }

  /**
   * Steps timer, meshes dirty chunks, interpolates dynamic bodies, renders Lumen GI and the foreground layer
   * into the linear HDR frame, then presents it.
   */
  renderTick(timestampMs?: number, stepSimulation = true): number {
    this.timer.update(timestampMs);
    const dt = this.timer.getDelta();

    if (dt > 1e-5) {
      const instFps = 1 / dt;
      this.fpsSmoothed = this.fpsSmoothed * 0.92 + instFps * 0.08;
      this.frameMsSmoothed = this.frameMsSmoothed * 0.92 + dt * 1000 * 0.08;
    }

    if (stepSimulation) {
      this.simulation.update(dt);
    }

    this.chunkManager.syncStaticVolume(this.simulation.staticVolume);
    this.chunkManager.syncDynamicBodies(this.simulation.getDynamicBodies(), this.simulation.alpha);
    this.syncDebrisInstances(this.simulation.debrisParticles);

    // Sync audio listener & foreground world probe anchor to main camera
    this.camera.updateMatrixWorld();
    _camPos.setFromMatrixPosition(this.camera.matrixWorld);
    _camDir.set(0, 0, -1).transformDirection(this.camera.matrixWorld);
    this.audio.updateListener(_camPos.x, _camPos.y, _camPos.z, _camDir.x, _camDir.y, _camDir.z);
    this.foreground.worldSamplePosition.copy(_camPos);

    this.timelineEvents.update();
    this.syncEffects();

    let visibleGlassScene: Scene | null = null;
    if (this.chunkManager.hasTransmissiveMeshes) {
      _projScreen.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
      _frustum.setFromProjectionMatrix(_projScreen, this.camera.coordinateSystem);
      if (this.chunkManager.hasVisibleTransmissiveMeshes(_frustum)) {
        visibleGlassScene = this.glassScene;
      }
    }

    this.gpuTimer.beginFrame();
    this.giPipeline.renderFrame(
      this.renderer,
      this.scene,
      this.camera,
      this.simulation,
      visibleGlassScene,
      this.gpuTimer,
    );
    this.gpuTimer.mark('foreground');
    this.foreground.render(this.renderer, this.giPipeline, this.camera);
    this.giPipeline.presentFrame(this.renderer, this.scene, this.camera, this.gpuTimer);
    this.gpuTimer.endFrame();

    return dt;
  }

  getTelemetry(): EngineTelemetry {
    const vol = this.simulation.staticVolume;
    return {
      fps: Math.round(this.fpsSmoothed),
      frameTimeMs: Number(this.frameMsSmoothed.toFixed(2)),
      activeStaticChunks: this.chunkManager.activeStaticChunkCount,
      staticQuads: this.chunkManager.staticQuadCount,
      dynamicBodies: this.simulation.getDynamicBodies().length,
      debrisParticles: this.simulation.debrisParticles.length,
      allocatedBricks: vol.allocatedBrickSlots,
      cpuVoxelMemoryMiB: Number((vol.estimateMemoryBytes() / (1024 * 1024)).toFixed(2)),
      gpuBufferMemoryMiB: Number(
        (this.gpuBuffers.estimateGpuBufferBytes() / (1024 * 1024)).toFixed(2),
      ),
      chunkSize: vol.chunkSize,
      vertexAO: this.chunkManager.vertexAOEnabled,
      gpuTimings: this.gpuTimer.supported ? this.gpuTimer.timings : null,
      vfxEffects: this.vfx.activeCount,
      vfxVolumes: this.giPipeline.volumes.volumeCount,
      vfxVolumesDrawn: this.giPipeline.volumes.drawnCount,
      vfxLights: this.vfxLightCount,
      gbufferDrawCalls: this.giPipeline.lastGBufferDrawCalls,
      shadowDrawCalls: this.giPipeline.lastShadowDrawCalls,
      drawCalls: this.giPipeline.lastGBufferDrawCalls + this.giPipeline.lastShadowDrawCalls,
    };
  }

  dispose(): void {
    this.timelineEvents.clear();
    this.chunkManager.dispose();
    this.giPipeline.dispose();
    this.gpuBuffers.dispose();
    this.sky.dispose();
    this.textureArray.dispose();
    this.debrisMesh.geometry.dispose();
    this.foreground.dispose();
    this.particles.dispose();
    this.vfx.dispose();
    this.audio.dispose();
    this.renderer.dispose();
  }

  /** Brings the effects to this frame's time and hands their volumes, blocks and lights to the renderers. */
  private syncEffects(): void {
    const sim = this.simulation;
    const time = this.vfxClock ?? (sim.tick + sim.alpha) * FIXED_TIMESTEP_SEC;
    const frame = this.vfx.update(time, [_camPos.x, _camPos.y, _camPos.z], {
      volume: sim.staticVolume,
    });
    this.giPipeline.volumes.submit(frame.volumes);
    this.giPipeline.setEffectLights(frame.lights);
    this.vfxLightCount = frame.lights.length;
    this.particles.sync(frame.particles);
  }

  private initDebrisInstancedMesh(): void {
    const geom = new BoxGeometry(
      VOXEL_SIZE_METERS * 0.9,
      VOXEL_SIZE_METERS * 0.9,
      VOXEL_SIZE_METERS * 0.9,
    );
    const matData = new Float32Array(MAX_RENDERED_DEBRIS * 3);
    this.debrisColorAttr = new InstancedBufferAttribute(matData, 3);
    geom.setAttribute('aMaterialData', this.debrisColorAttr);

    this.debrisMesh = new InstancedMesh(geom, this.giPipeline.voxelMaterial, MAX_RENDERED_DEBRIS);
    this.debrisMesh.count = 0;
    this.debrisMesh.visible = false;
    this.debrisMesh.frustumCulled = false;
    this.scene.add(this.debrisMesh);
  }

  private syncDebrisInstances(particles: readonly DebrisParticle[]): void {
    const count = Math.min(MAX_RENDERED_DEBRIS, particles.length);
    this.debrisMesh.count = count;
    this.debrisMesh.visible = count > 0;
    if (count === 0) return;

    const matDataArr = this.debrisColorAttr.array as Float32Array;
    const materials = this.simulation.materials;
    for (let i = 0; i < count; i++) {
      const p = particles[i];
      const scale = Math.max(0.2, 1 - (p.ageSec / p.lifetimeSec) ** 3);
      _m4.makeTranslation(p.x, p.y, p.z);
      _scaleVec.set(scale, scale, scale);
      _m4.scale(_scaleVec);
      this.debrisMesh.setMatrixAt(i, _m4);

      const matDef = materials.get(p.materialId);
      matDataArr[i * 3] = matDef?.textureLayer ?? 0;
      matDataArr[i * 3 + 1] = 1.0;
      matDataArr[i * 3 + 2] = p.materialId;
    }
    this.debrisMesh.instanceMatrix.clearUpdateRanges();
    this.debrisMesh.instanceMatrix.addUpdateRange(0, count * 16);
    this.debrisMesh.instanceMatrix.needsUpdate = true;
    this.debrisColorAttr.clearUpdateRanges();
    this.debrisColorAttr.addUpdateRange(0, count * 3);
    this.debrisColorAttr.needsUpdate = true;
  }
}

const _m4 = new Matrix4();
const _projScreen = new Matrix4();
const _frustum = new Frustum();
const _scaleVec = new Vector3();
const _camPos = new Vector3();
const _camDir = new Vector3();
void Color;
