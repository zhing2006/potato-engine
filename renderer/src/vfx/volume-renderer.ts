import { computeKernel, storage, uniform } from 'three/tsl';
import {
  Box3,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  type ComputeNode,
  DataTexture,
  FloatType,
  type Frustum,
  HalfFloatType,
  Mesh,
  type MeshBasicNodeMaterial,
  NearestFilter,
  type PerspectiveCamera,
  type QuadMesh,
  RedFormat,
  RenderTarget,
  RGBAFormat,
  RGFormat,
  Scene,
  Storage3DTexture,
  StorageBufferAttribute,
  type StorageBufferNode,
  Vector2,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import type { LumenPassContext } from '../gi/lumen-types.ts';
import type { GpuPassTimer } from '../gpu-pass-timer.ts';
import { CONNECTIVITY_UNITS_PER_CELL, CONNECTIVITY_UNREACHED } from './connectivity.ts';
import type { ConnectivityFieldData } from './connectivity-field.ts';
import type { Vec3Tuple, VfxGradientStop } from './vfx-types.ts';
import { evaluateGradient } from './vfx-types.ts';
import {
  GROWTH_PAGE_SLOTS_X,
  GROWTH_PAGE_SLOTS_Z,
  GROWTH_SLOT_CELLS,
  GROWTH_SLOT_COUNT,
  GROWTH_SLOT_DIMS,
  slotSizeFor,
  VOLUME_ATLAS_CELLS,
  VOLUME_BRICK_CELLS,
  VolumeAtlasAllocator,
  type VolumeSlot,
} from './volume-atlas.ts';
import {
  createVolumeExtinctionComputeFn,
  createVolumeGuideQuad,
  createVolumeLightingComputeFn,
  createVolumeRaymarchMaterial,
  createVolumeResolveQuad,
  VOLUME_GRADIENT_WIDTH,
  VOLUME_PARAM_VEC4S,
  VOLUME_WORK_BRICK_BITS,
  VOLUME_WORK_BRICK_SHIFT,
  VOLUME_WORK_CLEAR_FLAG,
  VOLUME_WORKGROUP_SIZE,
  VOLUME_WORKGROUPS_PER_BRICK,
  type VolumePage,
  type VolumeShared,
} from './volume-passes.ts';

/** Most volumes alive at once. */
export const MAX_VOLUMES = 48;
/** Cells whose extinction may be worked out per frame, and cells whose lighting may. */
export const VOLUME_EXTINCTION_CELLS_PER_FRAME = 2 * 1024 * 1024;
export const VOLUME_LIGHTING_CELLS_PER_FRAME = 1024 * 1024;
/** Volumes of more bricks than this that do not glow have their lighting refreshed a quarter at a time. */
const LIGHTING_ROTATION_MIN_BRICKS = 64;
const CELLS_PER_BRICK = VOLUME_BRICK_CELLS ** 3;
const ATLAS_BRICKS_PER_SIDE = VOLUME_ATLAS_CELLS / VOLUME_BRICK_CELLS;
const ATLAS_BRICK_DIMS: readonly [number, number, number] = [
  ATLAS_BRICKS_PER_SIDE,
  ATLAS_BRICKS_PER_SIDE,
  ATLAS_BRICKS_PER_SIDE,
];
const ATLAS_BRICKS = ATLAS_BRICKS_PER_SIDE ** 3;
/** Bricks of a growth slot along each axis, and in all. */
const GROWTH_BRICK_DIMS = GROWTH_SLOT_DIMS.map((d) => d / VOLUME_BRICK_CELLS) as [
  number,
  number,
  number,
];
const GROWTH_SLOT_BRICKS = GROWTH_BRICK_DIMS[0] * GROWTH_BRICK_DIMS[1] * GROWTH_BRICK_DIMS[2];
const GROWTH_PAGE_BRICK_DIMS: readonly [number, number, number] = [
  GROWTH_BRICK_DIMS[0] * GROWTH_PAGE_SLOTS_X,
  GROWTH_BRICK_DIMS[1],
  GROWTH_BRICK_DIMS[2] * GROWTH_PAGE_SLOTS_Z,
];
const GROWTH_PAGE_BRICKS =
  GROWTH_PAGE_BRICK_DIMS[0] * GROWTH_PAGE_BRICK_DIMS[1] * GROWTH_PAGE_BRICK_DIMS[2];
/**
 * States of a growth slot's brick: nothing written, written by the volume in the slot, or left over from the
 * volume that had the slot before. A left-over brick the new volume reaches is worked out afresh (both passes
 * in one frame), never refreshed like one of its own, so the old volume's light never shows on the new one.
 */
const BRICK_EMPTY = 0;
const BRICK_OWN = 1;
const BRICK_STALE = 2;

/** The shape of a volume in world meters (see `VfxShape`; a cylinder is a cone of equal radii). */
export interface VolumeShapeParams {
  type: 'sphere' | 'cylinder' | 'cone' | 'ring' | 'plume' | 'flame';
  center: Vec3Tuple;
  /**
   * Sphere: radius in x. Cylinder/cone/flame: foot radius in x, height in y, top/tip radius in z.
   * Ring: major radius in x, radial tube half-width in y, vertical half-height in z.
   * Plume: cap horizontal radius in x, stem height in y, cap vertical half-height in z.
   */
  extent: Vec3Tuple;
  /** Normalized. */
  up: Vec3Tuple;
  softness: number;
}

export interface VolumeGlowParams {
  gradient: readonly VfxGradientStop[];
  brightness: number;
  /** Scale of the temperature: the density at full scale and at the shape's centre height is 1. */
  temperature: number;
  heightFalloff: number;
  /** Quantizes temperature into discrete colour steps when >= 2; 0 is smooth. */
  steps: number;
}

/** How far a volume growing through connected air has come (see `VfxConnectivityGrowth`). */
export interface VolumeGrowthParams {
  /** Connectivity of the box's cells; its dims are the volume's. */
  data: ConnectivityFieldData;
  /** Distance from the seed the front has reached, and the width of its soft edge, in cells. */
  front: number;
  softness: number;
  /** Seconds since the effect started, and seconds a cell connected later takes to fade in. */
  age: number;
  fadeInSeconds: number;
}

/** One volume as the renderer draws it this frame. */
export interface VolumeRequest {
  /** Stable while the volume lives; a request with a new id is a new volume. */
  id: number;
  cellSize: number;
  /** Lowest corner of the box in cells of `cellSize` from the world's origin. */
  originCell: Vec3Tuple;
  /**
   * Cells of the box: at most 64 along each axis, or for a growing volume (cells of 0.1m only) at most
   * `GROWTH_SLOT_DIMS`. Fixed for the life of the volume.
   */
  dims: Vec3Tuple;
  shape: VolumeShapeParams;
  noise: {
    frequency: number;
    octaves: number;
    strength: number;
    offset: Vec3Tuple;
    warp: number;
    shapeWarp: number;
    shapeWarpScale: number;
    densityFloor: number;
  };
  seed: number;
  /** Scale of the density (the lifetime curve). */
  density: number;
  /** Extinction per meter at full density. */
  extinction: number;
  albedo: Vec3Tuple;
  /** Set for a volume that glows; it is then not lit by the scene. */
  glow: VolumeGlowParams | null;
  selfShadow: boolean;
  /** Set for a volume that grows through connected air; it takes a slot of the growth page. */
  growth?: VolumeGrowthParams | null;
}

/** A page of volumes with the work lists, brick occupancy bitmap and passes that update and draw them. */
interface PageSet {
  readonly page: VolumePage;
  readonly extinctionWork: Uint32Array;
  readonly lightingWork: Uint32Array;
  readonly extinctionWorkAttr: StorageBufferAttribute;
  readonly lightingWorkAttr: StorageBufferAttribute;
  readonly brickMask: Uint32Array;
  readonly brickMaskAttr: StorageBufferAttribute;
  brickMaskDirty: boolean;
  extinctionCount: number;
  lightingCount: number;
  extinctionPass: ComputeNode | null;
  lightingFromA: ComputeNode | null;
  lightingFromB: ComputeNode | null;
  raymarch: MeshBasicNodeMaterial | null;
}

/** The growth page: four large slots, and the connectivity of the volume in each. */
interface GrowthPage extends PageSet {
  readonly connectivity: StorageBufferAttribute;
  /**
   * Per slot and brick: whether its extinction may not be 0, so a brick leaving the volume gets emptied, and
   * whose it is (`BRICK_OWN` or `BRICK_STALE`).
   */
  readonly written: Uint8Array[];
  /** Version of the connectivity data each slot holds. */
  readonly uploaded: number[];
  readonly freeSlots: number[];
  /** Its passes are compiled; until then growing volumes wait. */
  ready: boolean;
}

interface VolumeState {
  request: VolumeRequest;
  /** Index of its parameters, its temperature ramp row and its box mesh. */
  index: number;
  /** Its cube of the atlas, or null in the growth page. */
  slot: VolumeSlot | null;
  /** Its slot of the growth page, or -1 in the atlas. */
  growthSlot: number;
  /** Lowest corner of its cells in its page. */
  offset: [number, number, number];
  bricks: [number, number, number];
  brickCount: number;
  extinctionDone: boolean;
  lightingDone: boolean;
  /** Its update was skipped for want of budget; it goes first next frame. */
  starved: boolean;
  /** Some of its box may hold smoke (see `setDrawBounds`). */
  drawn: boolean;
  lightingPhase: number;
  /** Whether the last completed lighting update had active emissive glow (used to flush once on cool-down). */
  wasGlowing: boolean;
  gradient: readonly VfxGradientStop[] | null;
  distance: number;
  readonly box: Box3;
}

const SHAPE_TYPE: Record<VolumeShapeParams['type'], number> = {
  sphere: 0,
  cylinder: 1,
  cone: 2,
  ring: 3,
  plume: 4,
  flame: 5,
};

/** Sets or clears one brick's occupancy bit in a page's `brickMask`; returns true if the word changed. */
function setBrickMaskBit(mask: Uint32Array, brickIndex: number, occupied: boolean): boolean {
  const word = brickIndex >>> 5;
  const bit = 1 << (brickIndex & 31);
  const prev = mask[word];
  const next = occupied ? (prev | bit) >>> 0 : (prev & ~bit) >>> 0;
  if (next === prev) return false;
  mask[word] = next;
  return true;
}

/**
 * Draws the effect volumes: cells of smoke, dust, fog and fire on a grid aligned with the world's voxels. Each
 * volume takes a cube of the volume atlas, or a growing one a slot of the growth page. Only bricks that
 * intersect the volume's active shape (or connectivity front) are dispatched, and raymarching skips unoccupied
 * bricks in one leap via a per-page brick bitmap. See `docs/vfx-plan.md`.
 */
export class VolumeRenderer {
  private readonly allocator = new VolumeAtlasAllocator();
  private readonly atlasBrickOwner = new Int32Array(ATLAS_BRICKS);
  private readonly states = new Map<number, VolumeState>();
  private readonly freeIndices: number[] = [];
  private requests: readonly VolumeRequest[] = [];
  private requestsDirty = false;

  private readonly paramsArray = new Float32Array(MAX_VOLUMES * VOLUME_PARAM_VEC4S * 4);
  private readonly paramsAttr = new StorageBufferAttribute(this.paramsArray, 4);
  private readonly gradientData = new Float32Array(VOLUME_GRADIENT_WIDTH * MAX_VOLUMES * 4);
  private readonly gradients = new DataTexture(
    this.gradientData,
    VOLUME_GRADIENT_WIDTH,
    MAX_VOLUMES,
    RGBAFormat,
    FloatType,
  );

  private readonly atlas: PageSet;
  private growth: GrowthPage | null = null;
  private readonly shared: VolumeShared;
  private readonly accumTarget: RenderTarget;
  private readonly guideTarget: RenderTarget;
  private readonly scene = new Scene();
  private readonly meshes: Mesh[] = [];
  private readonly boxGeometry = new BoxGeometry(1, 1, 1);

  private buildArgs: {
    ctx: LumenPassContext;
    cacheReadA: StorageBufferNode<'vec4'>;
    cacheReadB: StorageBufferNode<'vec4'>;
  } | null = null;
  private guideQuad: QuadMesh | null = null;
  private resolveQuad: QuadMesh | null = null;

  private halfResolution = false;
  private width = 1;
  private height = 1;
  private visibleCount = 0;

  constructor() {
    for (let i = MAX_VOLUMES - 1; i >= 0; i--) this.freeIndices.push(i);

    this.atlas = createPageSet(
      createPage(
        VOLUME_ATLAS_CELLS,
        VOLUME_ATLAS_CELLS,
        VOLUME_ATLAS_CELLS,
        64 * 3,
        ATLAS_BRICK_DIMS,
        'volume',
      ),
      ATLAS_BRICKS,
      ATLAS_BRICKS,
    );

    this.gradients.minFilter = NearestFilter;
    this.gradients.magFilter = NearestFilter;
    this.gradients.generateMipmaps = false;
    this.gradients.needsUpdate = true;

    this.accumTarget = new RenderTarget(1, 1, {
      count: 2,
      type: HalfFloatType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: false,
    });
    this.accumTarget.textures[0].name = 'front';
    this.accumTarget.textures[1].name = 'back';
    this.guideTarget = new RenderTarget(1, 1, {
      type: HalfFloatType,
      format: RGFormat,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: false,
    });
    this.guideTarget.texture.name = 'volumeGuide';

    this.shared = {
      params: storage(
        this.paramsAttr,
        'vec4',
        MAX_VOLUMES * VOLUME_PARAM_VEC4S,
      ).toReadOnly() as StorageBufferNode<'vec4'>,
      gradients: this.gradients,
      uSelfShadow: uniform(1),
      uAccumSize: uniform(new Vector2(1, 1)),
      uAccumScale: uniform(1),
      guide: this.guideTarget.texture,
    };

    const position = this.boxGeometry.getAttribute('position');
    const index = this.boxGeometry.getIndex();
    for (let i = 0; i < MAX_VOLUMES; i++) {
      const geometry = new BufferGeometry();
      geometry.setAttribute('position', position);
      if (index) geometry.setIndex(index);
      geometry.setAttribute(
        'aVolumeIndex',
        new BufferAttribute(new Float32Array(position.count).fill(i), 1),
      );
      const mesh = new Mesh(geometry);
      mesh.frustumCulled = false;
      mesh.visible = false;
      mesh.matrixAutoUpdate = true;
      this.meshes.push(mesh);
      this.scene.add(mesh);
    }
  }

  /** Replaces the volumes drawn from now on; they stay until the next call. */
  submit(requests: readonly VolumeRequest[]): void {
    this.requests = requests;
    this.requestsDirty = true;
  }

  get volumeCount(): number {
    return this.states.size;
  }

  /** Volumes drawn last frame. */
  get drawnCount(): number {
    return this.visibleCount;
  }

  setSelfShadow(enabled: boolean): void {
    this.shared.uSelfShadow.value = enabled ? 1 : 0;
  }

  /** Whether the volumes are marched at half the frame's resolution. */
  setHalfResolution(enabled: boolean): void {
    if (enabled === this.halfResolution) return;
    this.halfResolution = enabled;
    this.resize(this.width, this.height);
  }

  resize(width: number, height: number): void {
    this.width = width;
    this.height = height;
    const scale = this.halfResolution ? 2 : 1;
    const w = Math.max(1, Math.floor(width / scale));
    const h = Math.max(1, Math.floor(height / scale));
    this.shared.uAccumScale.value = scale;
    this.shared.uAccumSize.value.set(w, h);
    if (this.accumTarget.width !== 1 || this.states.size > 0) this.sizeTargets();
  }

  /** Builds the passes against a pipeline's pass context. */
  build(
    ctx: LumenPassContext,
    cacheReadA: StorageBufferNode<'vec4'>,
    cacheReadB: StorageBufferNode<'vec4'>,
  ): void {
    this.disposePasses();
    this.buildArgs = { ctx, cacheReadA, cacheReadB };
    this.buildPageSet(this.atlas, null);
    if (this.growth) this.buildPageSet(this.growth, this.growth.connectivity);
    for (const mesh of this.meshes) mesh.material = this.atlas.raymarch!;
    this.guideQuad = createVolumeGuideQuad(ctx, this.shared);
    this.resolveQuad = createVolumeResolveQuad(ctx, this.shared, this.accumTarget.textures);
  }

  /**
   * Works out the cells of the volumes that fit this frame's budget: extinction first, then lighting, which
   * reads the radiance cache last written (`cacheIsB`).
   */
  update(
    renderer: WebGPURenderer,
    camera: PerspectiveCamera,
    cacheIsB: boolean,
    timer: GpuPassTimer | null,
  ): void {
    if (this.requestsDirty) this.reconcile(renderer);
    if (this.states.size === 0) return;
    if (this.accumTarget.width === 1) this.sizeTargets();

    const cam = camera.getWorldPosition(_camera);
    const order: VolumeState[] = [];
    for (const state of this.states.values()) {
      state.box.getCenter(_center);
      state.distance = _center.distanceTo(cam);
      order.push(state);
    }
    order.sort((a, b) => Number(b.starved) - Number(a.starved) || a.distance - b.distance);

    const budget = {
      extinction: VOLUME_EXTINCTION_CELLS_PER_FRAME,
      lighting: VOLUME_LIGHTING_CELLS_PER_FRAME,
    };
    for (const set of [this.atlas, this.growth]) {
      if (!set) continue;
      set.extinctionCount = 0;
      set.lightingCount = 0;
    }
    for (const state of order) {
      if (state.growthSlot >= 0) {
        this.scheduleGrowing(state, budget);
        this.growthDrawBounds(state);
      } else {
        this.scheduleAtlas(state, budget);
        this.atlasDrawBounds(state);
      }
    }

    this.paramsAttr.needsUpdate = true;
    const sets = this.growth ? [this.atlas, this.growth] : [this.atlas];
    for (const set of sets) {
      if (set.brickMaskDirty) {
        set.brickMaskAttr.needsUpdate = true;
        set.brickMaskDirty = false;
      }
    }
    if (sets.some((set) => set.extinctionCount > 0)) timer?.mark('vfxExtinction');
    for (const set of sets) {
      if (set.extinctionCount === 0) continue;
      upload(set.extinctionWorkAttr, set.extinctionCount);
      renderer.compute(set.extinctionPass!, [
        set.extinctionCount * VOLUME_WORKGROUPS_PER_BRICK,
        1,
        1,
      ]);
    }
    if (sets.some((set) => set.lightingCount > 0)) timer?.mark('vfxLighting');
    for (const set of sets) {
      if (set.lightingCount === 0) continue;
      upload(set.lightingWorkAttr, set.lightingCount);
      renderer.compute((cacheIsB ? set.lightingFromB : set.lightingFromA)!, [
        set.lightingCount * VOLUME_WORKGROUPS_PER_BRICK,
        1,
        1,
      ]);
    }
  }

  /** Picks the volumes in view and orders their boxes far to near; true when there is one to draw. */
  prepareDraw(frustum: Frustum): boolean {
    const visible: VolumeState[] = [];
    for (const mesh of this.meshes) mesh.visible = false;
    for (const state of this.states.values()) {
      if (
        state.extinctionDone &&
        state.lightingDone &&
        state.drawn &&
        frustum.intersectsBox(state.box)
      ) {
        visible.push(state);
      }
    }
    visible.sort((a, b) => b.distance - a.distance);
    visible.forEach((state, order) => {
      const mesh = this.meshes[state.index];
      mesh.visible = true;
      mesh.renderOrder = order;
      mesh.material = (state.growthSlot >= 0 ? this.growth!.raymarch : this.atlas.raymarch)!;
      state.box.getCenter(mesh.position);
      state.box.getSize(mesh.scale);
    });
    this.visibleCount = visible.length;
    return visible.length > 0;
  }

  /**
   * Marches the volumes picked by `prepareDraw` against the composite's layers and writes the frame with them
   * laid over it into `hdrTarget`.
   */
  draw(renderer: WebGPURenderer, camera: PerspectiveCamera, hdrTarget: RenderTarget): void {
    const prevClearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(_clearColor);
    const autoClear = renderer.autoClear;
    const prevMrt = renderer.getMRT();
    renderer.setMRT(null);

    renderer.autoClear = false;
    renderer.setRenderTarget(this.guideTarget);
    renderer.render(this.guideQuad!, this.guideQuad!.camera);

    renderer.setRenderTarget(this.accumTarget);
    renderer.setClearColor(0x000000, 1);
    renderer.clear(true, false, false);
    renderer.render(this.scene, camera);

    renderer.setRenderTarget(hdrTarget);
    renderer.render(this.resolveQuad!, this.resolveQuad!.camera);

    renderer.autoClear = autoClear;
    renderer.setClearColor(_clearColor, prevClearAlpha);
    renderer.setMRT(prevMrt);
  }

  async compileAsync(
    renderer: WebGPURenderer,
    camera: PerspectiveCamera,
    hdrTarget: RenderTarget,
  ): Promise<void> {
    const atlas = this.atlas;
    await renderer.compileComputeAsync([
      atlas.extinctionPass!,
      atlas.lightingFromA!,
      atlas.lightingFromB!,
    ]);
    const prevTarget = renderer.getRenderTarget();
    try {
      renderer.setRenderTarget(this.guideTarget);
      await renderer.compileAsync(this.guideQuad!, this.guideQuad!.camera);
      renderer.setRenderTarget(this.accumTarget);
      const mesh = this.meshes[0];
      const wasVisible = mesh.visible;
      mesh.visible = true;
      await renderer.compileAsync(this.scene, camera);
      mesh.visible = wasVisible;
      renderer.setRenderTarget(hdrTarget);
      await renderer.compileAsync(this.resolveQuad!, this.resolveQuad!.camera);
    } finally {
      renderer.setRenderTarget(prevTarget);
    }
  }

  dispose(): void {
    this.disposePasses();
    for (const set of [this.atlas, this.growth]) {
      if (!set) continue;
      set.page.extinction.dispose();
      set.page.lighting.dispose();
    }
    this.gradients.dispose();
    this.accumTarget.dispose();
    this.guideTarget.dispose();
    for (const mesh of this.meshes) mesh.geometry.dispose();
    this.boxGeometry.dispose();
  }

  private sizeTargets(): void {
    const { x, y } = this.shared.uAccumSize.value;
    this.accumTarget.setSize(x, y);
    this.guideTarget.setSize(x, y);
  }

  private buildPageSet(set: PageSet, growth: StorageBufferAttribute | null): void {
    const { ctx, cacheReadA, cacheReadB } = this.buildArgs!;
    const capacity = set.extinctionWork.length;
    const extinctionWork = storage(
      set.extinctionWorkAttr,
      'uint',
      capacity,
    ).toReadOnly() as StorageBufferNode<'uint'>;
    const lightingWork = storage(
      set.lightingWorkAttr,
      'uint',
      capacity,
    ).toReadOnly() as StorageBufferNode<'uint'>;
    const brickMaskNode = storage(
      set.brickMaskAttr,
      'uint',
      set.brickMask.length,
    ).toReadOnly() as StorageBufferNode<'uint'>;
    const growthNode = growth
      ? (storage(growth, 'uint', growth.count).toReadOnly() as StorageBufferNode<'uint'>)
      : null;
    set.extinctionPass = computeKernel(
      createVolumeExtinctionComputeFn(ctx, this.shared, extinctionWork, set.page, growthNode)(),
      VOLUME_WORKGROUP_SIZE,
    );
    set.lightingFromA = computeKernel(
      createVolumeLightingComputeFn(ctx, cacheReadA, this.shared, lightingWork, set.page)(),
      VOLUME_WORKGROUP_SIZE,
    );
    set.lightingFromB = computeKernel(
      createVolumeLightingComputeFn(ctx, cacheReadB, this.shared, lightingWork, set.page)(),
      VOLUME_WORKGROUP_SIZE,
    );
    set.raymarch = createVolumeRaymarchMaterial(ctx, this.shared, set.page, brickMaskNode);
  }

  /**
   * Creates the growth page the first time a growing volume asks for it, and compiles its compute passes
   * without holding up the frame; growing volumes wait until they are ready.
   */
  private ensureGrowthPage(renderer: WebGPURenderer): boolean {
    if (this.growth) return this.growth.ready;
    const [sx, sy, sz] = GROWTH_SLOT_DIMS;
    const page = createPage(
      sx * GROWTH_PAGE_SLOTS_X,
      sy,
      sz * GROWTH_PAGE_SLOTS_Z,
      sx + sy + sz,
      GROWTH_PAGE_BRICK_DIMS,
      'growthVolume',
    );
    const set = createPageSet(page, GROWTH_SLOT_COUNT * GROWTH_SLOT_BRICKS, GROWTH_PAGE_BRICKS);
    const growth: GrowthPage = {
      ...set,
      connectivity: new StorageBufferAttribute(
        new Uint32Array(GROWTH_SLOT_COUNT * GROWTH_SLOT_CELLS),
        1,
      ),
      written: Array.from({ length: GROWTH_SLOT_COUNT }, () => new Uint8Array(GROWTH_SLOT_BRICKS)),
      uploaded: new Array<number>(GROWTH_SLOT_COUNT).fill(-1),
      freeSlots: Array.from({ length: GROWTH_SLOT_COUNT }, (_, i) => GROWTH_SLOT_COUNT - 1 - i),
      ready: false,
    };
    this.growth = growth;
    if (!this.buildArgs) return false;
    this.buildPageSet(growth, growth.connectivity);
    const compute = renderer.compileComputeAsync([
      growth.extinctionPass!,
      growth.lightingFromA!,
      growth.lightingFromB!,
    ]);
    void compute.then(
      () => {
        growth.ready = true;
        this.requestsDirty = true;
      },
      (err: unknown) => console.error('Growth volume passes failed to compile', err),
    );
    return false;
  }

  /** Brings the live volumes in line with the last requests and packs their parameters. */
  private reconcile(renderer: WebGPURenderer): void {
    this.requestsDirty = false;
    const wanted = new Set<number>();
    for (const request of this.requests) wanted.add(request.id);
    for (const [id, state] of this.states) {
      if (wanted.has(id)) continue;
      if (state.slot) {
        this.clearAtlasMaskFor(state);
        this.allocator.release(state.slot);
      }
      if (state.growthSlot >= 0) {
        this.clearGrowthMaskFor(state.growthSlot);
        this.growth!.freeSlots.push(state.growthSlot);
      }
      this.freeIndices.push(state.index);
      this.states.delete(id);
    }
    for (const request of this.requests) {
      let state = this.states.get(request.id);
      if (!state) {
        state = this.allocate(request, renderer) ?? undefined;
        if (!state) continue;
        this.states.set(request.id, state);
      }
      state.request = request;
      this.pack(state);
    }
  }

  private clearAtlasMaskFor(state: VolumeState): void {
    const [bx, by, bz] = state.bricks;
    for (let z = 0; z < bz; z++) {
      for (let y = 0; y < by; y++) {
        for (let x = 0; x < bx; x++) {
          const pIdx = atlasPageBrickIndex(state.offset, x, y, z);
          if (this.atlasBrickOwner[pIdx] !== 0) this.atlasBrickOwner[pIdx] = -1;
          if (setBrickMaskBit(this.atlas.brickMask, pIdx, false)) this.atlas.brickMaskDirty = true;
        }
      }
    }
  }

  private clearGrowthMaskFor(slot: number): void {
    const growth = this.growth;
    if (!growth) return;
    const [gx, gy, gz] = GROWTH_BRICK_DIMS;
    for (let z = 0; z < gz; z++) {
      for (let y = 0; y < gy; y++) {
        for (let x = 0; x < gx; x++) {
          const pIdx = growthPageBrickIndex(slot, x, y, z);
          if (setBrickMaskBit(growth.brickMask, pIdx, false)) growth.brickMaskDirty = true;
        }
      }
    }
  }

  private allocate(request: VolumeRequest, renderer: WebGPURenderer): VolumeState | null {
    if (this.freeIndices.length === 0) return null;
    const dims = request.dims.map((d) => Math.max(1, Math.round(d))) as [number, number, number];
    let slot: VolumeSlot | null = null;
    let growthSlot = -1;
    let offset: [number, number, number];
    if (request.growth) {
      if (dims.some((d, a) => d > GROWTH_SLOT_DIMS[a])) return null;
      if (!this.ensureGrowthPage(renderer)) return null;
      const free = this.growth!.freeSlots.pop();
      if (free === undefined) return null;
      growthSlot = free;
      const written = this.growth!.written[free];
      for (let s = 0; s < written.length; s++)
        if (written[s] !== BRICK_EMPTY) written[s] = BRICK_STALE;
      offset = [
        (free % GROWTH_PAGE_SLOTS_X) * GROWTH_SLOT_DIMS[0],
        0,
        Math.floor(free / GROWTH_PAGE_SLOTS_X) * GROWTH_SLOT_DIMS[2],
      ];
    } else {
      const size = slotSizeFor(dims);
      if (size === null) return null;
      slot = this.allocator.allocate(size);
      if (!slot) return null;
      offset = [slot.x, slot.y, slot.z];
    }
    const index = this.freeIndices.pop()!;
    const bricks: [number, number, number] = [
      Math.ceil(dims[0] / VOLUME_BRICK_CELLS),
      Math.ceil(dims[1] / VOLUME_BRICK_CELLS),
      Math.ceil(dims[2] / VOLUME_BRICK_CELLS),
    ];
    return {
      request,
      index,
      slot,
      growthSlot,
      offset,
      bricks,
      brickCount: bricks[0] * bricks[1] * bricks[2],
      extinctionDone: false,
      lightingDone: false,
      starved: false,
      drawn: false,
      lightingPhase: 0,
      wasGlowing: false,
      gradient: null,
      distance: 0,
      box: new Box3(
        new Vector3(...request.originCell).multiplyScalar(request.cellSize),
        new Vector3(...request.originCell)
          .add(new Vector3(...dims))
          .multiplyScalar(request.cellSize),
      ),
    };
  }

  private pack(state: VolumeState): void {
    const r = state.request;
    const o = state.index * VOLUME_PARAM_VEC4S * 4;
    const p = this.paramsArray;
    const set = (vec: number, x: number, y: number, z: number, w: number) => {
      const at = o + vec * 4;
      p[at] = x;
      p[at + 1] = y;
      p[at + 2] = z;
      p[at + 3] = w;
    };
    const [ox, oy, oz] = r.originCell;
    const [dx, dy, dz] = r.dims;
    set(0, ox, oy, oz, r.cellSize);
    set(1, dx, dy, dz, Math.max(1, Math.round(0.1 / r.cellSize)));
    set(2, state.offset[0], state.offset[1], state.offset[2], SHAPE_TYPE[r.shape.type]);
    const extent =
      r.shape.type === 'cylinder'
        ? [r.shape.extent[0], r.shape.extent[1], r.shape.extent[0]]
        : r.shape.extent;
    set(3, r.shape.center[0], r.shape.center[1], r.shape.center[2], r.shape.softness);
    set(4, extent[0], extent[1], extent[2], r.density);
    set(5, r.shape.up[0], r.shape.up[1], r.shape.up[2], Math.max(1e-4, r.extinction));
    set(6, r.noise.offset[0], r.noise.offset[1], r.noise.offset[2], r.noise.frequency);
    const glow = r.glow;
    set(
      7,
      r.noise.strength,
      Math.max(1, Math.min(5, Math.round(r.noise.octaves))),
      (r.seed >>> 0) & 0xffffff,
      glow ? state.index : -1,
    );
    set(8, r.albedo[0], r.albedo[1], r.albedo[2], glow ? glow.brightness : 0);
    set(
      9,
      glow ? glow.temperature : 0,
      glow ? glow.heightFalloff : 0,
      r.selfShadow ? 1 : 0,
      glow ? glow.steps : 0,
    );
    const growth = r.growth;
    set(
      10,
      growth ? growth.front : 0,
      growth ? growth.softness : 0,
      growth ? growth.age : 0,
      growth ? growth.fadeInSeconds : 0,
    );
    // Keep noiseWarp in v11.w and densityFloor in v12.w; drawLo/drawHi live in v11.xyz / v12.xyz
    p[o + 11 * 4 + 3] = Math.max(0, r.noise.warp);
    p[o + 12 * 4 + 3] = Math.min(0.95, Math.max(0, r.noise.densityFloor));
    set(13, Math.max(0, r.noise.shapeWarp), Math.max(0.1, r.noise.shapeWarpScale), 0, 0);

    if (glow && glow.gradient !== state.gradient) {
      state.gradient = glow.gradient;
      const row = state.index * VOLUME_GRADIENT_WIDTH * 4;
      for (let i = 0; i < VOLUME_GRADIENT_WIDTH; i++) {
        evaluateGradient(glow.gradient, i / (VOLUME_GRADIENT_WIDTH - 1), _color);
        this.gradientData.set([_color[0], _color[1], _color[2], 1], row + i * 4);
      }
      this.gradients.needsUpdate = true;
    }
    if (growth && state.growthSlot >= 0) this.uploadConnectivity(state, growth.data);
  }

  /**
   * Sets the part of a volume's box that is drawn, in its cells (`hi` exclusive), preserving `v11.w` and
   * `v12.w` (`noiseWarp` and `densityFloor`).
   */
  private setDrawBounds(state: VolumeState, lo: readonly number[], hi: readonly number[]): void {
    const r = state.request;
    const o = state.index * VOLUME_PARAM_VEC4S * 4;
    const p = this.paramsArray;
    p[o + 11 * 4] = lo[0];
    p[o + 11 * 4 + 1] = lo[1];
    p[o + 11 * 4 + 2] = lo[2];
    p[o + 12 * 4] = hi[0];
    p[o + 12 * 4 + 1] = hi[1];
    p[o + 12 * 4 + 2] = hi[2];
    const [ox, oy, oz] = r.originCell;
    state.box.min.set(ox + lo[0], oy + lo[1], oz + lo[2]).multiplyScalar(r.cellSize);
    state.box.max.set(ox + hi[0], oy + hi[1], oz + hi[2]).multiplyScalar(r.cellSize);
    state.drawn = hi[0] > lo[0] && hi[1] > lo[1] && hi[2] > lo[2];
  }

  /** Draws an atlas volume over the tight intersection of its owned bricks and its active shape bounds. */
  private atlasDrawBounds(state: VolumeState): void {
    const [bx, by, bz] = state.bricks;
    const id = state.request.id;
    _lo.fill(Number.POSITIVE_INFINITY);
    _hi.fill(0);
    for (let z = 0; z < bz; z++) {
      for (let y = 0; y < by; y++) {
        for (let x = 0; x < bx; x++) {
          if (this.atlasBrickOwner[atlasPageBrickIndex(state.offset, x, y, z)] !== id) continue;
          if (x < _lo[0]) _lo[0] = x;
          if (y < _lo[1]) _lo[1] = y;
          if (z < _lo[2]) _lo[2] = z;
          if (x + 1 > _hi[0]) _hi[0] = x + 1;
          if (y + 1 > _hi[1]) _hi[1] = y + 1;
          if (z + 1 > _hi[2]) _hi[2] = z + 1;
        }
      }
    }
    if (_lo[0] === Number.POSITIVE_INFINITY) {
      this.clearDrawBounds(state);
      return;
    }
    shapeCells(state.request, _shapeLo, _shapeHi);
    const dims = state.request.dims;
    for (let a = 0; a < 3; a++) {
      const bLo = _lo[a] * VOLUME_BRICK_CELLS;
      const bHi = Math.min(dims[a], _hi[a] * VOLUME_BRICK_CELLS);
      _lo[a] = Math.max(bLo, _shapeLo[a]);
      _hi[a] = Math.min(bHi, _shapeHi[a]);
      if (_hi[a] < _lo[a]) _hi[a] = _lo[a];
    }
    this.setDrawBounds(state, _lo, _hi);
  }

  /** Draws a growing volume over the bricks it has written. */
  private growthDrawBounds(state: VolumeState): void {
    const written = this.growth!.written[state.growthSlot];
    const [gx, gy] = GROWTH_BRICK_DIMS;
    _lo.fill(Number.POSITIVE_INFINITY);
    _hi.fill(0);
    for (let s = 0; s < written.length; s++) {
      if (written[s] !== BRICK_OWN) continue;
      const x = s % gx;
      const y = Math.floor(s / gx) % gy;
      const z = Math.floor(s / (gx * gy));
      _lo[0] = Math.min(_lo[0], x);
      _lo[1] = Math.min(_lo[1], y);
      _lo[2] = Math.min(_lo[2], z);
      _hi[0] = Math.max(_hi[0], x + 1);
      _hi[1] = Math.max(_hi[1], y + 1);
      _hi[2] = Math.max(_hi[2], z + 1);
    }
    if (_lo[0] === Number.POSITIVE_INFINITY) {
      this.clearDrawBounds(state);
      return;
    }
    const dims = state.request.dims;
    for (let a = 0; a < 3; a++) {
      _hi[a] = Math.min(dims[a], _hi[a] * VOLUME_BRICK_CELLS);
      _lo[a] = Math.min(_hi[a], _lo[a] * VOLUME_BRICK_CELLS);
    }
    this.setDrawBounds(state, _lo, _hi);
  }

  private clearDrawBounds(state: VolumeState): void {
    const o = state.index * VOLUME_PARAM_VEC4S * 4;
    const p = this.paramsArray;
    p[o + 11 * 4] = 0;
    p[o + 11 * 4 + 1] = 0;
    p[o + 11 * 4 + 2] = 0;
    p[o + 12 * 4] = 0;
    p[o + 12 * 4 + 1] = 0;
    p[o + 12 * 4 + 2] = 0;
    state.drawn = false;
  }

  /** Copies a growing volume's connectivity into its slot when it changed. */
  private uploadConnectivity(state: VolumeState, data: ConnectivityFieldData): void {
    const growth = this.growth!;
    const slot = state.growthSlot;
    if (growth.uploaded[slot] === data.version) return;
    growth.uploaded[slot] = data.version;
    const target = growth.connectivity.array as Uint32Array;
    const base = slot * GROWTH_SLOT_CELLS;
    const [nx, ny, nz] = state.request.dims;
    const [sx, sy] = GROWTH_SLOT_DIMS;
    if (nx === sx && ny === sy && nz === GROWTH_SLOT_DIMS[2]) {
      target.set(data.cells, base);
    } else {
      target.fill(CONNECTIVITY_UNREACHED, base, base + GROWTH_SLOT_CELLS);
      for (let z = 0; z < nz; z++) {
        for (let y = 0; y < ny; y++) {
          const from = (z * ny + y) * nx;
          target.set(data.cells.subarray(from, from + nx), base + (z * sy + y) * sx);
        }
      }
    }
    growth.connectivity.addUpdateRange(base, GROWTH_SLOT_CELLS);
    growth.connectivity.needsUpdate = true;
  }

  /**
   * Puts an atlas volume's shape-intersecting bricks on this frame's work lists. Each brick tracks which volume
   * owns it, matching the growth page's safety: newly entered bricks compute both extinction and lighting in
   * the same frame (never showing stale lighting from an earlier tenant), while bricks the shape has left are
   * emptied and unmarked in the occupancy bitmap.
   */
  private scheduleAtlas(
    state: VolumeState,
    budget: { extinction: number; lighting: number },
  ): void {
    const set = this.atlas;
    const r = state.request;
    const id = r.id;
    const [bx, by, bz] = state.bricks;
    const hasDensity = r.density > 0;

    _clears.length = 0;
    _kept.length = 0;
    _fresh.length = 0;

    for (let z = 0; z < bz; z++) {
      for (let y = 0; y < by; y++) {
        for (let x = 0; x < bx; x++) {
          const pIdx = atlasPageBrickIndex(state.offset, x, y, z);
          const owner = this.atlasBrickOwner[pIdx];
          const active = hasDensity && brickIntersectsShape(r, x, y, z);
          const local = packLocalBrick(x, y, z);
          if (active) {
            if (owner === id) _kept.push(local);
            else _fresh.push(local);
          } else if (owner !== 0) {
            _clears.push(local);
          }
        }
      }
    }

    let starved = false;
    const freshCells = _fresh.length * CELLS_PER_BRICK;
    if (freshCells > 0) {
      if (freshCells <= budget.extinction && freshCells <= budget.lighting) {
        budget.extinction -= freshCells;
        budget.lighting -= freshCells;
        for (const local of _fresh) {
          const x = local & 31;
          const y = (local >>> 5) & 31;
          const z = (local >>> 10) & 31;
          const pIdx = atlasPageBrickIndex(state.offset, x, y, z);
          this.atlasBrickOwner[pIdx] = id;
          if (setBrickMaskBit(set.brickMask, pIdx, true)) set.brickMaskDirty = true;
          const entry = packBrick(state.index, x, y, z, false);
          set.extinctionWork[set.extinctionCount++] = entry;
          set.lightingWork[set.lightingCount++] = entry;
        }
      } else {
        starved = true;
        // Stale bricks that couldn't be taken yet are cleared instead of left dirty
        for (const local of _fresh) {
          const x = local & 31;
          const y = (local >>> 5) & 31;
          const z = (local >>> 10) & 31;
          const pIdx = atlasPageBrickIndex(state.offset, x, y, z);
          if (this.atlasBrickOwner[pIdx] !== 0) _clears.push(local);
        }
      }
    }

    const activelyGlowing =
      r.glow !== null && r.glow.temperature > 1e-4 && r.glow.brightness > 1e-4;
    const forceFullLight = activelyGlowing || state.wasGlowing;
    const rotate = !forceFullLight && _kept.length > LIGHTING_ROTATION_MIN_BRICKS;
    let keptLit = 0;
    for (let i = 0; i < _kept.length; i++) {
      if (!rotate || (i & 3) === state.lightingPhase) keptLit++;
    }
    const required = (_clears.length + _kept.length) * CELLS_PER_BRICK;
    const litCells = keptLit * CELLS_PER_BRICK;
    if (required > budget.extinction || (forceFullLight && litCells > budget.lighting)) {
      state.starved = true;
      return;
    }

    budget.extinction -= required;
    for (const local of _clears) {
      const x = local & 31;
      const y = (local >>> 5) & 31;
      const z = (local >>> 10) & 31;
      const pIdx = atlasPageBrickIndex(state.offset, x, y, z);
      this.atlasBrickOwner[pIdx] = 0;
      if (setBrickMaskBit(set.brickMask, pIdx, false)) set.brickMaskDirty = true;
      set.extinctionWork[set.extinctionCount++] = packBrick(state.index, x, y, z, true);
    }
    for (const local of _kept) {
      const x = local & 31;
      const y = (local >>> 5) & 31;
      const z = (local >>> 10) & 31;
      set.extinctionWork[set.extinctionCount++] = packBrick(state.index, x, y, z, false);
    }

    if (litCells <= budget.lighting) {
      budget.lighting -= litCells;
      for (let i = 0; i < _kept.length; i++) {
        if (rotate && (i & 3) !== state.lightingPhase) continue;
        const local = _kept[i];
        const x = local & 31;
        const y = (local >>> 5) & 31;
        const z = (local >>> 10) & 31;
        set.lightingWork[set.lightingCount++] = packBrick(state.index, x, y, z, false);
      }
      if (rotate) state.lightingPhase = (state.lightingPhase + 1) & 3;
      state.wasGlowing = activelyGlowing;
    } else {
      starved = true;
    }

    state.starved = starved;
    state.extinctionDone = true;
    state.lightingDone = true;
  }

  /**
   * Puts a growing volume's active bricks on this frame's work lists: those with a cell the front has reached.
   * Keeps the growth page's brick occupancy bitmap synchronized for raymarch empty-brick skipping.
   */
  private scheduleGrowing(
    state: VolumeState,
    budget: { extinction: number; lighting: number },
  ): void {
    const growth = this.growth!;
    const params = state.request.growth!;
    const slot = state.growthSlot;
    const written = growth.written[slot];
    const brickMin = params.data.brickMin;
    const frontUnits = params.front * CONNECTIVITY_UNITS_PER_CELL;
    const [bx, by, bz] = state.bricks;
    const [gx, gy, gz] = GROWTH_BRICK_DIMS;
    _clears.length = 0;
    _kept.length = 0;
    _fresh.length = 0;
    for (let z = 0, s = 0; z < gz; z++) {
      for (let y = 0; y < gy; y++) {
        for (let x = 0; x < gx; x++, s++) {
          let active = false;
          if (x < bx && y < by && z < bz) {
            const min = brickMin[x + bx * (y + by * z)];
            active = min !== CONNECTIVITY_UNREACHED && min < frontUnits;
          }
          if (active) (written[s] === BRICK_OWN ? _kept : _fresh).push(s);
          else if (written[s] !== BRICK_EMPTY) _clears.push(s);
        }
      }
    }

    let starved = false;
    const freshCells = _fresh.length * CELLS_PER_BRICK;
    if (freshCells > 0) {
      if (freshCells <= budget.extinction && freshCells <= budget.lighting) {
        budget.extinction -= freshCells;
        budget.lighting -= freshCells;
        for (const s of _fresh) {
          written[s] = BRICK_OWN;
          const x = s % gx;
          const y = Math.floor(s / gx) % gy;
          const z = Math.floor(s / (gx * gy));
          if (setBrickMaskBit(growth.brickMask, growthPageBrickIndex(slot, x, y, z), true)) {
            growth.brickMaskDirty = true;
          }
          const entry = packBrick(state.index, x, y, z, false);
          growth.extinctionWork[growth.extinctionCount++] = entry;
          growth.lightingWork[growth.lightingCount++] = entry;
        }
      } else {
        starved = true;
        for (const s of _fresh) if (written[s] === BRICK_STALE) _clears.push(s);
      }
    }

    const glows = state.request.glow !== null;
    const rotate = !glows && _kept.length > LIGHTING_ROTATION_MIN_BRICKS;
    let keptLit = 0;
    for (const s of _kept) if (!rotate || (s & 3) === state.lightingPhase) keptLit++;
    const required = (_clears.length + _kept.length) * CELLS_PER_BRICK;
    const litCells = keptLit * CELLS_PER_BRICK;
    if (required > budget.extinction || (glows && litCells > budget.lighting)) {
      state.starved = true;
      return;
    }
    budget.extinction -= required;
    for (const s of _clears) {
      written[s] = BRICK_EMPTY;
      const x = s % gx;
      const y = Math.floor(s / gx) % gy;
      const z = Math.floor(s / (gx * gy));
      if (setBrickMaskBit(growth.brickMask, growthPageBrickIndex(slot, x, y, z), false)) {
        growth.brickMaskDirty = true;
      }
      growth.extinctionWork[growth.extinctionCount++] = packBrick(state.index, x, y, z, true);
    }
    for (const s of _kept) {
      growth.extinctionWork[growth.extinctionCount++] = workEntry(state.index, s, false);
    }
    if (litCells <= budget.lighting) {
      budget.lighting -= litCells;
      for (const s of _kept) {
        if (rotate && (s & 3) !== state.lightingPhase) continue;
        growth.lightingWork[growth.lightingCount++] = workEntry(state.index, s, false);
      }
      if (rotate) state.lightingPhase = (state.lightingPhase + 1) & 3;
    } else {
      starved = true;
    }
    state.starved = starved;
    state.extinctionDone = true;
    state.lightingDone = true;
  }

  private disposePasses(): void {
    for (const set of [this.atlas, this.growth]) {
      if (!set) continue;
      set.extinctionPass?.dispose();
      set.lightingFromA?.dispose();
      set.lightingFromB?.dispose();
      set.raymarch?.dispose();
      set.extinctionPass = null;
      set.lightingFromA = null;
      set.lightingFromB = null;
      set.raymarch = null;
    }
    for (const quad of [this.guideQuad, this.resolveQuad]) {
      if (!quad) continue;
      (quad.material as MeshBasicNodeMaterial).dispose();
      quad.dispose();
    }
    this.guideQuad = null;
    this.resolveQuad = null;
  }
}

function createPage(
  width: number,
  height: number,
  depth: number,
  maxRaySteps: number,
  brickDims: readonly [number, number, number],
  name: string,
): VolumePage {
  const extinction = new Storage3DTexture(width, height, depth);
  extinction.format = RedFormat;
  extinction.type = FloatType;
  const lighting = new Storage3DTexture(width, height, depth);
  lighting.format = RGBAFormat;
  lighting.type = HalfFloatType;
  for (const tex of [extinction, lighting]) {
    tex.minFilter = NearestFilter;
    tex.magFilter = NearestFilter;
    tex.generateMipmaps = false;
  }
  extinction.name = `${name}Extinction`;
  lighting.name = `${name}Lighting`;
  return { extinction, lighting, maxRaySteps, brickDims };
}

function createPageSet(page: VolumePage, capacity: number, totalBricks: number): PageSet {
  const extinctionWork = new Uint32Array(capacity);
  const lightingWork = new Uint32Array(capacity);
  const brickMask = new Uint32Array(Math.ceil(totalBricks / 32));
  return {
    page,
    extinctionWork,
    lightingWork,
    extinctionWorkAttr: new StorageBufferAttribute(extinctionWork, 1),
    lightingWorkAttr: new StorageBufferAttribute(lightingWork, 1),
    brickMask,
    brickMaskAttr: new StorageBufferAttribute(brickMask, 1),
    brickMaskDirty: true,
    extinctionCount: 0,
    lightingCount: 0,
    extinctionPass: null,
    lightingFromA: null,
    lightingFromB: null,
    raymarch: null,
  };
}

function atlasPageBrickIndex(
  offset: readonly [number, number, number],
  x: number,
  y: number,
  z: number,
): number {
  const px = (offset[0] >>> 3) + x;
  const py = (offset[1] >>> 3) + y;
  const pz = (offset[2] >>> 3) + z;
  return px + ATLAS_BRICKS_PER_SIDE * (py + ATLAS_BRICKS_PER_SIDE * pz);
}

function growthPageBrickIndex(slot: number, x: number, y: number, z: number): number {
  const sx = (slot % GROWTH_PAGE_SLOTS_X) * GROWTH_BRICK_DIMS[0] + x;
  const sz = Math.floor(slot / GROWTH_PAGE_SLOTS_X) * GROWTH_BRICK_DIMS[2] + z;
  return sx + GROWTH_PAGE_BRICK_DIMS[0] * (y + GROWTH_PAGE_BRICK_DIMS[1] * sz);
}

function packLocalBrick(x: number, y: number, z: number): number {
  return x | (y << 5) | (z << 10);
}

/** Work list entry of the brick with linear index `s` in a growth slot. */
function workEntry(index: number, s: number, clear: boolean): number {
  const [gx, gy] = GROWTH_BRICK_DIMS;
  const x = s % gx;
  const y = Math.floor(s / gx) % gy;
  const z = Math.floor(s / (gx * gy));
  return packBrick(index, x, y, z, clear);
}

function packBrick(index: number, x: number, y: number, z: number, clear: boolean): number {
  return (
    (index |
      (x << VOLUME_WORK_BRICK_SHIFT) |
      (y << (VOLUME_WORK_BRICK_SHIFT + VOLUME_WORK_BRICK_BITS)) |
      (z << (VOLUME_WORK_BRICK_SHIFT + 2 * VOLUME_WORK_BRICK_BITS)) |
      (clear ? VOLUME_WORK_CLEAR_FLAG : 0)) >>>
    0
  );
}

function upload(attr: StorageBufferAttribute, count: number): void {
  attr.clearUpdateRanges();
  attr.addUpdateRange(0, count);
  attr.needsUpdate = true;
}

const _center = new Vector3();
const _camera = new Vector3();
const _clearColor = new Color();
const _color: [number, number, number] = [0, 0, 0];
const _lo = [0, 0, 0];
const _hi = [0, 0, 0];
const _shapeLo = [0, 0, 0];
const _shapeHi = [0, 0, 0];

/** Conservative outward expansion (meters) from `shapeWarp`, including flame and pointed-cone tip whip. */
function shapeWarpPad(r: VolumeRequest): number {
  const sw = Math.max(0, r.noise.shapeWarp);
  if (r.shape.type === 'flame') return sw * 1.55 + r.shape.extent[0] * 0.45;
  if (sw <= 0) return 0;
  const pointedCone = r.shape.type === 'cone' && r.shape.extent[2] < r.shape.extent[0] * 0.35;
  return sw * (pointedCone ? 1.4 : 1.05);
}

/**
 * The cells of a volume's box its shape reaches (`hi` exclusive), none when it has no density: padded by
 * `shapeWarp` so outward-displaced cauliflower lobes and flame tongues are never clipped.
 */
export function shapeCells(r: VolumeRequest, lo: number[], hi: number[]): void {
  const { type, center, extent, up } = r.shape;
  const [ux, uy, uz] = up;
  const pad = shapeWarpPad(r);
  if (type === 'ring') {
    const outerR = extent[0] + extent[1] + pad;
    const halfH = (extent[2] > 0 ? extent[2] : extent[1]) + pad;
    for (let a = 0; a < 3; a++) {
      const ua = a === 0 ? ux : a === 1 ? uy : uz;
      const reach = Math.sqrt(Math.max(0, 1 - ua * ua)) * outerR + Math.abs(ua) * halfH;
      const min = (center[a] - reach) / r.cellSize - r.originCell[a];
      const max = (center[a] + reach) / r.cellSize - r.originCell[a];
      const size = Math.round(r.dims[a]);
      lo[a] = Math.min(size, Math.max(0, Math.floor(min)));
      hi[a] = r.density > 0 ? Math.min(size, Math.max(lo[a], Math.ceil(max))) : lo[a];
    }
    return;
  }
  if (type === 'plume') {
    const capR = extent[0] + pad;
    const stemH = extent[1];
    const capH = (extent[2] > 0 ? extent[2] : extent[0] * 0.55) + pad;
    for (let a = 0; a < 3; a++) {
      const ua = a === 0 ? ux : a === 1 ? uy : uz;
      const bot = center[a] - ua * pad;
      const top = center[a] + ua * (stemH + capH);
      const min = (Math.min(bot, top) - capR) / r.cellSize - r.originCell[a];
      const max = (Math.max(bot, top) + capR) / r.cellSize - r.originCell[a];
      const size = Math.round(r.dims[a]);
      lo[a] = Math.min(size, Math.max(0, Math.floor(min)));
      hi[a] = r.density > 0 ? Math.min(size, Math.max(lo[a], Math.ceil(max))) : lo[a];
    }
    return;
  }
  const radius =
    (type === 'cone' || type === 'flame' ? Math.max(extent[0], extent[2]) : extent[0]) + pad;
  const height = type === 'sphere' ? 0 : type === 'flame' ? extent[1] * 1.25 : extent[1];
  for (let a = 0; a < 3; a++) {
    const ua = a === 0 ? ux : a === 1 ? uy : uz;
    const bot = center[a] - (type === 'sphere' ? 0 : ua * pad);
    const top = center[a] + ua * (height + (type === 'sphere' ? 0 : pad));
    const min = (Math.min(bot, top) - radius) / r.cellSize - r.originCell[a];
    const max = (Math.max(bot, top) + radius) / r.cellSize - r.originCell[a];
    const size = Math.round(r.dims[a]);
    lo[a] = Math.min(size, Math.max(0, Math.floor(min)));
    hi[a] = r.density > 0 ? Math.min(size, Math.max(lo[a], Math.ceil(max))) : lo[a];
  }
}

/**
 * Conservative intersection test between a volume's local 8x8x8 brick `(bx, by, bz)` and the active shape
 * (including `shapeWarp` expansion). Rejects empty corner bricks of spheres, cones, rings and plumes.
 */
export function brickIntersectsShape(
  r: VolumeRequest,
  bx: number,
  by: number,
  bz: number,
): boolean {
  if (r.density <= 0) return false;
  const c = r.cellSize;
  const x0 = (r.originCell[0] + bx * VOLUME_BRICK_CELLS) * c;
  const y0 = (r.originCell[1] + by * VOLUME_BRICK_CELLS) * c;
  const z0 = (r.originCell[2] + bz * VOLUME_BRICK_CELLS) * c;
  const x1 = (r.originCell[0] + Math.min(r.dims[0], (bx + 1) * VOLUME_BRICK_CELLS)) * c;
  const y1 = (r.originCell[1] + Math.min(r.dims[1], (by + 1) * VOLUME_BRICK_CELLS)) * c;
  const z1 = (r.originCell[2] + Math.min(r.dims[2], (bz + 1) * VOLUME_BRICK_CELLS)) * c;

  const { type, center, extent, up } = r.shape;
  const [cx, cy, cz] = center;
  const pad = shapeWarpPad(r);

  if (type === 'sphere') {
    const rad = extent[0] + pad;
    if (rad <= 0) return false;
    const px = Math.min(x1, Math.max(x0, cx));
    const py = Math.min(y1, Math.max(y0, cy));
    const pz = Math.min(z1, Math.max(z0, cz));
    const dx = px - cx;
    const dy = py - cy;
    const dz = pz - cz;
    return dx * dx + dy * dy + dz * dz < rad * rad;
  }

  const [ux, uy, uz] = up;
  const midX = (x0 + x1) * 0.5 - cx;
  const midY = (y0 + y1) * 0.5 - cy;
  const midZ = (z0 + z1) * 0.5 - cz;
  const hx = (x1 - x0) * 0.5;
  const hy = (y1 - y0) * 0.5;
  const hz = (z1 - z0) * 0.5;
  const projMid = midX * ux + midY * uy + midZ * uz;
  const projRad = hx * Math.abs(ux) + hy * Math.abs(uy) + hz * Math.abs(uz);
  const alongMin = projMid - projRad;
  const alongMax = projMid + projRad;

  // Conservative supporting-plane lower bound on the radial distance from any point in the brick AABB
  // to the shape axis `c + t * up`: guaranteed never to underestimate intersection for tilted axes.
  const withinAxisRadius = (maxRadius: number): boolean => {
    const perpX = midX - ux * projMid;
    const perpY = midY - uy * projMid;
    const perpZ = midZ - uz * projMid;
    const perpLen = Math.hypot(perpX, perpY, perpZ);
    if (perpLen <= 1e-6) return true;
    const support = (hx * Math.abs(perpX) + hy * Math.abs(perpY) + hz * Math.abs(perpZ)) / perpLen;
    return perpLen - support <= maxRadius;
  };

  if (type === 'ring') {
    const major = extent[0];
    const tubeR = extent[1] + pad;
    const tubeH = (extent[2] > 0 ? extent[2] : extent[1]) + pad;
    if (tubeR <= 0 || tubeH <= 0) return false;
    if (alongMax < -tubeH || alongMin > tubeH) return false;
    if (!withinAxisRadius(major + tubeR)) return false;
    const inner = Math.max(0, major - tubeR);
    if (inner > 0) {
      let maxRadSq = 0;
      for (const sx of [x0, x1]) {
        for (const sy of [y0, y1]) {
          for (const sz of [z0, z1]) {
            const rx = sx - cx;
            const ry = sy - cy;
            const rz = sz - cz;
            const a = rx * ux + ry * uy + rz * uz;
            const dSq = (rx - ux * a) ** 2 + (ry - uy * a) ** 2 + (rz - uz * a) ** 2;
            if (dSq > maxRadSq) maxRadSq = dSq;
          }
        }
      }
      if (maxRadSq < inner * inner) return false;
    }
    return true;
  }

  if (type === 'plume') {
    const capR = extent[0] + pad;
    const stemH = extent[1];
    const capH = (extent[2] > 0 ? extent[2] : extent[0] * 0.55) + pad;
    if (capR <= 0 || alongMax < -pad || alongMin > stemH + capH) return false;
    const maxRadius = alongMax < stemH - capH * 0.85 ? extent[0] * 0.55 + pad : capR;
    return withinAxisRadius(maxRadius);
  }

  // Cylinder, cone or flame along `up` from 0 to `height` (flames leap up to 1.25x nominal height)
  const height = type === 'flame' ? extent[1] * 1.25 : extent[1];
  if (height <= 0 || alongMax < -pad || alongMin > height + pad) return false;
  const t0 = Math.min(1, Math.max(0, alongMin / height));
  const t1 = Math.min(1, Math.max(0, alongMax / height));
  const rFoot = extent[0];
  const rTop = type === 'cone' || type === 'flame' ? extent[2] : rFoot;
  const maxRadius = Math.max(rFoot + (rTop - rFoot) * t0, rFoot + (rTop - rFoot) * t1) + pad;
  if (maxRadius <= 0) return false;
  return withinAxisRadius(maxRadius);
}

const _clears: number[] = [];
const _kept: number[] = [];
const _fresh: number[] = [];
