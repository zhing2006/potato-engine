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
const ATLAS_BRICKS = (VOLUME_ATLAS_CELLS / VOLUME_BRICK_CELLS) ** 3;
/** Bricks of a growth slot along each axis, and in all. */
const GROWTH_BRICK_DIMS = GROWTH_SLOT_DIMS.map((d) => d / VOLUME_BRICK_CELLS) as [
  number,
  number,
  number,
];
const GROWTH_SLOT_BRICKS = GROWTH_BRICK_DIMS[0] * GROWTH_BRICK_DIMS[1] * GROWTH_BRICK_DIMS[2];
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
  type: 'sphere' | 'cylinder' | 'cone';
  center: Vec3Tuple;
  /** Sphere: radius in x. Cylinder and cone: radius at the foot in x, height in y, radius at the top in z. */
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
  noise: { frequency: number; octaves: number; strength: number; offset: Vec3Tuple };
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

/** A page of volumes with the work lists and passes that update and draw them. */
interface PageSet {
  readonly page: VolumePage;
  readonly extinctionWork: Uint32Array;
  readonly lightingWork: Uint32Array;
  readonly extinctionWorkAttr: StorageBufferAttribute;
  readonly lightingWorkAttr: StorageBufferAttribute;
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
  gradient: readonly VfxGradientStop[] | null;
  distance: number;
  readonly box: Box3;
}

const SHAPE_TYPE: Record<VolumeShapeParams['type'], number> = { sphere: 0, cylinder: 1, cone: 2 };

/**
 * Draws the effect volumes: cells of smoke, dust, fog and fire on a grid aligned with the world's voxels. Each
 * volume takes a cube of the volume atlas, or a growing one a slot of the growth page. Each frame its cells'
 * extinction is worked out from its shape and noise, then the light each cell sends toward the eye; then its
 * bounding box is drawn, each pixel walking its view ray through the cells. See `docs/vfx-plan.md`.
 */
export class VolumeRenderer {
  private readonly allocator = new VolumeAtlasAllocator();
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
      createPage(VOLUME_ATLAS_CELLS, VOLUME_ATLAS_CELLS, VOLUME_ATLAS_CELLS, 64 * 3, 'volume'),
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
    // Allocated at full size only while there are volumes to draw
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
    // Volumes starved last frame first, then near to far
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
      }
    }

    this.paramsAttr.needsUpdate = true;
    const sets = this.growth ? [this.atlas, this.growth] : [this.atlas];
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
    set.raymarch = createVolumeRaymarchMaterial(ctx, this.shared, set.page);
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
      'growthVolume',
    );
    const set = createPageSet(page, GROWTH_SLOT_COUNT * GROWTH_SLOT_BRICKS);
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
    // The box material is left to the first draw: compiling it here, while frames go on, gets it built against
    // whatever render state they leave behind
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
      if (state.slot) this.allocator.release(state.slot);
      if (state.growthSlot >= 0) this.growth!.freeSlots.push(state.growthSlot);
      this.freeIndices.push(state.index);
      this.states.delete(id);
    }
    for (const request of this.requests) {
      let state = this.states.get(request.id);
      if (!state) {
        state = this.allocate(request, renderer) ?? undefined;
        // No room yet (or the growth page is still compiling): the volume waits
        if (!state) continue;
        this.states.set(request.id, state);
      }
      state.request = request;
      this.pack(state);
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
      gradient: null,
      distance: 0,
      // The whole box until a growing volume's drawn part is known, so it is sorted by distance right from the
      // first frame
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
    set(9, glow ? glow.temperature : 0, glow ? glow.heightFalloff : 0, r.selfShadow ? 1 : 0, 0);
    const growth = r.growth;
    set(
      10,
      growth ? growth.front : 0,
      growth ? growth.softness : 0,
      growth ? growth.age : 0,
      growth ? growth.fadeInSeconds : 0,
    );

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

    // A growing volume's drawn part follows its bricks, set once they are scheduled (`growthDrawBounds`)
    if (state.growthSlot < 0) {
      shapeCells(r, _lo, _hi);
      this.setDrawBounds(state, _lo, _hi);
    }
  }

  /**
   * Sets the part of a volume's box that is drawn, in its cells (`hi` exclusive): the rest holds no smoke, so
   * neither its pixels nor the steps of the view rays through it are spent on.
   */
  private setDrawBounds(state: VolumeState, lo: readonly number[], hi: readonly number[]): void {
    const r = state.request;
    const o = state.index * VOLUME_PARAM_VEC4S * 4;
    this.paramsArray.set([lo[0], lo[1], lo[2], 0, hi[0], hi[1], hi[2], 0], o + 11 * 4);
    const [ox, oy, oz] = r.originCell;
    state.box.min.set(ox + lo[0], oy + lo[1], oz + lo[2]).multiplyScalar(r.cellSize);
    state.box.max.set(ox + hi[0], oy + hi[1], oz + hi[2]).multiplyScalar(r.cellSize);
    state.drawn = hi[0] > lo[0] && hi[1] > lo[1] && hi[2] > lo[2];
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
      // Nothing written yet: nothing drawn, and the box stays where it was for sorting
      this.paramsArray.fill(
        0,
        state.index * VOLUME_PARAM_VEC4S * 4 + 11 * 4,
        (state.index + 1) * VOLUME_PARAM_VEC4S * 4,
      );
      state.drawn = false;
      return;
    }
    const dims = state.request.dims;
    for (let a = 0; a < 3; a++) {
      _hi[a] = Math.min(dims[a], _hi[a] * VOLUME_BRICK_CELLS);
      _lo[a] = Math.min(_hi[a], _lo[a] * VOLUME_BRICK_CELLS);
    }
    this.setDrawBounds(state, _lo, _hi);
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

  /** Puts an atlas volume's bricks on this frame's work lists if they fit the budget. */
  private scheduleAtlas(
    state: VolumeState,
    budget: { extinction: number; lighting: number },
  ): void {
    const set = this.atlas;
    const cells = state.brickCount * CELLS_PER_BRICK;
    if (cells > budget.extinction) {
      state.starved = true;
      return;
    }
    // A volume's first lighting covers all its bricks; a large one that does not glow is refreshed a quarter
    // at a time after that
    const rotate =
      state.lightingDone &&
      state.request.glow === null &&
      state.brickCount > LIGHTING_ROTATION_MIN_BRICKS;
    const lightingBricks = rotate ? Math.ceil(state.brickCount / 4) : state.brickCount;
    const lightingCells = lightingBricks * CELLS_PER_BRICK;
    // Until it has been lit once, a volume is only worked on when both passes fit. So is a glowing one always:
    // its colour comes from its extinction, and a cell that has just filled in would show the black it was
    // given while empty.
    if ((!state.lightingDone || state.request.glow !== null) && lightingCells > budget.lighting) {
      state.starved = true;
      return;
    }
    budget.extinction -= cells;
    set.extinctionCount = addBricks(set.extinctionWork, set.extinctionCount, state, -1);
    state.extinctionDone = true;
    // Its lighting may still be put off, which also puts it first next frame
    state.starved = lightingCells > budget.lighting;
    if (!state.starved) {
      budget.lighting -= lightingCells;
      set.lightingCount = addBricks(
        set.lightingWork,
        set.lightingCount,
        state,
        rotate ? state.lightingPhase : -1,
      );
      if (rotate) state.lightingPhase = (state.lightingPhase + 1) & 3;
      state.lightingDone = true;
    }
  }

  /**
   * Puts a growing volume's active bricks on this frame's work lists: those with a cell the front has reached.
   * A brick coming in goes first, with its extinction and its lighting worked out in the same frame or neither,
   * so it never shows without its colour; a left-over brick of the slot's last volume that it cannot take yet
   * is emptied instead. Then the bricks that dropped out (the connectivity changed, or the slot held another
   * volume) are emptied and the rest refreshed.
   */
  private scheduleGrowing(
    state: VolumeState,
    budget: { extinction: number; lighting: number },
  ): void {
    const growth = this.growth!;
    const params = state.request.growth!;
    const written = growth.written[state.growthSlot];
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
          growth.extinctionWork[growth.extinctionCount++] = workEntry(state.index, s, false);
          growth.lightingWork[growth.lightingCount++] = workEntry(state.index, s, false);
        }
      } else {
        starved = true;
        for (const s of _fresh) if (written[s] === BRICK_STALE) _clears.push(s);
      }
    }

    // A glowing volume refreshes all its bricks' lighting with their extinction, as in the atlas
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
      growth.extinctionWork[growth.extinctionCount++] = workEntry(state.index, s, true);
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
    // Drawn once the slot's left-overs have been dealt with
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
  return { extinction, lighting, maxRaySteps };
}

function createPageSet(page: VolumePage, capacity: number): PageSet {
  const extinctionWork = new Uint32Array(capacity);
  const lightingWork = new Uint32Array(capacity);
  return {
    page,
    extinctionWork,
    lightingWork,
    extinctionWorkAttr: new StorageBufferAttribute(extinctionWork, 1),
    lightingWorkAttr: new StorageBufferAttribute(lightingWork, 1),
    extinctionCount: 0,
    lightingCount: 0,
    extinctionPass: null,
    lightingFromA: null,
    lightingFromB: null,
    raymarch: null,
  };
}

/** Appends a volume's bricks to a work list: all of them, or with `phase` >= 0 every fourth. */
function addBricks(work: Uint32Array, count: number, state: VolumeState, phase: number): number {
  let n = count;
  let linear = 0;
  const [bx, by, bz] = state.bricks;
  for (let z = 0; z < bz; z++) {
    for (let y = 0; y < by; y++) {
      for (let x = 0; x < bx; x++, linear++) {
        if (phase >= 0 && (linear & 3) !== phase) continue;
        work[n++] = packBrick(state.index, x, y, z, false);
      }
    }
  }
  return n;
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

/**
 * The cells of a volume's box its shape reaches (`hi` exclusive), none when it has no density: the shape's
 * edge is where its density falls to 0, and the noise only scales it.
 */
function shapeCells(r: VolumeRequest, lo: number[], hi: number[]): void {
  const { type, center, extent, up } = r.shape;
  const radius = type === 'cone' ? Math.max(extent[0], extent[2]) : extent[0];
  const height = type === 'sphere' ? 0 : extent[1];
  for (let a = 0; a < 3; a++) {
    const top = center[a] + up[a] * height;
    const min = (Math.min(center[a], top) - radius) / r.cellSize - r.originCell[a];
    const max = (Math.max(center[a], top) + radius) / r.cellSize - r.originCell[a];
    const size = Math.round(r.dims[a]);
    lo[a] = Math.min(size, Math.max(0, Math.floor(min)));
    hi[a] = r.density > 0 ? Math.min(size, Math.max(lo[a], Math.ceil(max))) : lo[a];
  }
}

const _clears: number[] = [];
const _kept: number[] = [];
const _fresh: number[] = [];
