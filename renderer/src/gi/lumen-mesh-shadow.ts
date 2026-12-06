import {
  dot,
  float,
  floor,
  fract,
  If,
  ivec2,
  length,
  positionWorld,
  smoothstep,
  textureLoad,
  vec4,
} from 'three/tsl';
import {
  type BufferAttribute,
  DoubleSide,
  FloatType,
  InstancedMesh,
  type InterleavedBufferAttribute,
  type Material,
  Mesh,
  MeshBasicNodeMaterial,
  NearestFilter,
  NoBlending,
  type Node,
  OrthographicCamera,
  RedFormat,
  RenderTarget,
  type Scene,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  MESH_SHADOW_MATERIAL_FACTORY_KEY,
  MESH_SKIN_REVISION_KEY,
  type MeshShadowMaterialFactory,
  type SceneMesh,
} from './lumen-mesh-scene.ts';
import { clearOnDraw, type LumenPassContext, type LumenUniforms } from './lumen-types.ts';

/**
 * Sun shadows of textured meshes. The sun ray of the composite traces voxels only, and voxels are 10cm while a
 * barrel is 2cm thick, so meshes get a shadow map of their own: only the meshes are drawn into it, from the
 * Sun, and the composite multiplies the light the voxel ray lets through by what the map lets through.
 *
 * The map is fitted each frame around the meshes whose shadow can fall within `MESH_SHADOW_DISTANCE_METERS`
 * of the camera. Seen from the Sun a shadow lies right under its caster, so the casters' own outline is all
 * the map needs to cover: one gun in view gets sub-millimetre texels, a wall of them a few millimetres.
 * While the casters, the light and the fitted map stay as they were, the map drawn last is kept.
 */

/** Side of the shadow map in texels. */
export const MESH_SHADOW_MAP_SIZE = 2048;
/** Surfaces farther than this from the camera get no mesh shadows; they fade out over the last fifth. */
export const MESH_SHADOW_DISTANCE_METERS = 24;
/** Smallest side the map covers, in meters. Sides are this times a power of two, which bounds how often the
 * texel size changes as casters come and go. */
const MESH_SHADOW_MIN_SIDE_METERS = 0.25;
/** The camera the map is drawn from stands this far toward the Sun from the nearest caster. */
const MESH_SHADOW_CAMERA_GAP_METERS = 1;
/** Layer the standard casters are put on so the shadow camera sees them and none of the voxels. */
export const MESH_SHADOW_LAYER = 30;
/** Scratch layer used within the shadow pass for meshes that supply their own vertex-transform shadow material. */
const MESH_CUSTOM_SHADOW_LAYER = 29;

/**
 * Light the meshes leave a surface point, in 0..1, read from the shadow map with a 3x3 bilinear PCF
 * (16 texels with tent weights). `relPos` is the point relative to the camera, as the G-Buffer holds it.
 *
 * The G-Buffer keeps positions in half precision, so a point is off by up to about 1/2000 of its distance.
 * The point is pushed out along its normal by that much and by a texel and a half, so that a mesh face does
 * not shadow itself; the shadow of a caster within that distance of the surface is lost, which the mesh
 * occlusion makes up for.
 */
export function sampleMeshSunShadow(
  ctx: LumenPassContext,
  relPos: Node<'vec3'>,
  normal: Node<'vec3'>,
): Node<'float'> {
  const lit = float(1.0).toVar();
  If(ctx.uMeshShadowEnabled.greaterThan(0.5), () => {
    const viewDist = length(relPos);
    const size = ctx.uMeshShadowParams.x;
    const texelMeters = ctx.uMeshShadowParams.y;
    const fadeStart = ctx.uMeshShadowParams.z;
    const fadeEnd = ctx.uMeshShadowParams.w;
    const worldPos = relPos.add(ctx.uCameraPos);
    const offset = texelMeters.mul(1.5).add(0.002).add(viewDist.mul(0.0012));
    const p = worldPos.add(normal.mul(offset));
    const u = dot(p, ctx.uMeshShadowAxisX.xyz).add(ctx.uMeshShadowAxisX.w);
    const v = dot(p, ctx.uMeshShadowAxisY.xyz).add(ctx.uMeshShadowAxisY.w);
    If(
      u
        .greaterThan(ctx.uMeshShadowUvBounds.x)
        .and(u.lessThan(ctx.uMeshShadowUvBounds.z))
        .and(v.greaterThan(ctx.uMeshShadowUvBounds.y))
        .and(v.lessThan(ctx.uMeshShadowUvBounds.w))
        .and(viewDist.lessThan(fadeEnd)),
      () => {
        // Distance from the shadow camera's plane, as the map stores it; a caster is nearer than the point
        const depth = ctx.uMeshShadowDepth.w
          .sub(dot(p, ctx.uMeshShadowDepth.xyz))
          .sub(texelMeters.add(0.001));
        If(depth.greaterThan(MESH_SHADOW_CAMERA_GAP_METERS * 0.5), () => {
          const fx = u.mul(size).sub(0.5);
          const fy = v.mul(size).sub(0.5);
          const tx = fract(fx);
          const ty = fract(fy);
          const x0 = floor(fx).sub(1.0);
          const y0 = floor(fy).sub(1.0);
          const maxTexel = size.sub(1.0);
          const wx = [float(1.0).sub(tx), float(1.0), float(1.0), tx];
          const wy = [float(1.0).sub(ty), float(1.0), float(1.0), ty];
          const sum = float(0.0).toVar();
          for (let j = 0; j < 4; j++) {
            const y = y0.add(j).clamp(0.0, maxTexel).toInt();
            for (let i = 0; i < 4; i++) {
              const x = x0.add(i).clamp(0.0, maxTexel).toInt();
              const stored = textureLoad(ctx.meshShadowTex, ivec2(x, y)).x;
              // 0 is where no caster was drawn
              const occluded = stored.greaterThan(0.0).and(stored.lessThan(depth)).toFloat();
              sum.addAssign(wx[i].mul(wy[j]).mul(float(1.0).sub(occluded)));
            }
          }
          const fade = smoothstep(fadeStart, fadeEnd, viewDist);
          lit.assign(sum.div(9.0).add(fade.mul(float(1.0).sub(sum.div(9.0)))));
        });
      },
    );
  });
  return lit;
}

const _right = new Vector3();
const _up = new Vector3();
const _dir = new Vector3();
const _origin = new Vector3();

function customShadowFactory(mesh: Mesh): MeshShadowMaterialFactory | null {
  if (Array.isArray(mesh.material)) return null;
  const factory = mesh.material.userData?.[MESH_SHADOW_MATERIAL_FACTORY_KEY];
  return typeof factory === 'function' ? (factory as MeshShadowMaterialFactory) : null;
}

/**
 * Whether the cache key below tells every change to what the mesh draws. Only meshes known to draw nothing
 * the key does not hold are let in: exactly a `Mesh` or an `InstancedMesh`, with one material that moves no
 * vertex in its shader (three hands a material's `positionNode` on to the shadow pass) and no morph targets.
 * Custom-skinned meshes that supply `MESH_SKIN_REVISION_KEY` are also covered by their revision counter.
 */
function keyCoversMesh(mesh: Mesh): boolean {
  if (mesh.constructor !== Mesh && mesh.constructor !== InstancedMesh) return false;
  if (Array.isArray(mesh.material)) return false;
  if (customShadowFactory(mesh)) {
    return typeof mesh.userData?.[MESH_SKIN_REVISION_KEY] === 'number';
  }
  if ((mesh.material as { positionNode?: unknown }).positionNode) return false;
  if ((mesh as InstancedMesh).morphTexture) return false;
  return Object.keys(mesh.geometry.morphAttributes).length === 0;
}

const objectSerials = new WeakMap<object, number>();
let nextObjectSerial = 1;

/** A number that tells one object from another, so that an attribute replaced by a new one is noticed. */
function serialOf(object: object): number {
  let serial = objectSerials.get(object);
  if (serial === undefined) {
    serial = nextObjectSerial++;
    objectSerials.set(object, serial);
  }
  return serial;
}

/** Pushes which attribute and buffer hold the vertices and how often the buffer was edited. */
function pushAttributeKey(
  key: number[],
  attribute: BufferAttribute | InterleavedBufferAttribute,
): void {
  const buffer = (attribute as InterleavedBufferAttribute).isInterleavedBufferAttribute
    ? (attribute as InterleavedBufferAttribute).data
    : (attribute as BufferAttribute);
  // The attribute itself too: two interleaved views of one buffer read different vertices
  key.push(serialOf(attribute), serialOf(buffer), buffer.version);
}

/** The mesh shadow map, the camera it is drawn from and the material the casters are drawn with. */
export class MeshSunShadowMap {
  readonly target: RenderTarget;
  private readonly camera = new OrthographicCamera();
  private readonly material = new MeshBasicNodeMaterial();
  private enabled = true;
  /**
   * What the map was drawn from: each caster's identity, transform, drawn range, vertex and index buffers and
   * their edits, and instances, then the fit.
   */
  private drawnKey: number[] = [];
  private nextKey: number[] = [];
  /** False until the map holds a drawing that `drawnKey` describes. */
  private drawnValid = false;
  /** Some caster can change in ways the key does not hold (see `keyCoversMesh`): drawn every frame. */
  private redrawEveryFrame = false;
  /** Cached shadow-depth materials created via `MESH_SHADOW_MATERIAL_FACTORY_KEY`, auto-disposed with source. */
  private readonly customShadowMaterials = new Map<
    Material,
    { shadow: Material; cleanup: () => void }
  >();
  private readonly customShadowMeshes: Mesh[] = [];
  private readonly savedMaterials: Array<Material | Material[]> = [];
  private hasStandardCasters = false;

  constructor(private readonly uniforms: LumenUniforms) {
    this.target = new RenderTarget(MESH_SHADOW_MAP_SIZE, MESH_SHADOW_MAP_SIZE, {
      type: FloatType,
      format: RedFormat,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      generateMipmaps: false,
      depthBuffer: true,
    });
    this.camera.layers.set(MESH_SHADOW_LAYER);
    // Both faces, so a model with an open or inside-out part still casts
    this.material.side = DoubleSide;
    // The map has a red channel alone, which blending would need alpha alongside
    this.material.blending = NoBlending;
    const d = uniforms.uMeshShadowDepth;
    this.material.colorNode = vec4(d.w.sub(dot(positionWorld, d.xyz)), 0.0, 0.0, 1.0);
    this.uniforms.uMeshShadowParams.value.set(
      MESH_SHADOW_MAP_SIZE,
      1,
      MESH_SHADOW_DISTANCE_METERS * 0.8,
      MESH_SHADOW_DISTANCE_METERS,
    );
  }

  /** Off, the map shrinks to one texel and nothing is drawn into it; the composite reads it as no shadow. */
  setEnabled(enabled: boolean): void {
    if (enabled === this.enabled) return;
    this.enabled = enabled;
    this.drawnValid = false;
    const size = enabled ? MESH_SHADOW_MAP_SIZE : 1;
    this.target.setSize(size, size);
    this.uniforms.uMeshShadowParams.value.x = size;
    if (!enabled) this.uniforms.uMeshShadowEnabled.value = 0;
  }

  /**
   * Fits the map around the casters among `meshes` (see `collectSceneMeshes`) and draws them, unless the map
   * already holds that drawing; with no caster, the composite skips the map. The casters are put on
   * `MESH_SHADOW_LAYER` here. Returns the number of shadow draw calls submitted this frame.
   */
  render(renderer: WebGPURenderer, scene: Scene, meshes: readonly SceneMesh[]): number {
    this.uniforms.uMeshShadowEnabled.value = 0;
    if (!this.enabled || !this.fit(meshes)) return 0;
    this.uniforms.uMeshShadowEnabled.value = 1;

    const unchanged =
      this.drawnValid && !this.redrawEveryFrame && sameKey(this.drawnKey, this.nextKey);
    [this.drawnKey, this.nextKey] = [this.nextKey, this.drawnKey];
    if (unchanged) return 0;

    let drawCalls = 0;
    const prevOverride = scene.overrideMaterial;
    renderer.setRenderTarget(this.target);
    renderer.setMRT(null);
    renderer.setClearColor(0x000000, 0);
    const restoreClear = clearOnDraw(renderer);
    try {
      this.camera.layers.set(MESH_SHADOW_LAYER);
      if (this.hasStandardCasters) {
        scene.overrideMaterial = this.material;
        const callsBefore = renderer.info.render.drawCalls;
        renderer.render(scene, this.camera);
        drawCalls += Math.max(0, renderer.info.render.drawCalls - callsBefore);
      } else {
        renderer.clear(true, true, false);
      }

      if (this.customShadowMeshes.length > 0) {
        drawCalls += this.renderCustomShadowCasters(renderer, scene);
      }
    } finally {
      this.camera.layers.set(MESH_SHADOW_LAYER);
      scene.overrideMaterial = prevOverride;
      restoreClear();
    }
    this.drawnValid = true;
    return drawCalls;
  }

  /** Compiles the casters' shadow pipeline; the caller restores the render target. */
  async compileAsync(
    renderer: WebGPURenderer,
    scene: Scene,
    meshes: readonly SceneMesh[],
  ): Promise<void> {
    if (!this.enabled || !this.fit(meshes)) return;
    const prevOverride = scene.overrideMaterial;
    renderer.setRenderTarget(this.target);
    renderer.setMRT(null);
    try {
      if (this.hasStandardCasters) {
        this.camera.layers.set(MESH_SHADOW_LAYER);
        scene.overrideMaterial = this.material;
        await renderer.compileAsync(scene, this.camera);
      }
      if (this.customShadowMeshes.length > 0) {
        await this.compileCustomShadowCasters(renderer, scene);
      }
    } finally {
      this.camera.layers.set(MESH_SHADOW_LAYER);
      scene.overrideMaterial = prevOverride;
    }
  }

  dispose(): void {
    this.target.dispose();
    this.material.dispose();
    for (const entry of [...this.customShadowMaterials.values()]) {
      entry.cleanup();
      entry.shadow.dispose();
    }
    this.customShadowMaterials.clear();
  }

  private getOrCreateCustomShadowMaterial(
    source: Material,
    factory: MeshShadowMaterialFactory,
  ): Material {
    const cached = this.customShadowMaterials.get(source);
    if (cached) return cached.shadow;
    const shadow = factory(this.uniforms.uMeshShadowDepth as unknown as Node<'vec4'>);
    const onSourceDispose = (): void => {
      const entry = this.customShadowMaterials.get(source);
      if (!entry) return;
      this.customShadowMaterials.delete(source);
      entry.cleanup();
      entry.shadow.dispose();
    };
    source.addEventListener('dispose', onSourceDispose);
    const cleanup = (): void => {
      source.removeEventListener('dispose', onSourceDispose);
    };
    this.customShadowMaterials.set(source, { shadow, cleanup });
    return shadow;
  }

  private renderCustomShadowCasters(renderer: WebGPURenderer, scene: Scene): number {
    const meshes = this.customShadowMeshes;
    const saved = this.savedMaterials;
    saved.length = meshes.length;
    const prevAutoClear = renderer.autoClear;
    let calls = 0;
    try {
      for (let i = 0; i < meshes.length; i++) {
        const mesh = meshes[i];
        saved[i] = mesh.material;
        const src = mesh.material as Material;
        const factory = customShadowFactory(mesh)!;
        mesh.material = this.getOrCreateCustomShadowMaterial(src, factory);
        mesh.layers.enable(MESH_CUSTOM_SHADOW_LAYER);
      }
      scene.overrideMaterial = null;
      renderer.autoClear = false;
      this.camera.layers.set(MESH_CUSTOM_SHADOW_LAYER);
      const callsBefore = renderer.info.render.drawCalls;
      renderer.render(scene, this.camera);
      calls = Math.max(0, renderer.info.render.drawCalls - callsBefore);
    } finally {
      renderer.autoClear = prevAutoClear;
      for (let i = 0; i < meshes.length; i++) {
        meshes[i].material = saved[i];
        meshes[i].layers.disable(MESH_CUSTOM_SHADOW_LAYER);
      }
      saved.length = 0;
    }
    return calls;
  }

  private async compileCustomShadowCasters(renderer: WebGPURenderer, scene: Scene): Promise<void> {
    const meshes = this.customShadowMeshes;
    const saved = this.savedMaterials;
    saved.length = meshes.length;
    try {
      for (let i = 0; i < meshes.length; i++) {
        const mesh = meshes[i];
        saved[i] = mesh.material;
        const src = mesh.material as Material;
        const factory = customShadowFactory(mesh)!;
        mesh.material = this.getOrCreateCustomShadowMaterial(src, factory);
        mesh.layers.enable(MESH_CUSTOM_SHADOW_LAYER);
      }
      scene.overrideMaterial = null;
      this.camera.layers.set(MESH_CUSTOM_SHADOW_LAYER);
      await renderer.compileAsync(scene, this.camera);
    } finally {
      for (let i = 0; i < meshes.length; i++) {
        meshes[i].material = saved[i];
        meshes[i].layers.disable(MESH_CUSTOM_SHADOW_LAYER);
      }
      saved.length = 0;
    }
  }

  /**
   * Places the shadow camera, sets the uniforms the composite reads and writes what the drawing depends on
   * to `nextKey`; false when no caster counts.
   */
  private fit(meshes: readonly SceneMesh[]): boolean {
    const u = this.uniforms;
    const cameraPos = u.uCameraPos.value;
    _dir.copy(u.uSunDir.value).normalize();
    // The shadow camera's axes: looking down the light, up as close to world up as the light allows
    this.camera.position.set(0, 0, 0);
    this.camera.up.set(0, 1, 0);
    if (Math.abs(_dir.y) > 0.99) this.camera.up.set(0, 0, 1);
    this.camera.lookAt(-_dir.x, -_dir.y, -_dir.z);
    this.camera.updateMatrixWorld();
    _right.setFromMatrixColumn(this.camera.matrixWorld, 0);
    _up.setFromMatrixColumn(this.camera.matrixWorld, 1);

    // Receivers are within the distance of the camera, so in the light's plane within that of the camera too
    const range = MESH_SHADOW_DISTANCE_METERS;
    const camX = cameraPos.dot(_right);
    const camY = cameraPos.dot(_up);
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    const key = this.nextKey;
    key.length = 0;
    this.redrawEveryFrame = false;
    this.customShadowMeshes.length = 0;
    this.hasStandardCasters = false;
    for (const { mesh, sphere } of meshes) {
      const position = mesh.geometry.getAttribute('position');
      // A geometry with no vertices yet (a batched mesh nothing was added to) draws nothing
      if (!position) continue;
      const isCustom = customShadowFactory(mesh) !== null;
      if (isCustom) {
        mesh.layers.disable(MESH_SHADOW_LAYER);
      } else {
        mesh.layers.enable(MESH_SHADOW_LAYER);
      }
      const { center, radius } = sphere;
      const x = center.dot(_right);
      const y = center.dot(_up);
      if (Math.hypot(x - camX, y - camY) > range + radius) continue;
      const z = center.dot(_dir);
      minX = Math.min(minX, x - radius);
      maxX = Math.max(maxX, x + radius);
      minY = Math.min(minY, y - radius);
      maxY = Math.max(maxY, y + radius);
      minZ = Math.min(minZ, z - radius);
      maxZ = Math.max(maxZ, z + radius);

      if (isCustom) {
        this.customShadowMeshes.push(mesh);
      } else {
        this.hasStandardCasters = true;
      }

      const instanced = mesh as InstancedMesh;
      const geometry = mesh.geometry;
      key.push(mesh.id, geometry.id);
      const elems = mesh.matrixWorld.elements;
      for (let e = 0; e < 16; e++) key.push(elems[e]);
      // What part of the geometry is drawn, and which vertex and index buffers, edited how often
      key.push(geometry.drawRange.start, geometry.drawRange.count);
      pushAttributeKey(key, position);
      if (geometry.index) pushAttributeKey(key, geometry.index);
      else key.push(0, 0);
      if (instanced.isInstancedMesh) {
        key.push(instanced.count);
        pushAttributeKey(key, instanced.instanceMatrix);
      }
      if (isCustom) {
        const rev = mesh.userData?.[MESH_SKIN_REVISION_KEY];
        key.push(typeof rev === 'number' ? rev : -1);
      }
      if (!keyCoversMesh(mesh)) this.redrawEveryFrame = true;
    }
    if (minX > maxX) return false;
    minX = Math.max(minX, camX - range);
    maxX = Math.min(maxX, camX + range);
    minY = Math.max(minY, camY - range);
    maxY = Math.min(maxY, camY + range);

    // A side of the minimum times a power of two, with room for the centre to snap to the texel grid
    const extent = Math.max(maxX - minX, maxY - minY) * 1.02;
    const side =
      MESH_SHADOW_MIN_SIDE_METERS *
      2 ** Math.max(0, Math.ceil(Math.log2(extent / MESH_SHADOW_MIN_SIDE_METERS)));
    const texel = side / MESH_SHADOW_MAP_SIZE;
    // Snapped so that the texels stay put on the ground while the camera moves
    const centerX = Math.round((minX + maxX) / 2 / texel) * texel;
    const centerY = Math.round((minY + maxY) / 2 / texel) * texel;
    const plane = Math.ceil((maxZ + MESH_SHADOW_CAMERA_GAP_METERS) * 2) * 0.5;
    const far = Math.ceil((plane - minZ + MESH_SHADOW_CAMERA_GAP_METERS * 0.5) * 2) * 0.5;
    key.push(_dir.x, _dir.y, _dir.z, side, centerX, centerY, plane, far);

    _origin
      .copy(_right)
      .multiplyScalar(centerX)
      .addScaledVector(_up, centerY)
      .addScaledVector(_dir, plane);
    this.camera.position.copy(_origin);
    this.camera.left = -side / 2;
    this.camera.right = side / 2;
    this.camera.top = side / 2;
    this.camera.bottom = -side / 2;
    this.camera.near = MESH_SHADOW_CAMERA_GAP_METERS * 0.5;
    this.camera.far = far;
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();

    // Texel column grows along the camera's right, texel row grows downward (against its up)
    u.uMeshShadowAxisX.value.set(
      _right.x / side,
      _right.y / side,
      _right.z / side,
      0.5 - centerX / side,
    );
    u.uMeshShadowAxisY.value.set(-_up.x / side, -_up.y / side, -_up.z / side, 0.5 + centerY / side);
    u.uMeshShadowDepth.value.set(_dir.x, _dir.y, _dir.z, plane);
    u.uMeshShadowParams.value.y = texel;
    const uvPad = 2.5 / MESH_SHADOW_MAP_SIZE;
    const uMin = Math.max(0, 0.5 + (minX - centerX) / side - uvPad);
    const uMax = Math.min(1, 0.5 + (maxX - centerX) / side + uvPad);
    const vMin = Math.max(0, 0.5 - (maxY - centerY) / side - uvPad);
    const vMax = Math.min(1, 0.5 - (minY - centerY) / side + uvPad);
    u.uMeshShadowUvBounds.value.set(uMin, vMin, uMax, vMax);
    return true;
  }
}

function sameKey(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
