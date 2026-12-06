import {
  type BufferGeometry,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  type MeshBasicNodeMaterial,
  Sphere,
  StorageBufferAttribute,
  type Texture,
} from 'three/webgpu';
import { MESH_SKIN_REVISION_KEY } from './lumen-mesh-scene.ts';
import { LumenGiPipeline } from './lumen-pipeline.ts';

export interface RigidInstancedMeshOptions {
  /**
   * Merged geometry containing `position`, `normal`, `uv`, and a per-vertex float attribute `aBoneIndex`
   * selecting which rigid bone `[0 .. bonesPerInstance - 1]` transforms each vertex.
   * An internal cloned copy is owned by the batch; the caller may still dispose or reuse the input geometry.
   */
  geometry: BufferGeometry;
  /** Number of rigid bones per instance (1 for rigid unjointed attachments or props). */
  bonesPerInstance: number;
  /** Maximum number of instances drawn in a single call. */
  maxInstances: number;
  /** Color texture in sRGB. */
  map: Texture;
  roughness?: number;
  metallic?: number;
  emissiveStrength?: number;
  /** Enables per-instance UV scale/offset via `setInstanceUvTransform`. Defaults to false. */
  useInstanceUvTransform?: boolean;
  /** Enables per-instance screen-door fade via `setInstanceFade`. Defaults to true. */
  useInstanceFade?: boolean;
}

const FLOATS_PER_BONE = 12; // 3 x vec4 row-major 3x4 affine matrix

const _identity = new Matrix4();

/**
 * Generic rigid-skinned instanced mesh renderer for WebGPU + Lumen GI.
 *
 * Draws up to `maxInstances` articulated hierarchies sharing one merged geometry and texture in a single
 * draw call (and one shadow draw call), storing current- and previous-frame 3x4 affine bone matrices in GPU
 * storage buffers so per-vertex world-space velocity stays exact for GI temporal reprojection.
 */
export class RigidInstancedMesh {
  readonly mesh: InstancedMesh;
  readonly material: MeshBasicNodeMaterial;
  readonly bonesPerInstance: number;
  readonly maxInstances: number;

  private readonly geometry: BufferGeometry;
  private readonly currBones: Float32Array;
  private readonly prevBones: Float32Array;
  private readonly currBonesAttr: StorageBufferAttribute;
  private readonly prevBonesAttr: StorageBufferAttribute;
  private readonly uvTransformsAttr: InstancedBufferAttribute | null;
  private readonly fadesAttr: InstancedBufferAttribute | null;

  private activeCount = 0;
  private prevActiveCount = 0;
  private currDirty = false;
  private prevDirty = false;
  private uvDirty = false;
  private fadeDirty = false;
  private skinRevision = 1;
  private disposed = false;

  constructor(options: RigidInstancedMeshOptions) {
    this.bonesPerInstance = Math.max(1, Math.floor(options.bonesPerInstance));
    this.maxInstances = Math.max(1, Math.floor(options.maxInstances));

    const boneFloats = this.maxInstances * this.bonesPerInstance * FLOATS_PER_BONE;
    this.currBones = new Float32Array(boneFloats);
    this.prevBones = new Float32Array(boneFloats);
    this.currBonesAttr = new StorageBufferAttribute(this.currBones, 4);
    this.prevBonesAttr = new StorageBufferAttribute(this.prevBones, 4);

    // Clone geometry header so per-batch instanced attributes never mutate a shared template geometry
    this.geometry = options.geometry.clone();

    const useUv = options.useInstanceUvTransform === true;
    const useFade = options.useInstanceFade !== false;

    if (useUv) {
      const uvData = new Float32Array(this.maxInstances * 4);
      for (let i = 0; i < this.maxInstances; i++) {
        uvData[i * 4] = 1;
        uvData[i * 4 + 1] = 1;
      }
      this.uvTransformsAttr = new InstancedBufferAttribute(uvData, 4);
      this.geometry.setAttribute('aInstanceUvTransform', this.uvTransformsAttr);
    } else {
      this.uvTransformsAttr = null;
    }

    if (useFade) {
      const fadeData = new Float32Array(this.maxInstances);
      fadeData.fill(1);
      this.fadesAttr = new InstancedBufferAttribute(fadeData, 1);
      this.geometry.setAttribute('aInstanceFade', this.fadesAttr);
    } else {
      this.fadesAttr = null;
    }

    this.material = LumenGiPipeline.createRigidSkinnedGBufferMaterial({
      map: options.map,
      bonesPerInstance: this.bonesPerInstance,
      maxInstances: this.maxInstances,
      currBonesAttr: this.currBonesAttr,
      prevBonesAttr: this.prevBonesAttr,
      roughness: options.roughness,
      metallic: options.metallic,
      emissiveStrength: options.emissiveStrength,
      useInstanceUvTransform: useUv,
      useInstanceFade: useFade,
    });

    this.mesh = new InstancedMesh(this.geometry, this.material, this.maxInstances);
    for (let i = 0; i < this.maxInstances; i++) {
      this.mesh.setMatrixAt(i, _identity);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.count = 0;
    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    this.mesh.boundingSphere = new Sphere();
    this.mesh.userData[MESH_SKIN_REVISION_KEY] = this.skinRevision;
  }

  get count(): number {
    return this.activeCount;
  }

  /**
   * Snapshots current bone matrices into previous-frame storage before writing new transforms for this frame.
   * Call once per rendered frame before updating moving instances so unchanged instances automatically have
   * zero object-space motion while moving instances keep exact per-vertex motion vectors.
   */
  beginFrame(): void {
    const copyCount = Math.max(this.activeCount, this.prevActiveCount);
    if (copyCount > 0) {
      const floats = copyCount * this.bonesPerInstance * FLOATS_PER_BONE;
      this.prevBones.set(this.currBones.subarray(0, floats), 0);
      this.prevDirty = true;
    }
    this.prevActiveCount = this.activeCount;
  }

  setCount(count: number): void {
    const clamped = Math.max(0, Math.min(this.maxInstances, Math.floor(count)));
    if (clamped !== this.activeCount) {
      this.activeCount = clamped;
      this.currDirty = true;
    }
  }

  /** Writes a rigid/affine 4x4 column-major `Matrix4` into `[instanceIndex, boneIndex]`. */
  setBoneMatrix(instanceIndex: number, boneIndex: number, matrix: Matrix4, snapPrev = false): void {
    this.setBoneMatrixElements(instanceIndex, boneIndex, matrix.elements, 0, snapPrev);
  }

  /** Fast path writing 16 column-major elements starting at `srcOffset` into `[instanceIndex, boneIndex]`. */
  setBoneMatrixElements(
    instanceIndex: number,
    boneIndex: number,
    e: ArrayLike<number>,
    srcOffset = 0,
    snapPrev = false,
  ): void {
    if (
      instanceIndex < 0 ||
      instanceIndex >= this.maxInstances ||
      boneIndex < 0 ||
      boneIndex >= this.bonesPerInstance
    ) {
      return;
    }
    const base = (instanceIndex * this.bonesPerInstance + boneIndex) * FLOATS_PER_BONE;
    const dst = this.currBones;
    dst[base] = e[srcOffset];
    dst[base + 1] = e[srcOffset + 4];
    dst[base + 2] = e[srcOffset + 8];
    dst[base + 3] = e[srcOffset + 12];
    dst[base + 4] = e[srcOffset + 1];
    dst[base + 5] = e[srcOffset + 5];
    dst[base + 6] = e[srcOffset + 9];
    dst[base + 7] = e[srcOffset + 13];
    dst[base + 8] = e[srcOffset + 2];
    dst[base + 9] = e[srcOffset + 6];
    dst[base + 10] = e[srcOffset + 10];
    dst[base + 11] = e[srcOffset + 14];
    this.currDirty = true;

    if (snapPrev) {
      this.prevBones.set(dst.subarray(base, base + FLOATS_PER_BONE), base);
      this.prevDirty = true;
    }
  }

  /** Collapses all vertices bound to `[instanceIndex, boneIndex]` to a degenerate zero-area point. */
  hideBone(instanceIndex: number, boneIndex: number, snapPrev = false): void {
    if (
      instanceIndex < 0 ||
      instanceIndex >= this.maxInstances ||
      boneIndex < 0 ||
      boneIndex >= this.bonesPerInstance
    ) {
      return;
    }
    const base = (instanceIndex * this.bonesPerInstance + boneIndex) * FLOATS_PER_BONE;
    this.currBones.fill(0, base, base + FLOATS_PER_BONE);
    this.currDirty = true;
    if (snapPrev) {
      this.prevBones.fill(0, base, base + FLOATS_PER_BONE);
      this.prevDirty = true;
    }
  }

  /** Copies all bone matrices of `instanceIndex` from current to previous so frame-1 motion is zero. */
  snapInstanceVelocity(instanceIndex: number): void {
    if (instanceIndex < 0 || instanceIndex >= this.maxInstances) return;
    const stride = this.bonesPerInstance * FLOATS_PER_BONE;
    const base = instanceIndex * stride;
    this.prevBones.set(this.currBones.subarray(base, base + stride), base);
    this.prevDirty = true;
  }

  setInstanceUvTransform(
    instanceIndex: number,
    scaleU: number,
    scaleV: number,
    offsetU: number,
    offsetV: number,
  ): void {
    if (!this.uvTransformsAttr || instanceIndex < 0 || instanceIndex >= this.maxInstances) return;
    const arr = this.uvTransformsAttr.array as Float32Array;
    const base = instanceIndex * 4;
    if (
      arr[base] === scaleU &&
      arr[base + 1] === scaleV &&
      arr[base + 2] === offsetU &&
      arr[base + 3] === offsetV
    ) {
      return;
    }
    arr[base] = scaleU;
    arr[base + 1] = scaleV;
    arr[base + 2] = offsetU;
    arr[base + 3] = offsetV;
    this.uvDirty = true;
  }

  setInstanceFade(instanceIndex: number, fade: number): void {
    if (!this.fadesAttr || instanceIndex < 0 || instanceIndex >= this.maxInstances) return;
    const clamped = Math.max(0, Math.min(1, fade));
    const arr = this.fadesAttr.array as Float32Array;
    if (arr[instanceIndex] === clamped) return;
    arr[instanceIndex] = clamped;
    this.fadeDirty = true;
  }

  /** Updates the world bounding sphere enclosing all active instances (used for mesh sun-shadow fitting). */
  setWorldBounds(
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
  ): void {
    if (!this.mesh.boundingSphere) {
      this.mesh.boundingSphere = new Sphere();
    }
    const sphere = this.mesh.boundingSphere;
    if (minX > maxX || minY > maxY || minZ > maxZ) {
      sphere.center.set(0, 0, 0);
      sphere.radius = 0;
      return;
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    sphere.center.set(cx, cy, cz);
    sphere.radius = Math.hypot(maxX - cx, maxY - cy, maxZ - cz);
  }

  /** Uploads modified buffers and syncs mesh visibility/count before rendering. */
  commit(): void {
    if (this.disposed) return;
    const count = this.activeCount;
    this.mesh.count = count;
    this.mesh.visible = count > 0;
    if (count === 0) return;

    const boneFloats = count * this.bonesPerInstance * FLOATS_PER_BONE;
    if (this.currDirty) {
      this.currBonesAttr.clearUpdateRanges();
      this.currBonesAttr.addUpdateRange(0, boneFloats);
      this.currBonesAttr.needsUpdate = true;
      this.currDirty = false;
      this.skinRevision++;
      this.mesh.userData[MESH_SKIN_REVISION_KEY] = this.skinRevision;
    }
    if (this.prevDirty) {
      this.prevBonesAttr.clearUpdateRanges();
      this.prevBonesAttr.addUpdateRange(0, boneFloats);
      this.prevBonesAttr.needsUpdate = true;
      this.prevDirty = false;
    }
    if (this.uvDirty && this.uvTransformsAttr) {
      this.uvTransformsAttr.clearUpdateRanges();
      this.uvTransformsAttr.addUpdateRange(0, count * 4);
      this.uvTransformsAttr.needsUpdate = true;
      this.uvDirty = false;
    }
    if (this.fadeDirty && this.fadesAttr) {
      this.fadesAttr.clearUpdateRanges();
      this.fadesAttr.addUpdateRange(0, count);
      this.fadesAttr.needsUpdate = true;
      this.fadeDirty = false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.mesh.removeFromParent();
    this.geometry.dispose();
    this.material.dispose();
  }
}
