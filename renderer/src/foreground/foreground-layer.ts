import {
  dot,
  float,
  max,
  mix,
  normalize,
  normalWorld,
  positionWorld,
  pow,
  reflect,
  storage,
  texture,
  uniform,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import {
  BufferAttribute,
  BufferGeometry,
  type Camera,
  Color,
  DataTexture,
  Matrix4,
  Mesh,
  MeshBasicNodeMaterial,
  type Object3D,
  PerspectiveCamera,
  Quaternion,
  Scene,
  StorageBufferAttribute,
  type StorageBufferNode,
  type Texture,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  FOREGROUND_LOCAL_LIGHT_COUNT,
  FOREGROUND_PROBE_VEC4_COUNT,
} from '../gi/lumen-gi-passes.ts';
import type { LumenGiPipeline } from '../gi/lumen-pipeline.ts';
import { DIELECTRIC_F0, environmentBrdf } from '../gi/lumen-types.ts';

export interface ForegroundMaterialOptions {
  baseColor?: number | string;
  map?: Texture | null;
  roughness?: number;
  metallic?: number;
  emissive?: boolean;
  emissiveIntensity?: number;
  alphaTest?: number;
}

const _invCamQuat = new Quaternion();
const _invCamMat = new Matrix4();

/**
 * Dedicated foreground render pass with its own camera and pre-pass depth buffer clear.
 * Guarantees foreground objects (e.g., viewmodels / held tools) never clip into world walls,
 * while automatically receiving live GPU 3D World-Space Radiance Cache lighting, direct sunlight,
 * and up to 4 nearest visible local point/spot lights.
 *
 * It draws into the pipeline's linear HDR frame, after the exposure meter has read it, so what it draws is
 * exposed, bloomed and tone mapped with the scene but does not move the exposure.
 */
export class ForegroundRenderLayer {
  readonly scene = new Scene();
  readonly camera: PerspectiveCamera;

  private readonly probeIrradianceAttr: StorageBufferAttribute;
  private readonly probeIrradianceReadNode: StorageBufferNode<'vec4'>;
  private readonly probeIrradianceWriteNode: StorageBufferNode<'vec4'>;
  private readonly whiteTexture: DataTexture;
  private precompiledMeshes: Mesh[] = [];

  private readonly uSunDir = uniform(new Vector3(0.5, 0.75, 0.4).normalize());
  private readonly uWorldUpInView = uniform(new Vector3(0, 1, 0));
  private readonly uWorldToViewRow0 = uniform(new Vector3(1, 0, 0));
  private readonly uWorldToViewRow1 = uniform(new Vector3(0, 1, 0));
  private readonly uWorldToViewRow2 = uniform(new Vector3(0, 0, 1));

  /** Master enable toggle for the foreground render pass (skips compute, raycast, and depth clear when false). */
  enabled = true;

  /** World-space sample anchor (typically main camera position) used to query the 3D World Radiance Cache. */
  readonly worldSamplePosition = new Vector3();

  constructor(fov = 70, aspect = 16 / 9, near = 0.02, far = 20) {
    this.camera = new PerspectiveCamera(fov, aspect, near, far);
    const initial = new Float32Array(FOREGROUND_PROBE_VEC4_COUNT * 4);
    initial.set([0.45, 0.45, 0.48, 1.0, 1.0, 0.95, 0.85, 1.0], 0);
    this.probeIrradianceAttr = new StorageBufferAttribute(initial, 4);
    this.probeIrradianceReadNode = storage(
      this.probeIrradianceAttr,
      'vec4',
      FOREGROUND_PROBE_VEC4_COUNT,
    ).toReadOnly();
    this.probeIrradianceWriteNode = storage(
      this.probeIrradianceAttr,
      'vec4',
      FOREGROUND_PROBE_VEC4_COUNT,
    );
    this.whiteTexture = new DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    this.whiteTexture.needsUpdate = true;
  }

  get probeWriteNode(): StorageBufferNode<'vec4'> {
    return this.probeIrradianceWriteNode;
  }

  add(object: Object3D): void {
    this.scene.add(object);
  }

  remove(object: Object3D): void {
    this.scene.remove(object);
  }

  setFov(fovDeg: number): void {
    if (Math.abs(this.camera.fov - fovDeg) > 1e-4) {
      this.camera.fov = fovDeg;
      this.camera.updateProjectionMatrix();
    }
  }

  resize(width: number, height: number): void {
    this.camera.aspect = Math.max(0.1, width / Math.max(1, height));
    this.camera.updateProjectionMatrix();
  }

  /**
   * Creates a TSL NodeMaterial lit directly by the GPU 3D World-Space Radiance Cache, directional sunlight,
   * and nearest visible local point/spot lights. Writes linear HDR directly into the pipeline's HDR target.
   */
  createProbeLitMaterial(options: ForegroundMaterialOptions = {}): MeshBasicNodeMaterial {
    const col = new Color(options.baseColor ?? 0xffffff);
    const baseColorUniform = uniform(new Vector3(col.r, col.g, col.b));
    const mat = new MeshBasicNodeMaterial();

    // Always bind a texture (falling back to a shared 1x1 white texture) and use uniforms for scalar
    // PBR/emissive parameters so every weapon, arm, and attachment shares the exact same precompiled pipeline.
    const texSample = texture(options.map ?? this.whiteTexture, uv());
    const albedo = texSample.rgb.mul(baseColorUniform);
    const alpha = texSample.a;

    if (options.alphaTest !== undefined && options.alphaTest > 0) {
      mat.alphaTest = options.alphaTest;
    }

    if (options.emissive) {
      const intensity = uniform(options.emissiveIntensity ?? 3.5);
      mat.colorNode = vec4(albedo.mul(intensity), alpha);
      return mat;
    }

    const roughnessVal = Math.min(0.98, Math.max(0.08, options.roughness ?? 0.6));
    const metallicVal = Math.min(1, Math.max(0, options.metallic ?? 0.2));
    const uRoughness = uniform(roughnessVal);
    const uMetallic = uniform(metallicVal);
    const uOneMinusMetallic = uniform(1 - metallicVal);
    const uShininess = uniform(Math.max(4, (1 - roughnessVal) * 64 + 6));
    const uSpecStrength = uniform((1 - roughnessVal) * (0.35 + 0.55 * metallicVal));

    const n = normalize(normalWorld);
    const viewDir = normalize(positionWorld.negate());
    const nDotV = max(dot(n, viewDir), float(1e-3));
    const f0 = mix(vec3(DIELECTRIC_F0), albedo, uMetallic);
    const envBrdf = environmentBrdf(f0, uRoughness, nDotV);
    const diffuseAlbedo = albedo.mul(uOneMinusMetallic).mul(vec3(1.0).sub(envBrdf));

    const probeIrr = this.probeIrradianceReadNode.element(0).xyz;
    const directSun = this.probeIrradianceReadNode.element(1).xyz;
    const upDot = dot(n, this.uWorldUpInView);
    const hemiBoost = mix(float(0.75), float(1.18), upDot.mul(0.5).add(0.5));
    const reflDir = reflect(viewDir.negate(), n);
    const reflUp = dot(reflDir, this.uWorldUpInView);
    const reflHemi = mix(float(0.65), float(1.65), reflUp.mul(0.5).add(0.5));

    const sunNDotL = max(float(0.0), dot(n, this.uSunDir));
    const sunHalf = normalize(this.uSunDir.add(viewDir));
    const sunSpec = pow(max(float(0.0), dot(n, sunHalf)), uShininess).mul(uSpecStrength);

    let directDiffuse = directSun.mul(sunNDotL);
    let directSpec = directSun.mul(sunSpec);

    const specTint = mix(vec3(1.0), albedo, uMetallic);

    for (let k = 0; k < FOREGROUND_LOCAL_LIGHT_COUNT; k++) {
      const worldDir = this.probeIrradianceReadNode.element(2 + k * 2).xyz;
      const rad = this.probeIrradianceReadNode.element(3 + k * 2).xyz;
      const lightDirView = normalize(
        vec3(
          dot(this.uWorldToViewRow0, worldDir),
          dot(this.uWorldToViewRow1, worldDir),
          dot(this.uWorldToViewRow2, worldDir),
        ),
      );
      const lNDotL = max(float(0.0), dot(n, lightDirView));
      const lHalf = normalize(lightDirView.add(viewDir));
      const lSpec = pow(max(float(0.0), dot(n, lHalf)), uShininess).mul(uSpecStrength);
      directDiffuse = directDiffuse.add(rad.mul(lNDotL));
      directSpec = directSpec.add(rad.mul(lSpec));
    }

    const totalDiffuse = probeIrr.mul(hemiBoost).add(directDiffuse);
    const indirectSpec = envBrdf.mul(probeIrr).mul(reflHemi);
    const litColor = diffuseAlbedo
      .mul(totalDiffuse)
      .add(indirectSpec)
      .add(specTint.mul(directSpec));
    mat.colorNode = vec4(litColor, alpha);
    return mat;
  }

  /** Compiles both lit and emissive foreground shaders against the HDR frame during loading. */
  async compileAsync(renderer: WebGPURenderer, giPipeline: LumenGiPipeline): Promise<void> {
    this.disposePrecompiled();
    const dummyGeo = new BufferGeometry();
    dummyGeo.setAttribute(
      'position',
      new BufferAttribute(new Float32Array([0, 0, -1, 0.001, 0, -1, 0, 0.001, -1]), 3),
    );
    dummyGeo.setAttribute(
      'normal',
      new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3),
    );
    dummyGeo.setAttribute('uv', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1]), 2));
    const litMat = this.createProbeLitMaterial();
    const emissiveMat = this.createProbeLitMaterial({ emissive: true });
    // Keep precompiled meshes, geometry, and materials alive until layer disposal so WebGPU pipelines stay cached across weapon swaps.
    const litMesh = new Mesh(dummyGeo, litMat);
    const emissiveMesh = new Mesh(dummyGeo, emissiveMat);
    litMesh.frustumCulled = false;
    emissiveMesh.frustumCulled = false;
    this.precompiledMeshes = [litMesh, emissiveMesh];
    this.scene.add(litMesh, emissiveMesh);

    const prevTarget = renderer.getRenderTarget();
    try {
      renderer.setRenderTarget(giPipeline.sceneHdrTarget);
      await renderer.compileAsync(this.scene, this.camera);
    } finally {
      renderer.setRenderTarget(prevTarget);
      this.scene.remove(litMesh, emissiveMesh);
    }
  }

  private disposePrecompiled(): void {
    const disposedGeos = new Set<BufferGeometry>();
    for (const mesh of this.precompiledMeshes) {
      if (!disposedGeos.has(mesh.geometry)) {
        mesh.geometry.dispose();
        disposedGeos.add(mesh.geometry);
      }
      if (Array.isArray(mesh.material)) {
        for (const mat of mesh.material) mat.dispose();
      } else {
        mesh.material.dispose();
      }
    }
    this.precompiledMeshes = [];
  }

  dispose(): void {
    this.disposePrecompiled();
    this.whiteTexture.dispose();
  }

  /**
   * Samples live multi-bounce irradiance, sun visibility, and nearest visible local lights directly on GPU,
   * transforms sun, world-up, and local light directions into foreground view space, and renders over the
   * HDR frame after clearing its depth. Call between the pipeline's `renderFrame` and `presentFrame`.
   */
  render(renderer: WebGPURenderer, giPipeline: LumenGiPipeline, mainCamera?: Camera): void {
    if (!this.enabled || this.scene.children.length === 0) return;
    let hasVisibleChild = false;
    for (const child of this.scene.children) {
      if (child.visible) {
        hasVisibleChild = true;
        break;
      }
    }
    if (!hasVisibleChild) return;

    giPipeline.updateForegroundProbe(
      renderer,
      this.worldSamplePosition,
      this.probeIrradianceWriteNode,
    );
    // Transform world-space sun, up, and local light directions into the main camera's view space.
    if (mainCamera) {
      if (mainCamera instanceof PerspectiveCamera) {
        this.setFov(mainCamera.fov);
      }
      mainCamera.getWorldQuaternion(_invCamQuat).invert();
      _invCamMat.makeRotationFromQuaternion(_invCamQuat);
      const e = _invCamMat.elements;
      // Matrix4 elements are column-major: row 0 = (e[0], e[4], e[8]), row 1 = (e[1], e[5], e[9]), row 2 = (e[2], e[6], e[10]).
      this.uWorldToViewRow0.value.set(e[0], e[4], e[8]);
      this.uWorldToViewRow1.value.set(e[1], e[5], e[9]);
      this.uWorldToViewRow2.value.set(e[2], e[6], e[10]);
      this.uSunDir.value.copy(giPipeline.sunDirection).applyQuaternion(_invCamQuat).normalize();
      this.uWorldUpInView.value.set(0, 1, 0).applyQuaternion(_invCamQuat).normalize();
    } else {
      this.uWorldToViewRow0.value.set(1, 0, 0);
      this.uWorldToViewRow1.value.set(0, 1, 0);
      this.uWorldToViewRow2.value.set(0, 0, 1);
      this.uSunDir.value.copy(giPipeline.sunDirection);
      this.uWorldUpInView.value.set(0, 1, 0);
    }

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.setRenderTarget(giPipeline.sceneHdrTarget);
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(this.scene, this.camera);
    renderer.autoClear = prevAutoClear;
    renderer.setRenderTarget(prevTarget);
  }
}
