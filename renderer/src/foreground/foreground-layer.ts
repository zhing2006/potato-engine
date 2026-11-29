import { dot, float, max, mix, normalWorld, storage, uniform, vec3, vec4 } from 'three/tsl';
import {
  type Camera,
  Color,
  MeshBasicNodeMaterial,
  type Object3D,
  PerspectiveCamera,
  Quaternion,
  Scene,
  StorageBufferAttribute,
  type StorageBufferNode,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import type { LumenGiPipeline } from '../gi/lumen-pipeline.ts';

export interface ForegroundMaterialOptions {
  baseColor?: number | string;
  roughness?: number;
}

const _invCamQuat = new Quaternion();

/**
 * Dedicated foreground render pass with its own camera and pre-pass depth buffer clear.
 * Guarantees foreground objects (e.g., viewmodels / held tools) never clip into world walls,
 * while automatically receiving live GPU 3D World-Space Radiance Cache lighting and bounced colors!
 */
export class ForegroundRenderLayer {
  readonly scene = new Scene();
  readonly camera: PerspectiveCamera;

  private readonly probeIrradianceAttr = new StorageBufferAttribute(
    new Float32Array([0.45, 0.45, 0.48, 1.0]),
    4,
  );
  private readonly probeIrradianceReadNode: StorageBufferNode<'vec4'>;
  private readonly probeIrradianceWriteNode: StorageBufferNode<'vec4'>;

  private readonly uDirectSun = uniform(new Vector3(1.0, 0.95, 0.85));
  private readonly uSunDir = uniform(new Vector3(0.5, 0.75, 0.4).normalize());
  private readonly uWorldUpInView = uniform(new Vector3(0, 1, 0));
  /** The main pass's exposure as a multiple of its reference, so held objects dim and brighten with the scene. */
  private readonly uExposureScale = uniform(1);

  /** Master enable toggle for the foreground render pass (skips compute, raycast, and depth clear when false). */
  enabled = true;

  /** World-space sample anchor (typically main camera position) used to query the 3D World Radiance Cache. */
  readonly worldSamplePosition = new Vector3();

  constructor(fov = 60, aspect = 16 / 9, near = 0.02, far = 20) {
    this.camera = new PerspectiveCamera(fov, aspect, near, far);
    this.probeIrradianceReadNode = storage(this.probeIrradianceAttr, 'vec4', 1).toReadOnly();
    this.probeIrradianceWriteNode = storage(this.probeIrradianceAttr, 'vec4', 1);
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

  resize(width: number, height: number): void {
    this.camera.aspect = Math.max(0.1, width / Math.max(1, height));
    this.camera.updateProjectionMatrix();
  }

  /**
   * Creates a TSL NodeMaterial lit directly by the GPU 3D World-Space Radiance Cache + directional sunlight.
   */
  createProbeLitMaterial(options: ForegroundMaterialOptions = {}): MeshBasicNodeMaterial {
    const col = new Color(options.baseColor ?? 0xd8dee9);
    const baseColorUniform = uniform(new Vector3(col.r, col.g, col.b));
    const mat = new MeshBasicNodeMaterial();

    const probeIrr = this.probeIrradianceReadNode.element(0).xyz;
    const nDotL = max(float(0.0), dot(normalWorld, this.uSunDir));
    const upDot = dot(normalWorld, this.uWorldUpInView);
    const hemiBoost = mix(float(0.75), float(1.18), upDot.mul(0.5).add(0.5));
    const totalLight = probeIrr.mul(hemiBoost).add(this.uDirectSun.mul(nDotL));

    // Apply clean Reinhard-like compress to match main deferred output
    const litLinear = baseColorUniform.mul(totalLight).mul(this.uExposureScale);
    const mapped = litLinear.div(litLinear.add(vec3(1.0, 1.0, 1.0)));

    mat.colorNode = vec4(mapped.x, mapped.y, mapped.z, float(1.0));
    return mat;
  }

  /**
   * Samples live multi-bounce irradiance directly from `LumenGiPipeline`'s active GPU World Radiance Cache,
   * transforms sun & world-up directions into foreground view space, and renders over main frame after clearing depth.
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

    const sunDirect = giPipeline.updateForegroundProbe(
      renderer,
      this.worldSamplePosition,
      this.probeIrradianceWriteNode,
    );
    this.uDirectSun.value.set(sunDirect[0], sunDirect[1], sunDirect[2]);
    this.uExposureScale.value = giPipeline.exposureScale;

    // Transform world-space sun & up directions into the main camera's view space to match foreground normals.
    // Use the camera's WORLD orientation: a player rig typically yaws a parent node and pitches the camera.
    if (mainCamera) {
      mainCamera.getWorldQuaternion(_invCamQuat).invert();
      this.uSunDir.value.copy(giPipeline.sunDirection).applyQuaternion(_invCamQuat).normalize();
      this.uWorldUpInView.value.set(0, 1, 0).applyQuaternion(_invCamQuat).normalize();
    } else {
      this.uSunDir.value.copy(giPipeline.sunDirection);
      this.uWorldUpInView.value.set(0, 1, 0);
    }

    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(this.scene, this.camera);
    renderer.autoClear = prevAutoClear;
  }
}
