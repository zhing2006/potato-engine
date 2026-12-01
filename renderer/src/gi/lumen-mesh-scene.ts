import { type Material, type Mesh, type Object3D, type Scene, Sphere } from 'three/webgpu';

/** Flag in the `userData` of the materials made by `LumenGiPipeline.createMeshGBufferMaterial`. */
export const MESH_GBUFFER_MATERIAL_FLAG = 'lumenMeshGBuffer';

/** A visible mesh drawn with a mesh G-Buffer material, with its world bounding sphere. */
export interface SceneMesh {
  mesh: Mesh;
  sphere: Sphere;
}

/**
 * Whether a mesh is drawn with a mesh G-Buffer material. A single material that is hidden draws nothing, so
 * the mesh is left out; a list of materials is drawn by groups, which the shadow map redraws every frame.
 */
function drawsMeshGBuffer(material: Material | Material[]): boolean {
  if (Array.isArray(material)) {
    return material.some((m) => m.visible && m.userData?.[MESH_GBUFFER_MATERIAL_FLAG] === true);
  }
  return material.visible && material.userData?.[MESH_GBUFFER_MATERIAL_FLAG] === true;
}

/**
 * World bounding sphere of a mesh, chosen as three's frustum culling chooses it: the object's own sphere where
 * it has one (all instances of an instanced mesh, the posed vertices of a skinned mesh, which the owner keeps
 * current), otherwise its geometry's.
 */
function worldBoundingSphere(mesh: Mesh, out: Sphere): Sphere {
  const own = mesh as Mesh & { boundingSphere?: Sphere | null; computeBoundingSphere?: () => void };
  if (own.boundingSphere !== undefined) {
    if (own.boundingSphere === null) own.computeBoundingSphere?.();
    out.copy(own.boundingSphere!);
  } else {
    if (!mesh.geometry.boundingSphere) mesh.geometry.computeBoundingSphere();
    out.copy(mesh.geometry.boundingSphere!);
  }
  return out.applyMatrix4(mesh.matrixWorld);
}

/**
 * Fills `out` with the visible meshes of `scene` drawn with a mesh G-Buffer material. The entries already in
 * `out` are reused, so a scene that does not change allocates nothing frame after frame.
 */
export function collectSceneMeshes(scene: Scene, out: SceneMesh[]): void {
  let count = 0;
  scene.traverseVisible((node: Object3D) => {
    const mesh = node as Mesh;
    if (!mesh.isMesh || !drawsMeshGBuffer(mesh.material)) return;
    let entry = out[count];
    if (!entry) {
      entry = { mesh, sphere: new Sphere() };
      out.push(entry);
    }
    entry.mesh = mesh;
    worldBoundingSphere(mesh, entry.sphere);
    count++;
  });
  out.length = count;
}
