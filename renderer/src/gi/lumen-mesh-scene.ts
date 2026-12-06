import {
  type Material,
  type Mesh,
  type Node,
  type Object3D,
  type Scene,
  Sphere,
} from 'three/webgpu';

/** Flag in the `userData` of the materials made by `LumenGiPipeline.createMeshGBufferMaterial`. */
export const MESH_GBUFFER_MATERIAL_FLAG = 'lumenMeshGBuffer';

/**
 * Optional factory stored on `material.userData` for meshes with custom vertex transforms (such as rigid
 * instanced skinning), returning a shadow-depth material bound to `uMeshShadowDepth`.
 */
export const MESH_SHADOW_MATERIAL_FACTORY_KEY = 'lumenMeshShadowMaterialFactory';

/** Optional monotonic revision counter stored on `mesh.userData` for custom-skinned meshes. */
export const MESH_SKIN_REVISION_KEY = 'lumenSkinRevision';

export type MeshShadowMaterialFactory = (uMeshShadowDepth: Node<'vec4'>) => Material;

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

/** Flag in `Object3D.userData` indicating an entire subtree contains no mesh G-Buffer materials (e.g. voxel chunks). */
export const SKIP_MESH_GBUFFER_SCAN_FLAG = 'skipMeshGBufferScan';

/**
 * Fills `out` with the visible meshes of `scene` drawn with a mesh G-Buffer material. The entries already in
 * `out` are reused, so a scene that does not change allocates nothing frame after frame.
 */
export function collectSceneMeshes(scene: Scene, out: SceneMesh[]): void {
  let count = 0;
  const visit = (node: Object3D): void => {
    if (!node.visible || node.userData?.[SKIP_MESH_GBUFFER_SCAN_FLAG] === true) return;
    const mesh = node as Mesh;
    if (mesh.isMesh && drawsMeshGBuffer(mesh.material)) {
      let entry = out[count];
      if (!entry) {
        entry = { mesh, sphere: new Sphere() };
        out.push(entry);
      }
      entry.mesh = mesh;
      worldBoundingSphere(mesh, entry.sphere);
      count++;
    }
    const children = node.children;
    for (let i = 0, len = children.length; i < len; i++) {
      visit(children[i]);
    }
  };
  visit(scene);
  out.length = count;
}
