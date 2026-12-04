import { type BufferAttribute, type Mesh, type Object3D, Vector3 } from 'three';

/**
 * Default overlap for box models (Blockbench cubes exported as glTF), in the mesh's local units (meters).
 * 0.05 mm: a first-person gun 0.4 m from the eye puts about 0.5 mm on one 1080p pixel, so this is a tenth of
 * a pixel there, still far above the rasterizer's crack width at display range, and too thin to read as a lip.
 */
export const BOX_MODEL_QUAD_OVERLAP_M = 0.00005;

const SEALED_FLAG = 'quadSeamsSealed';

/**
 * Grows every rectangular quad of the meshes under `root` by `overlap` past each of its four edges, inside its own
 * plane. Box models built from separate cubes meet in edges the rasterizer does not
 * treat as shared: two cubes touching only along an edge (a staircase of thin walls), or a cube face whose corner
 * stops halfway along a neighbour's edge. Floating-point error leaves single pixels on those lines covered by
 * neither side, and the view through them is whatever lies behind the model. Overlapping the quads closes the
 * lines; it is the box-model counterpart of the voxel mesher's `QUAD_OVERLAP_VOXELS`.
 *
 * UVs stay where they are, unlike the mesher's: a weapon skin packs each face's cells edge to edge with no
 * padding, so extrapolating would pull the neighbouring cell's colour into the grown strip. The face's texture
 * stretches by the overlap instead, far below a texel.
 *
 * Quads are read as four consecutive vertices forming a rectangle (how Blockbench writes cube faces); anything
 * else is left as is. Each geometry is processed once, so shared geometries and repeat calls are safe.
 */
export function sealBoxModelSeams(root: Object3D, overlap = BOX_MODEL_QUAD_OVERLAP_M): void {
  root.traverse((node) => {
    const mesh = node as Mesh;
    if (!mesh.isMesh) return;
    const geometry = mesh.geometry;
    if (geometry.userData[SEALED_FLAG]) return;
    geometry.userData[SEALED_FLAG] = true;
    const position = geometry.getAttribute('position') as BufferAttribute | undefined;
    if (!position || position.count % 4 !== 0) return;
    if (growQuads(position, overlap)) {
      position.needsUpdate = true;
      geometry.computeBoundingBox();
      geometry.computeBoundingSphere();
    }
  });
}

const corner = [new Vector3(), new Vector3(), new Vector3(), new Vector3()];
const center = new Vector3();
const edgeA = new Vector3();
const edgeB = new Vector3();
const offset = new Vector3();

function growQuads(position: BufferAttribute, overlap: number): boolean {
  let changed = false;
  for (let base = 0; base < position.count; base += 4) {
    center.set(0, 0, 0);
    for (let k = 0; k < 4; k++) {
      corner[k].fromBufferAttribute(position, base + k);
      center.add(corner[k]);
    }
    center.multiplyScalar(0.25);

    // The corner farthest from corner 0 is its diagonal; the other two span the rectangle's edges
    let diagonal = 1;
    for (let k = 2; k < 4; k++) {
      if (corner[k].distanceToSquared(corner[0]) > corner[diagonal].distanceToSquared(corner[0]))
        diagonal = k;
    }
    const a = diagonal === 1 ? 2 : 1;
    const b = 6 - diagonal - a;
    edgeA.subVectors(corner[a], corner[0]);
    edgeB.subVectors(corner[b], corner[0]);
    const lenA = edgeA.length();
    const lenB = edgeB.length();
    if (lenA < 1e-9 || lenB < 1e-9) continue;
    edgeA.divideScalar(lenA);
    edgeB.divideScalar(lenB);
    if (Math.abs(edgeA.dot(edgeB)) > 1e-3) continue;
    // A rectangle's diagonal corner is the sum of both edges
    offset
      .subVectors(corner[diagonal], corner[0])
      .sub(corner[a])
      .add(corner[0])
      .sub(corner[b])
      .add(corner[0]);
    if (offset.lengthSq() > 1e-12 * Math.max(lenA * lenA, lenB * lenB, 1)) continue;

    for (let k = 0; k < 4; k++) {
      offset.subVectors(corner[k], center);
      const sa = Math.sign(offset.dot(edgeA)) * overlap;
      const sb = Math.sign(offset.dot(edgeB)) * overlap;
      position.setXYZ(
        base + k,
        corner[k].x + edgeA.x * sa + edgeB.x * sb,
        corner[k].y + edgeA.y * sa + edgeB.y * sb,
        corner[k].z + edgeA.z * sa + edgeB.z * sb,
      );
    }
    changed = true;
  }
  return changed;
}
