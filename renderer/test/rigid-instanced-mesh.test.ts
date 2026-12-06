import { fillBox, VoxelVolume } from '@potato-engine/core';
import { BoxGeometry, BufferAttribute, DataTexture, Matrix4, SRGBColorSpace } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import { MESH_SKIN_REVISION_KEY } from '../src/gi/lumen-mesh-scene.ts';
import { RigidInstancedMesh, VfxSystem } from '../src/index.ts';

function createTestGeometry(): BoxGeometry {
  const geom = new BoxGeometry(0.1, 0.1, 0.1);
  const count = geom.getAttribute('position').count;
  geom.setAttribute('aBoneIndex', new BufferAttribute(new Float32Array(count), 1));
  return geom;
}

describe('RigidInstancedMesh and VfxSystem solid block bursts', () => {
  it('packs 3x4 affine bone matrices, tracks previous-frame motion, hides bones, and updates bounds', () => {
    const geom = createTestGeometry();
    const map = new DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    map.colorSpace = SRGBColorSpace;
    const batch = new RigidInstancedMesh({
      geometry: geom,
      bonesPerInstance: 2,
      maxInstances: 4,
      map,
      useInstanceUvTransform: true,
      useInstanceFade: true,
    });
    try {
      const m0 = new Matrix4().makeTranslation(3, 4, 5);
      const m1 = new Matrix4().makeRotationY(Math.PI / 2).setPosition(1, 2, 3);
      batch.setCount(2);
      batch.setBoneMatrix(0, 0, m0, true);
      batch.setBoneMatrix(1, 1, m1, true);
      batch.setWorldBounds(0, 0, 0, 4, 6, 8);
      batch.commit();

      expect(batch.mesh.visible).toBe(true);
      expect(batch.mesh.count).toBe(2);
      expect(batch.mesh.boundingSphere?.center.x).toBeCloseTo(2);
      expect(batch.mesh.boundingSphere?.radius).toBeCloseTo(Math.hypot(2, 3, 4));

      // Verify exact row-major 3x4 packing of m1 (RotY(90 deg) + translate(1, 2, 3)) in slot 1, bone 1:
      // Row 0: [0, 0, 1, 1], Row 1: [0, 1, 0, 2], Row 2: [-1, 0, 0, 3]
      const buffers = batch as unknown as { currBones: Float32Array; prevBones: Float32Array };
      const m1Off = (1 * 2 + 1) * 12;
      const expectedM1 = [0, 0, 1, 1, 0, 1, 0, 2, -1, 0, 0, 3];
      for (let i = 0; i < 12; i++) {
        expect(buffers.currBones[m1Off + i]).toBeCloseTo(expectedM1[i]!, 5);
        expect(buffers.prevBones[m1Off + i]).toBeCloseTo(expectedM1[i]!, 5);
      }

      const rev1 = batch.mesh.userData[MESH_SKIN_REVISION_KEY] as number;
      batch.beginFrame();
      // Move slot 1, bone 1 to a new translation while keeping previous frame snapped to m1
      const m1Next = new Matrix4().makeTranslation(7, 8, 9);
      batch.setBoneMatrix(1, 1, m1Next, false);
      batch.hideBone(0, 0);
      batch.commit();
      const rev2 = batch.mesh.userData[MESH_SKIN_REVISION_KEY] as number;
      expect(rev2).toBeGreaterThan(rev1);

      // Previous frame must retain m1 while current frame reflects m1Next; hidden bone 0/0 is zeroed in curr
      expect(buffers.prevBones[m1Off + 3]).toBeCloseTo(1, 5);
      expect(buffers.prevBones[m1Off + 7]).toBeCloseTo(2, 5);
      expect(buffers.prevBones[m1Off + 11]).toBeCloseTo(3, 5);
      expect(buffers.currBones[m1Off + 3]).toBeCloseTo(7, 5);
      expect(buffers.currBones[m1Off + 7]).toBeCloseTo(8, 5);
      expect(buffers.currBones[m1Off + 11]).toBeCloseTo(9, 5);
      expect(buffers.currBones[0]).toBe(0);
      expect(buffers.currBones[5]).toBe(0);
      expect(buffers.currBones[10]).toBe(0);
      expect(buffers.prevBones[3]).toBeCloseTo(3, 5);

      // Unchanged frame does not bump skin revision
      batch.commit();
      expect(batch.mesh.userData[MESH_SKIN_REVISION_KEY]).toBe(rev2);
    } finally {
      batch.dispose();
      geom.dispose();
      map.dispose();
    }
  });

  it('spawns per-block colored 5cm solid blocks that bounce and settle on voxels then expire', () => {
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16 });
    fillBox(vol, 0, 0, 0, 15, 1, 15, 1); // Floor at y = 0..0.2m
    const vfx = new VfxSystem();
    try {
      vfx.update(0, [0.8, 1, 0.8], { volume: vol });
      vfx.spawnSolidBlocks(
        [
          { position: [0.8, 0.9, 0.8], velocity: [0.5, 1.0, 0], color: [0.8, 0.1, 0.1] },
          { position: [0.8, 0.9, 0.8], velocity: [-0.4, 0.5, 0.3], color: [0.1, 0.6, 0.2] },
        ],
        { cellSize: 0.05, lifeSec: 2.0 },
      );

      const mid = vfx.update(0.8, [0.8, 1, 0.8], { volume: vol });
      // Index 1 in PARTICLE_CELL_SIZES is 0.05m
      expect(mid.particles[1].length).toBe(2);
      expect(mid.particles[1][0].color[0]).toBeCloseTo(0.8);
      expect(mid.particles[1][1].color[1]).toBeCloseTo(0.6);
      // Must stay above floor y=0.2m without tunneling
      expect(mid.particles[1][0].y).toBeGreaterThanOrEqual(0.2);
      expect(mid.particles[1][1].y).toBeGreaterThanOrEqual(0.2);

      const after = vfx.update(2.5, [0.8, 1, 0.8], { volume: vol });
      expect(after.particles[1].length).toBe(0);
      expect(vfx.activeBlockCount).toBe(0);
    } finally {
      vfx.dispose();
    }
  });
});
