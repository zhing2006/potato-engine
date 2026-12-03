import {
  BoxGeometry,
  InstancedBufferAttribute,
  InstancedMesh,
  type Material,
  Matrix4,
  type Scene,
} from 'three/webgpu';
import { LumenGiPipeline } from '../gi/lumen-pipeline.ts';

/** Most blocks drawn per cell size. */
export const MAX_PARTICLES_PER_SIZE = 2048;
/** Particle block sizes aligned to the 0.1m world voxel grid (1x, 1/2x and 1/4x). */
export const PARTICLE_CELL_SIZES = [0.1, 0.05, 0.025] as const;

/** One block this frame: where it is (already on its cell's centre), its colour and its glow. */
export interface ParticleInstance {
  x: number;
  y: number;
  z: number;
  color: readonly [number, number, number];
  glow: number;
}

interface Batch {
  mesh: InstancedMesh;
  color: InstancedBufferAttribute;
  glow: InstancedBufferAttribute;
}

/**
 * The solid blocks of effects: one instanced box per cell size, each block a whole cell so blocks sit on the
 * grid without gaps. Lit like the voxels through the G-Buffer (see `createParticleGBufferMaterial`).
 */
export class ParticleRenderer {
  private readonly material: Material = LumenGiPipeline.createParticleGBufferMaterial();
  private readonly batches: Batch[];

  constructor(scene: Scene) {
    this.batches = PARTICLE_CELL_SIZES.map((size) => {
      const geometry = new BoxGeometry(size, size, size);
      const color = new InstancedBufferAttribute(new Float32Array(MAX_PARTICLES_PER_SIZE * 3), 3);
      const glow = new InstancedBufferAttribute(new Float32Array(MAX_PARTICLES_PER_SIZE), 1);
      geometry.setAttribute('aParticleColor', color);
      geometry.setAttribute('aParticleGlow', glow);
      const mesh = new InstancedMesh(geometry, this.material, MAX_PARTICLES_PER_SIZE);
      mesh.count = 0;
      mesh.visible = false;
      mesh.frustumCulled = false;
      scene.add(mesh);
      return { mesh, color, glow };
    });
  }

  /** Draws `instances[size]` for each cell size of `PARTICLE_CELL_SIZES` this frame. */
  sync(instances: readonly (readonly ParticleInstance[])[]): void {
    this.batches.forEach((batch, b) => {
      const list = instances[b] ?? [];
      const count = Math.min(MAX_PARTICLES_PER_SIZE, list.length);
      batch.mesh.count = count;
      batch.mesh.visible = count > 0;
      if (count === 0) return;
      const colors = batch.color.array as Float32Array;
      const glows = batch.glow.array as Float32Array;
      for (let i = 0; i < count; i++) {
        const p = list[i];
        _matrix.makeTranslation(p.x, p.y, p.z);
        batch.mesh.setMatrixAt(i, _matrix);
        colors[i * 3] = p.color[0];
        colors[i * 3 + 1] = p.color[1];
        colors[i * 3 + 2] = p.color[2];
        glows[i] = p.glow;
      }
      for (const attr of [batch.mesh.instanceMatrix, batch.color, batch.glow]) {
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, count * attr.itemSize);
        attr.needsUpdate = true;
      }
    });
  }

  /** Shows one block of each size, so precompiling builds their pipelines. */
  setAlwaysDrawn(drawn: boolean): void {
    for (const batch of this.batches) {
      if (drawn) {
        batch.mesh.visible = true;
        batch.mesh.count = Math.max(1, batch.mesh.count);
      } else if (batch.mesh.count <= 1) {
        batch.mesh.visible = false;
        batch.mesh.count = 0;
      }
    }
  }

  dispose(): void {
    for (const batch of this.batches) {
      batch.mesh.removeFromParent();
      batch.mesh.geometry.dispose();
    }
    this.material.dispose();
  }
}

const _matrix = new Matrix4();
