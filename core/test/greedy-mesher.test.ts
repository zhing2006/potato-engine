import { describe, expect, test } from 'vitest';
import {
  BUILTIN_MATERIAL_IDS,
  extractPaddedChunkVoxels,
  fillBox,
  greedyMeshChunk,
  greedyMeshPaddedChunk,
  MATERIAL_UV_LUT_STRIDE,
  MaterialRegistry,
  VoxelVolume,
} from '../src/index.ts';

describe.concurrent('Greedy Mesher geometry, culling & local UV invariants', () => {
  test('single isolated voxel emits 6 outward-facing CCW quads', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16, chunkSize: 16 });
    vol.setVoxel(5, 5, 5, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const mesh = greedyMeshChunk(vol, 0, 0, 0, registry, true)!;
    expect(mesh.quadCount).toBe(6);
    expect(mesh.positions.length).toBe(24 * 3);
    expect(mesh.indices.length).toBe(6 * 6);

    // Verify every emitted triangle has outward CCW winding matching its vertex normal
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const i0 = mesh.indices[t] * 3;
      const i1 = mesh.indices[t + 1] * 3;
      const i2 = mesh.indices[t + 2] * 3;

      const e1x = mesh.positions[i1] - mesh.positions[i0];
      const e1y = mesh.positions[i1 + 1] - mesh.positions[i0 + 1];
      const e1z = mesh.positions[i1 + 2] - mesh.positions[i0 + 2];

      const e2x = mesh.positions[i2] - mesh.positions[i0];
      const e2y = mesh.positions[i2 + 1] - mesh.positions[i0 + 1];
      const e2z = mesh.positions[i2 + 2] - mesh.positions[i0 + 2];

      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;

      const dot = cx * mesh.normals[i0] + cy * mesh.normals[i0 + 1] + cz * mesh.normals[i0 + 2];
      expect(dot).toBeGreaterThan(1e-6);
    }
  });

  test('merges a flat 10x10x1 wall into 6 single quads and preserves uvOriginVoxel offset', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({
      sizeX: 16,
      sizeY: 16,
      sizeZ: 16,
      chunkSize: 16,
      uvOriginVoxel: [25, 10, 0],
    });

    // 10x10x1 slab of brick (uvScaleMeters = 1.0 -> 10 voxels = 1.0 UV unit)
    fillBox(vol, 2, 2, 4, 11, 11, 4, BUILTIN_MATERIAL_IDS.RED_BRICK);

    // Disable AO so all 100 face cells on +Z/-Z share identical signature and merge into 1 quad each
    const mesh = greedyMeshChunk(vol, 0, 0, 0, registry, false)!;
    expect(mesh.quadCount).toBe(6);

    // Check +Z face span UVs: X spans [2..12] + uvOrigin X=25 -> [2.7 .. 3.7] (delta = 1.0)
    let foundFullSpanQuad = false;
    for (let q = 0; q < mesh.quadCount; q++) {
      const baseV = q * 4;
      if (mesh.normals[baseV * 3 + 2] === 1) {
        const u0 = mesh.uvs[baseV * 2];
        const u2 = mesh.uvs[(baseV + 2) * 2];
        const v0 = mesh.uvs[baseV * 2 + 1];
        const v2 = mesh.uvs[(baseV + 2) * 2 + 1];
        // Every edge reaches 0.3 mm (0.0003 UV here) past the voxels, and the texture moves with it
        expect(u0).toBeCloseTo(2.6997, 5);
        expect(u2 - u0).toBeCloseTo(1.0006, 5);
        expect(v2 - v0).toBeCloseTo(1.0006, 5);
        foundFullSpanQuad = true;
      }
    }
    expect(foundFullSpanQuad).toBe(true);
  });

  test('pushes every opaque quad edge out by 0.3 mm so neighbouring quads overlap', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16, chunkSize: 16 });
    // Two materials side by side along X on one slab: their +Y faces meet at x = 0.5 m and cannot merge
    fillBox(vol, 2, 4, 2, 4, 4, 5, BUILTIN_MATERIAL_IDS.CONCRETE);
    fillBox(vol, 5, 4, 2, 7, 4, 5, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const mesh = greedyMeshChunk(vol, 0, 0, 0, registry, false)!;
    const tops: { xs: number[]; zs: number[] }[] = [];
    for (let q = 0; q < mesh.quadCount; q++) {
      const baseV = q * 4;
      if (mesh.normals[baseV * 3 + 1] !== 1) continue;
      const xs: number[] = [];
      const zs: number[] = [];
      for (let k = 0; k < 4; k++) {
        xs.push(mesh.positions[(baseV + k) * 3]);
        zs.push(mesh.positions[(baseV + k) * 3 + 2]);
      }
      tops.push({ xs, zs });
    }
    tops.sort((a, b) => Math.min(...a.xs) - Math.min(...b.xs));
    expect(tops).toHaveLength(2);
    const [a, b] = tops;
    // Both quads reach 0.3 mm past the shared edge at x = 0.5 m, so they overlap there
    expect(Math.max(...a.xs)).toBeCloseTo(0.5003, 6);
    expect(Math.min(...b.xs)).toBeCloseTo(0.4997, 6);
    expect(Math.min(...a.xs)).toBeCloseTo(0.1997, 6);
    expect(Math.max(...a.zs)).toBeCloseTo(0.6003, 6);
  });

  test('culls internal faces across adjacent chunk boundaries while keeping outer faces intact', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 16, chunkSize: 16 });
    // Two touching voxels across the x=15 | x=16 chunk seam
    vol.setVoxel(15, 4, 4, BUILTIN_MATERIAL_IDS.CONCRETE);
    vol.setVoxel(16, 4, 4, BUILTIN_MATERIAL_IDS.CONCRETE);

    const meshLeft = greedyMeshChunk(vol, 0, 0, 0, registry, false)!;
    const meshRight = greedyMeshChunk(vol, 1, 0, 0, registry, false)!;

    // Each side must emit 5 outer faces (shared +X / -X seam face culled)
    expect(meshLeft.quadCount).toBe(5);
    expect(meshRight.quadCount).toBe(5);
  });

  test('padded chunk extraction copies every voxel of the chunk and its one-voxel border, for both chunk sizes', () => {
    for (const chunkSize of [16, 32] as const) {
      // 5 x 3 x 4 bricks: the last chunk along every axis is cut short by the volume's edge
      const vol = new VoxelVolume({ sizeX: 40, sizeY: 24, sizeZ: 32, chunkSize });
      // Uniform bricks, partly filled bricks and single voxels, some straddling chunk seams
      fillBox(vol, 0, 0, 0, 39, 7, 31, BUILTIN_MATERIAL_IDS.CONCRETE);
      fillBox(vol, 13, 6, 9, 21, 19, 18, BUILTIN_MATERIAL_IDS.RED_BRICK);
      fillBox(vol, 30, 8, 14, 39, 23, 17, BUILTIN_MATERIAL_IDS.GLASS);
      vol.setVoxel(16, 20, 16, BUILTIN_MATERIAL_IDS.GOLD);
      vol.setVoxel(15, 23, 31, BUILTIN_MATERIAL_IDS.COPPER);
      vol.setVoxel(4, 3, 4, BUILTIN_MATERIAL_IDS.AIR);

      const pad = chunkSize + 2;
      for (let cz = 0; cz < vol.chunksZ; cz++) {
        for (let cy = 0; cy < vol.chunksY; cy++) {
          for (let cx = 0; cx < vol.chunksX; cx++) {
            const expected = new Uint16Array(pad * pad * pad);
            let interiorSolid = false;
            for (let pz = 0; pz < pad; pz++) {
              for (let py = 0; py < pad; py++) {
                for (let px = 0; px < pad; px++) {
                  const material = vol.getVoxel(
                    cx * chunkSize + px - 1,
                    cy * chunkSize + py - 1,
                    cz * chunkSize + pz - 1,
                  );
                  expected[(pz * pad + py) * pad + px] = material;
                  const inside =
                    px > 0 &&
                    py > 0 &&
                    pz > 0 &&
                    px <= chunkSize &&
                    py <= chunkSize &&
                    pz <= chunkSize;
                  if (inside && material !== BUILTIN_MATERIAL_IDS.AIR) interiorSolid = true;
                }
              }
            }
            const label = `chunk size ${chunkSize}, chunk ${cx},${cy},${cz}`;
            const padded = extractPaddedChunkVoxels(vol, cx, cy, cz);
            if (interiorSolid) expect(padded, label).toEqual(expected);
            else expect(padded, label).toBeNull();
          }
        }
      }
    }
  });

  test('ignores stale transmissive scratch entries when meshing with a smaller material LUT', () => {
    const cs = 16;
    const pad = cs + 2;
    const paddedVoxels = new Uint16Array(pad * pad * pad);
    paddedVoxels[(3 * pad + 3) * pad + 3] = 300;

    // First mesh with a larger LUT that marks material 300 as transmissive glass
    const largeLut = new Float32Array(305 * MATERIAL_UV_LUT_STRIDE);
    largeLut[300 * MATERIAL_UV_LUT_STRIDE + 1] = 1.0;
    largeLut[300 * MATERIAL_UV_LUT_STRIDE + 2] = 1.0;
    const glassMesh = greedyMeshPaddedChunk({
      paddedVoxels,
      chunkSize: cs,
      originVoxelX: 0,
      originVoxelY: 0,
      originVoxelZ: 0,
      uvOriginVoxelX: 0,
      uvOriginVoxelY: 0,
      uvOriginVoxelZ: 0,
      materialUvLut: largeLut,
      enableVertexAO: false,
    });
    expect(glassMesh.quadCount).toBe(0);
    expect(glassMesh.transmissive?.quadCount).toBe(6);

    // Next mesh with a smaller LUT (256 entries): material 300 is out of range and must be treated as opaque
    const smallLut = new Float32Array(256 * MATERIAL_UV_LUT_STRIDE);
    const opaqueMesh = greedyMeshPaddedChunk({
      paddedVoxels,
      chunkSize: cs,
      originVoxelX: 0,
      originVoxelY: 0,
      originVoxelZ: 0,
      uvOriginVoxelX: 0,
      uvOriginVoxelY: 0,
      uvOriginVoxelZ: 0,
      materialUvLut: smallLut,
      enableVertexAO: false,
    });
    expect(opaqueMesh.quadCount).toBe(6);
    expect(opaqueMesh.transmissive).toBeNull();
  });
});
