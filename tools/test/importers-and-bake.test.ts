import {
  BUILTIN_MATERIAL_IDS,
  deserializeVolumeBinary,
  encodeMinimalGlb,
  encodeVoxBuffer,
  fillBox,
  MaterialRegistry,
  parseGlbPrimitives,
  parseVoxBuffer,
  serializeVolumeBinary,
  VoxelVolume,
  voxelizeMeshPrimitives,
  voxModelToVolume,
} from '@potato-engine/core';
import { describe, expect, test } from 'vitest';
import { bakeGlbToVmapBuffer } from '../src/index.ts';

describe.concurrent('Asset importers (.vox, .glb solid voxelizer, .vmap snapshot)', () => {
  test('MagicaVoxel .vox round-trips Z-up coordinates to Engine Y-up and maps palette materials', () => {
    const registry = new MaterialRegistry(true);
    const bytes = encodeVoxBuffer(6, 10, 4, [
      [1, 9, 0, 1],
      [5, 0, 3, 2],
    ]);

    const parsed = parseVoxBuffer(bytes);
    expect(parsed.sizeX).toBe(6);
    expect(parsed.sizeY).toBe(10);
    expect(parsed.sizeZ).toBe(4);

    const vol = voxModelToVolume(parsed, registry, {
      paletteMaterialMap: {
        1: BUILTIN_MATERIAL_IDS.WARM_LAMP,
        2: BUILTIN_MATERIAL_IDS.WOOD_PLANK,
      },
    });

    expect(vol.getVoxel(1, 9, 0)).toBe(BUILTIN_MATERIAL_IDS.WARM_LAMP);
    expect(vol.getVoxel(5, 0, 3)).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
  });

  test('Blender .glb closed box maps material name to shell and fills interior solid with core material', () => {
    const registry = new MaterialRegistry(true);
    // Closed 0.8m x 0.8m x 0.8m cube [0.0 .. 0.8] -> 8x8x8 voxels
    const positions = new Float32Array([
      0, 0, 0, 0.8, 0, 0, 0.8, 0.8, 0, 0, 0.8, 0, 0, 0, 0.8, 0.8, 0, 0.8, 0.8, 0.8, 0.8, 0, 0.8,
      0.8,
    ]);
    const indices = new Uint16Array([
      0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 6, 2, 3, 7, 6, 0, 4, 7, 0, 7, 3, 1,
      2, 6, 1, 6, 5,
    ]);

    const glbBytes = encodeMinimalGlb(positions, indices, 'mat_brick');
    const { vmapBytes, result } = bakeGlbToVmapBuffer(glbBytes, {
      registry,
      solidFill: true,
      defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
    });

    // Exact logical size is 8x8x8 (no 9th layer spill from Float32(0.8) = 0.8000000119!)
    expect(result.logicalSizeVoxels).toEqual([8, 8, 8]);
    // Outer face voxel on BOTH lower (0) and upper (7) grid boundaries is brick; voxel 8 is air; deep interior is concrete
    expect(result.volume.getVoxel(0, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(result.volume.getVoxel(7, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(result.volume.getVoxel(8, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(result.volume.getVoxel(4, 7, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(result.volume.getVoxel(4, 4, 7)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(result.volume.getVoxel(4, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);

    // Verify .vmap binary snapshot deserializes identically
    const restored = deserializeVolumeBinary(vmapBytes);
    expect(restored.getVoxel(0, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(restored.getVoxel(7, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(restored.getVoxel(4, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
  });

  test('multi-material closed mesh primitives sharing meshGroupId fill interior solid and preserve per-face materials', () => {
    const registry = new MaterialRegistry(true);
    const v = new Float32Array([
      0, 0, 0, 0.8, 0, 0, 0.8, 0.8, 0, 0, 0.8, 0, 0, 0, 0.8, 0.8, 0, 0.8, 0.8, 0.8, 0.8, 0, 0.8,
      0.8,
    ]);
    // Split a single watertight cube into 2 separate material primitives (like Blender multi-material export)
    const primA = {
      positions: v,
      indices: new Uint16Array([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4]),
      materialName: 'brick',
      meshGroupId: 42,
    };
    const primB = {
      positions: v,
      indices: new Uint16Array([3, 6, 2, 3, 7, 6, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5]),
      materialName: 'wood',
      meshGroupId: 42,
    };

    const res = voxelizeMeshPrimitives([primA, primB], registry, {
      solidFill: true,
      defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
    });

    expect(res.volume.getVoxel(4, 0, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(res.volume.getVoxel(7, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    expect(res.volume.getVoxel(4, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
  });

  test('VOX default palette distinguishes indices 1 vs 17 and color fallback excludes emissive lamps', () => {
    const registry = new MaterialRegistry(true);
    const voxWithoutRgba = encodeVoxBuffer(4, 4, 4, [
      [0, 0, 0, 1],
      [1, 0, 0, 17],
    ]);
    const parsed = parseVoxBuffer(voxWithoutRgba);
    const c1 = [parsed.palette[0], parsed.palette[1], parsed.palette[2]];
    const c17 = [parsed.palette[16 * 4], parsed.palette[16 * 4 + 1], parsed.palette[16 * 4 + 2]];
    expect(c1).not.toEqual(c17);

    // Pale warm yellow matching WARM_LAMP albedo must NOT map to an emissive light block
    const matchedId = registry.findClosestByColor(0.98, 0.9, 0.72);
    const matchedDef = registry.get(matchedId)!;
    expect(matchedDef.emissive[0] + matchedDef.emissive[1] + matchedDef.emissive[2]).toBe(0);
  });

  test('.vmap snapshot preserves uniform solid bricks, mixed bricks, and uvOriginVoxel', () => {
    const src = new VoxelVolume({
      sizeX: 16,
      sizeY: 16,
      sizeZ: 16,
      uvOriginVoxel: [13, 7, 29],
    });
    fillBox(src, 0, 0, 0, 7, 7, 7, BUILTIN_MATERIAL_IDS.STONE_TILE); // Uniform solid brick
    src.setVoxel(10, 3, 5, BUILTIN_MATERIAL_IDS.COOL_LAMP); // Mixed brick

    const bytes = serializeVolumeBinary(src);
    const dst = deserializeVolumeBinary(bytes);

    expect(dst.uvOriginVoxel).toEqual([13, 7, 29]);
    expect(dst.getVoxel(4, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.STONE_TILE);
    expect(dst.getVoxel(10, 3, 5)).toBe(BUILTIN_MATERIAL_IDS.COOL_LAMP);
    expect(dst.getVoxel(10, 3, 6)).toBe(BUILTIN_MATERIAL_IDS.AIR);
  });

  test('translated GLB [128, 128.8] snaps to exact 8-voxel span and paddingVoxels: 1 keeps outer border air', () => {
    const registry = new MaterialRegistry(true);
    // Cube translated far from origin: Float32(128.8) = 128.8000030517578 -> must still yield logical span 8 (#10)
    const ox = 128;
    const positions = new Float32Array([
      ox,
      0,
      0,
      ox + 0.8,
      0,
      0,
      ox + 0.8,
      0.8,
      0,
      ox,
      0.8,
      0,
      ox,
      0,
      0.8,
      ox + 0.8,
      0,
      0.8,
      ox + 0.8,
      0.8,
      0.8,
      ox,
      0.8,
      0.8,
    ]);
    const indices = new Uint16Array([
      0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 6, 2, 3, 7, 6, 0, 4, 7, 0, 7, 3, 1,
      2, 6, 1, 6, 5,
    ]);

    const glbBytes = encodeMinimalGlb(positions, indices, 'mat_brick');
    const prims = parseGlbPrimitives(glbBytes);
    const tight = voxelizeMeshPrimitives(prims, registry, {
      solidFill: true,
      defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
    });
    expect(tight.logicalSizeVoxels).toEqual([8, 8, 8]);
    expect(tight.volume.getVoxel(7, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(tight.volume.getVoxel(8, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.AIR);

    // With paddingVoxels: 1 -> logical size is 10x10x10; layers 0 and 9 MUST remain empty air, shell at 1..8 (#11)
    const padded = voxelizeMeshPrimitives(prims, registry, {
      solidFill: true,
      paddingVoxels: 1,
      defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
    });
    expect(padded.logicalSizeVoxels).toEqual([10, 10, 10]);
    expect(padded.volume.getVoxel(0, 5, 5)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(padded.volume.getVoxel(9, 5, 5)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(padded.volume.getVoxel(1, 5, 5)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(padded.volume.getVoxel(8, 5, 5)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(padded.volume.getVoxel(5, 5, 5)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);

    // Near-boundary upper X = 128.80008m (within snapEps, beyond raw 128.80005m SAT box) must NOT leave a hole in +X face!
    const nearEdgePositions = new Float32Array([
      ox,
      0,
      0,
      128.80008,
      0,
      0,
      128.80008,
      0.8,
      0,
      ox,
      0.8,
      0,
      ox,
      0,
      0.8,
      128.80008,
      0,
      0.8,
      128.80008,
      0.8,
      0.8,
      ox,
      0.8,
      0.8,
    ]);
    const nearEdgePrims = parseGlbPrimitives(
      encodeMinimalGlb(nearEdgePositions, indices, 'mat_brick'),
    );
    const nearEdge = voxelizeMeshPrimitives(nearEdgePrims, registry, {
      solidFill: true,
      defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
    });
    expect(nearEdge.logicalSizeVoxels).toEqual([8, 8, 8]);
    expect(nearEdge.volume.getVoxel(7, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(nearEdge.volume.getVoxel(4, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);

    // Two closed cubes [0, 0.8]m and [0.9, 1.7]m separated by a 0.1m (1-voxel) air gap at x = 8 MUST NOT merge!
    const makeCubePositions = (x0: number, x1: number) =>
      new Float32Array([
        x0,
        0,
        0,
        x1,
        0,
        0,
        x1,
        0.8,
        0,
        x0,
        0.8,
        0,
        x0,
        0,
        0.8,
        x1,
        0,
        0.8,
        x1,
        0.8,
        0.8,
        x0,
        0.8,
        0.8,
      ]);
    const twoCubes = voxelizeMeshPrimitives(
      [
        {
          positions: makeCubePositions(0, 0.8),
          indices,
          materialName: 'brick',
          meshGroupId: 1,
        },
        {
          positions: makeCubePositions(0.9, 1.7),
          indices,
          materialName: 'wood',
          meshGroupId: 2,
        },
      ],
      registry,
      {
        solidFill: true,
        defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
      },
    );
    expect(twoCubes.logicalSizeVoxels).toEqual([17, 8, 8]);
    expect(twoCubes.volume.getVoxel(7, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(twoCubes.volume.getVoxel(8, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(twoCubes.volume.getVoxel(8, 0, 0)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(twoCubes.volume.getVoxel(9, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    expect(twoCubes.volume.getVoxel(16, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    expect(twoCubes.volume.getVoxel(12, 4, 4)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);

    // Mirrored GLB node (`scale: [-1, 1, 1]`, negative determinant) with a 1-voxel interior groove MUST flip winding
    // so the interior groove remains empty AIR instead of being filled by inverted outward normals (P2-4)!
    // Build a U-shaped mesh in [0, 0.7]m x [0, 0.4]m x [0, 0.4]m with left arm [0, 0.3], 0.1m groove [0.3, 0.4], right arm [0.4, 0.7]
    // connected along a bottom base [0, 0.7] x [0, 0.1] x [0, 0.4]; mirrored by scale [-1, 1, 1] + translation [0.7, 0, 0]!
    const boxTris = (
      ax0: number,
      ay0: number,
      az0: number,
      ax1: number,
      ay1: number,
      az1: number,
    ): number[] => {
      const p = [
        [ax0, ay0, az0],
        [ax1, ay0, az0],
        [ax1, ay1, az0],
        [ax0, ay1, az0],
        [ax0, ay0, az1],
        [ax1, ay0, az1],
        [ax1, ay1, az1],
        [ax0, ay1, az1],
      ];
      const f = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 6, 2, 3, 7, 6, 0, 4, 7, 0, 7, 3, 1,
        2, 6, 1, 6, 5,
      ];
      const out: number[] = [];
      for (const idx of f) out.push(p[idx][0], p[idx][1], p[idx][2]);
      return out;
    };
    const uCoords = new Float32Array([
      ...boxTris(0, 0, 0, 0.7, 0.1, 0.4), // base
      ...boxTris(0, 0.1, 0, 0.3, 0.4, 0.4), // left arm (groove wall at x=0.3)
      ...boxTris(0.4, 0.1, 0, 0.7, 0.4, 0.4), // right arm (groove wall at x=0.4)
    ]);
    const buildMirroredGlb = (posData: Float32Array): Uint8Array => {
      const jsonObj = {
        asset: { version: '2.0' },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0, translation: [0.7, 0, 0], scale: [-1, 1, 1] }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
        materials: [{ name: 'brick' }],
        accessors: [
          { bufferView: 0, componentType: 5126, count: posData.length / 3, type: 'VEC3' },
        ],
        bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: posData.byteLength }],
        buffers: [{ byteLength: posData.byteLength }],
      };
      const jsonBytes = new TextEncoder().encode(JSON.stringify(jsonObj));
      const jsonPadded = (jsonBytes.byteLength + 3) & ~3;
      const binPadded = (posData.byteLength + 3) & ~3;
      const total = 12 + 8 + jsonPadded + 8 + binPadded;
      const buf = new ArrayBuffer(total);
      const dv = new DataView(buf);
      const u8 = new Uint8Array(buf);
      dv.setUint32(0, 0x46546c67, true);
      dv.setUint32(4, 2, true);
      dv.setUint32(8, total, true);
      dv.setUint32(12, jsonPadded, true);
      dv.setUint32(16, 0x4e4f534a, true);
      u8.set(jsonBytes, 20);
      for (let i = jsonBytes.byteLength; i < jsonPadded; i++) u8[20 + i] = 0x20;
      const binOff = 20 + jsonPadded;
      dv.setUint32(binOff, binPadded, true);
      dv.setUint32(binOff + 4, 0x004e4942, true);
      u8.set(new Uint8Array(posData.buffer, posData.byteOffset, posData.byteLength), binOff + 8);
      return u8;
    };
    const mirroredPrims = parseGlbPrimitives(buildMirroredGlb(uCoords));
    const mirroredVox = voxelizeMeshPrimitives(mirroredPrims, registry, { solidFill: true });
    expect(mirroredVox.logicalSizeVoxels).toEqual([7, 4, 4]);
    // Mirrored groove sits at [0.3, 0.4]m -> voxel x = 3, y = 2, z = 2 MUST remain empty AIR!
    expect(mirroredVox.volume.getVoxel(2, 2, 2)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(mirroredVox.volume.getVoxel(3, 2, 2)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(mirroredVox.volume.getVoxel(4, 2, 2)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
  });
});
