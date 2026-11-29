import { beforeAll, describe, expect, test } from 'vitest';
import {
  BUILTIN_MATERIAL_IDS,
  bodyLocalToWorld,
  fillBox,
  greedyMeshChunk,
  initPhysicsEngine,
  type LightTransmissionTrace,
  MATERIAL_GPU_LUT_VEC4_STRIDE,
  MATERIAL_TRANSMISSION_LUT_STRIDE,
  MaterialRegistry,
  raycastVolume,
  SimulationWorld,
  traceLightVisibility,
  VoxelVolume,
} from '../src/index.ts';

beforeAll(async () => {
  await initPhysicsEngine();
});

const BLUE_TRANSMISSION = [0.18, 0.5, 0.96] as const;

describe.concurrent('See-through materials: meshing, light rays and material tables', () => {
  test('a glass pane is meshed apart from the opaque wall and leaves the wall face behind it visible', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16, chunkSize: 16 });
    // 8x8x1 concrete slab at z = 2 with an 8x8x1 glass pane pressed against its +Z side
    fillBox(vol, 2, 2, 2, 9, 9, 2, BUILTIN_MATERIAL_IDS.CONCRETE);
    fillBox(vol, 2, 2, 3, 9, 9, 3, BUILTIN_MATERIAL_IDS.GLASS);

    const mesh = greedyMeshChunk(vol, 0, 0, 0, registry, false)!;

    // The slab keeps all 6 faces: the one under the glass is seen through it
    expect(mesh.quadCount).toBe(6);
    // The pane shows 5 faces toward air; its face against the concrete is hidden
    expect(mesh.transmissive).not.toBeNull();
    expect(mesh.transmissive!.quadCount).toBe(5);
    for (let v = 0; v < mesh.transmissive!.materialData.length; v += 3) {
      expect(mesh.transmissive!.materialData[v + 2]).toBe(BUILTIN_MATERIAL_IDS.GLASS);
    }
    for (let v = 0; v < mesh.materialData.length; v += 3) {
      expect(mesh.materialData[v + 2]).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
    }
  });

  test('glass standing on a floor casts no ambient occlusion on it, unlike an opaque block', () => {
    const registry = new MaterialRegistry(true);
    const minAoWithBlock = (blockMaterial: number): number => {
      const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16, chunkSize: 16 });
      fillBox(vol, 0, 0, 0, 15, 0, 15, BUILTIN_MATERIAL_IDS.CONCRETE);
      fillBox(vol, 6, 1, 6, 8, 3, 8, blockMaterial);
      const mesh = greedyMeshChunk(vol, 0, 0, 0, registry, true)!;
      let minAo = 1;
      for (let v = 0; v < mesh.materialData.length; v += 3) {
        if (mesh.materialData[v + 2] === BUILTIN_MATERIAL_IDS.CONCRETE) {
          minAo = Math.min(minAo, mesh.materialData[v + 1]);
        }
      }
      return minAo;
    };

    expect(minAoWithBlock(BUILTIN_MATERIAL_IDS.RED_BRICK)).toBeLessThan(0.9);
    expect(minAoWithBlock(BUILTIN_MATERIAL_IDS.GLASS)).toBeCloseTo(1, 5);
  });

  test('light crosses glass tinted by the chord travelled, while a physical ray still hits the glass', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 64, sizeY: 64, sizeZ: 16 });
    // 0.3m thick blue glass pane at x = [2.0m, 2.3m), opaque wall at x = [4.0m, 4.1m)
    fillBox(vol, 20, 0, 0, 22, 63, 15, BUILTIN_MATERIAL_IDS.BLUE_GLASS);
    fillBox(vol, 40, 0, 0, 40, 63, 15, BUILTIN_MATERIAL_IDS.CONCRETE);

    const physical = raycastVolume(vol, 0.05, 0.85, 0.85, 1, 0, 0, 10);
    expect(physical!.materialId).toBe(BUILTIN_MATERIAL_IDS.BLUE_GLASS);
    expect(physical!.distanceMeters).toBeCloseTo(1.95, 4);

    // Straight through: 3 voxels of glass, then the wall
    const straight: LightTransmissionTrace = {
      lut: registry.getTransmissionLut(),
      opticalDepth: [0, 0, 0],
    };
    const straightHit = raycastVolume(vol, 0.05, 0.85, 0.85, 1, 0, 0, 10, straight);
    expect(straightHit!.materialId).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
    expect(straightHit!.distanceMeters).toBeCloseTo(3.95, 4);
    for (let c = 0; c < 3; c++) {
      expect(Math.exp(-straight.opticalDepth[c])).toBeCloseTo(BLUE_TRANSMISSION[c] ** 3, 4);
    }

    // At 45 degrees the same pane is sqrt(2) times as thick along the ray
    const oblique: LightTransmissionTrace = {
      lut: registry.getTransmissionLut(),
      opticalDepth: [0, 0, 0],
    };
    const obliqueHit = raycastVolume(vol, 0.05, 0.05, 0.85, 1, 1, 0, 10, oblique);
    expect(obliqueHit!.materialId).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
    for (let c = 0; c < 3; c++) {
      expect(Math.exp(-oblique.opticalDepth[c])).toBeCloseTo(
        BLUE_TRANSMISSION[c] ** (3 * Math.SQRT2),
        4,
      );
    }

    // A light ray that ends before the wall is unblocked; one that reaches it is blocked
    const lut = registry.getTransmissionLut();
    const short = traceLightVisibility(vol, [], lut, 0.05, 0.85, 0.85, 1, 0, 0, 3.0);
    expect(short.blocked).toBe(false);
    expect(short.transmittance[0]).toBeCloseTo(BLUE_TRANSMISSION[0] ** 3, 4);
    expect(traceLightVisibility(vol, [], lut, 0.05, 0.85, 0.85, 1, 0, 0, 5.0).blocked).toBe(true);
  });

  test('light is tinted by glass in a dynamic body and blocked by an opaque one', () => {
    const traceThroughCube = (materialId: number) => {
      const sim = new SimulationWorld({
        staticVolume: new VoxelVolume({ sizeX: 64, sizeY: 64, sizeZ: 64 }),
        materials: new MaterialRegistry(true),
      });
      try {
        const cube = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8 });
        fillBox(cube, 0, 0, 0, 7, 7, 7, materialId);
        const body = sim.spawnDynamicVolume(cube, [3, 3, 3], [0, 0, 0, 1])!;
        // Aim at the middle of the cube along its local +X axis from 2m away
        const [tx, ty, tz] = bodyLocalToWorld(0.4, 0.45, 0.45, body);
        return sim.traceLight(tx - 2, ty, tz, 1, 0, 0, 4);
      } finally {
        sim.dispose();
      }
    };

    const throughGlass = traceThroughCube(BUILTIN_MATERIAL_IDS.BLUE_GLASS);
    expect(throughGlass.blocked).toBe(false);
    for (let c = 0; c < 3; c++) {
      expect(throughGlass.transmittance[c]).toBeCloseTo(BLUE_TRANSMISSION[c] ** 8, 4);
    }

    expect(traceThroughCube(BUILTIN_MATERIAL_IDS.RED_BRICK).blocked).toBe(true);
  });

  test('transmission tables hold the absorption of one voxel, and colour matching never picks glass or mirrors', () => {
    const registry = new MaterialRegistry(true);
    const lut = registry.getTransmissionLut();
    const blueBase = BUILTIN_MATERIAL_IDS.BLUE_GLASS * MATERIAL_TRANSMISSION_LUT_STRIDE;
    for (let c = 0; c < 3; c++) {
      expect(Math.exp(-lut[blueBase + c])).toBeCloseTo(BLUE_TRANSMISSION[c], 5);
    }
    expect(lut[blueBase + 3]).toBe(1);
    expect(lut[BUILTIN_MATERIAL_IDS.CONCRETE * MATERIAL_TRANSMISSION_LUT_STRIDE + 3]).toBe(0);

    // The GPU table carries the same absorption in its third vec4 and the texture layer in its fourth
    const gpu = registry.packGpuLut(256);
    const gpuBase = BUILTIN_MATERIAL_IDS.BLUE_GLASS * MATERIAL_GPU_LUT_VEC4_STRIDE * 4;
    expect(Array.from(gpu.slice(gpuBase + 8, gpuBase + 12))).toEqual(
      Array.from(lut.slice(blueBase, blueBase + 4)),
    );
    expect(gpu[gpuBase + 12]).toBe(registry.get(BUILTIN_MATERIAL_IDS.BLUE_GLASS)!.textureLayer);

    // A material registered later invalidates the cached table
    registry.register({
      ...registry.get(BUILTIN_MATERIAL_IDS.GLASS)!,
      id: 200,
      name: 'glass_green',
      transmission: [0.3, 0.9, 0.4],
    });
    expect(registry.getTransmissionLut()[200 * MATERIAL_TRANSMISSION_LUT_STRIDE + 3]).toBe(1);

    // Palette colours equal to the glass and chrome colours map to ordinary rough, opaque materials
    for (const id of [BUILTIN_MATERIAL_IDS.BLUE_GLASS, BUILTIN_MATERIAL_IDS.CHROME]) {
      const [r, g, b] = registry.get(id)!.albedo;
      const matched = registry.get(registry.findClosestByColor(r, g, b))!;
      expect(matched.transmission).toBeUndefined();
      expect(matched.roughness).toBeGreaterThanOrEqual(0.2);
    }
  });
});
