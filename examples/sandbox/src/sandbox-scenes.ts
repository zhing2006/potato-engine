import {
  BUILTIN_MATERIAL_IDS,
  encodeMinimalGlb,
  encodeVoxBuffer,
  fillBox,
  fillCylinderY,
  hollowRoom,
  MaterialRegistry,
  parseGlbPrimitives,
  parseVoxBuffer,
  SimulationWorld,
  subtractBox,
  VoxelVolume,
  voxelizeMeshPrimitives,
  voxModelToVolume,
} from '@potato-engine/core';

/**
 * Builds the canonical Engine Verification Scene (48m x 24m x 48m = 480 x 240 x 480 voxels at 0.1m):
 * 1. Sunlit stone/asphalt plaza
 * 2. Sealed pitch-black room with outer red-brick + inner white-plaster walls & warm terracotta floor
 *    (punching a 0.25m hole in its east/south wall lets sunlight hit the terracotta floor and bounce warm GI across the ceiling!)
 * 3. Four-pillar elevated concrete pavilion & freestanding brick wall for Teardown-style connectivity collapse!
 * 4. Material showcase east of the pavilion, on a glazed-tile floor:
 *    - a finish chart wall: one row of steel panels and one row of red-enamel panels, each row running from
 *      mirror-smooth to matte, with metal blocks and two lamps in front for the panels to reflect
 *    - clear, amber and blue glass panes the Sun shines through
 *    - an avenue of sample boards, one per built-in metal and non-metal finish, ordered by roughness
 */
/** Roughness of the finish chart's panels, left to right. */
const CHART_ROUGHNESS_STEPS = [0.05, 0.2, 0.35, 0.5, 0.7, 0.9] as const;
/** First material ids of the chart's two rows (one material per roughness step). */
const CHART_STEEL_ID_BASE = 200;
const CHART_ENAMEL_ID_BASE = 210;

/**
 * Registers the chart's panel materials: steel and red enamel, each at every step of `CHART_ROUGHNESS_STEPS`.
 * Within a row only the roughness differs, so the row shows what the finish alone does.
 */
function registerChartMaterials(materials: MaterialRegistry): void {
  const chrome = materials.get(BUILTIN_MATERIAL_IDS.CHROME)!;
  const enamel = materials.get(BUILTIN_MATERIAL_IDS.RED_ENAMEL)!;
  CHART_ROUGHNESS_STEPS.forEach((roughness, i) => {
    materials.register({
      ...chrome,
      id: CHART_STEEL_ID_BASE + i,
      name: `chart_steel_${i}`,
      roughness,
    });
    materials.register({
      ...enamel,
      id: CHART_ENAMEL_ID_BASE + i,
      name: `chart_enamel_${i}`,
      roughness,
    });
  });
}

export function createSandboxSimulation(chunkSize: 16 | 32 = 32): SimulationWorld {
  const materials = new MaterialRegistry(true);
  registerChartMaterials(materials);
  const volume = new VoxelVolume({
    sizeX: 480,
    sizeY: 240,
    sizeZ: 480,
    chunkSize,
    initialBrickCapacity: 8192,
    maxBricks: 16384,
  });

  // 1. Ground foundation (y = 0..7 -> 0.0m..0.8m) so y=0 serves as bedrock connectivity anchor
  fillBox(volume, 0, 0, 0, 479, 5, 479, BUILTIN_MATERIAL_IDS.CONCRETE);
  fillBox(volume, 0, 6, 0, 479, 7, 479, BUILTIN_MATERIAL_IDS.STONE_TILE);

  // 2. Sealed Pitch-Black Test Room: [10m..22m, 0.8m..5.2m, 14m..26m] -> voxels [100..220, 8..52, 140..260]
  // Wall thickness = 3 voxels (0.3m: outer brick + inner white plaster, terracotta floor!)
  hollowRoom(volume, {
    minX: 100,
    minY: 7,
    minZ: 140,
    maxX: 220,
    maxY: 52,
    maxZ: 260,
    wallThickness: 3,
    outerWallMaterial: BUILTIN_MATERIAL_IDS.RED_BRICK,
    innerWallMaterial: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
    floorMaterial: BUILTIN_MATERIAL_IDS.TERRACOTTA,
    ceilingMaterial: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
  });

  // Closed destructible wooden door on the West side (x = 100..101) so the room is 100% sealed pitch-black at startup,
  // while still allowing players to smash through the wooden door if walking out!
  subtractBox(volume, 100, 10, 194, 102, 32, 206);
  fillBox(volume, 100, 10, 194, 101, 32, 206, BUILTIN_MATERIAL_IDS.WOOD_PLANK);

  // Interior cover pillar inside the sealed room. It stops 1.3m short of the ceiling, so the roof rests on the
  // four walls alone and comes down once they are gone.
  fillBox(volume, 156, 8, 196, 164, 36, 204, BUILTIN_MATERIAL_IDS.WHITE_PLASTER);

  // 3. Adjacent sunlit gallery room with skylight & warm emissive lamp strip for GI showcase
  hollowRoom(volume, {
    minX: 100,
    minY: 7,
    minZ: 280,
    maxX: 210,
    maxY: 50,
    maxZ: 370,
    wallThickness: 3,
    outerWallMaterial: BUILTIN_MATERIAL_IDS.CONCRETE,
    innerWallMaterial: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
    floorMaterial: BUILTIN_MATERIAL_IDS.WOOD_PLANK,
    ceilingMaterial: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
  });
  // Wide sunlit window & doorway; the window is glazed, with an amber pane and a blue pane beside the clear one
  subtractBox(volume, 206, 14, 300, 211, 40, 350);
  fillBox(volume, 209, 14, 300, 209, 40, 316, BUILTIN_MATERIAL_IDS.AMBER_GLASS);
  fillBox(volume, 209, 14, 317, 209, 40, 333, BUILTIN_MATERIAL_IDS.GLASS);
  fillBox(volume, 209, 14, 334, 209, 40, 350, BUILTIN_MATERIAL_IDS.BLUE_GLASS);
  subtractBox(volume, 145, 8, 279, 165, 34, 284);
  fillBox(volume, 118, 46, 320, 134, 47, 330, BUILTIN_MATERIAL_IDS.WARM_LAMP);

  // 4. Teardown Destruction Showcase: 4 slender pillars supporting an elevated concrete/terracotta roof slab!
  // Plaza coordinates: [27m..34m, z=16m..23m] -> voxels [270..340, z=160..230]
  const pMinX = 280;
  const pMaxX = 332;
  const pMinZ = 170;
  const pMaxZ = 222;
  // 4 slender 4x4-voxel (0.4m x 0.4m) pillars from ground y=8 up to y=35
  fillBox(volume, pMinX, 8, pMinZ, pMinX + 3, 35, pMinZ + 3, BUILTIN_MATERIAL_IDS.RED_BRICK);
  fillBox(volume, pMaxX - 3, 8, pMinZ, pMaxX, 35, pMinZ + 3, BUILTIN_MATERIAL_IDS.RED_BRICK);
  fillBox(volume, pMinX, 8, pMaxZ - 3, pMinX + 3, 35, pMaxZ, BUILTIN_MATERIAL_IDS.RED_BRICK);
  fillBox(volume, pMaxX - 3, 8, pMaxZ - 3, pMaxX, 35, pMaxZ, BUILTIN_MATERIAL_IDS.RED_BRICK);
  // Heavy roof slab [276..336, y=36..41, 166..226]
  fillBox(
    volume,
    pMinX - 4,
    36,
    pMinZ - 4,
    pMaxX + 4,
    40,
    pMaxZ + 4,
    BUILTIN_MATERIAL_IDS.CONCRETE,
  );
  fillBox(
    volume,
    pMinX - 2,
    41,
    pMinZ - 2,
    pMaxX + 2,
    42,
    pMaxZ + 2,
    BUILTIN_MATERIAL_IDS.TERRACOTTA,
  );

  // 5. Freestanding Thin Destructible Brick Target Wall + Cylindrical Metal Silo
  fillBox(volume, 280, 8, 270, 282, 36, 330, BUILTIN_MATERIAL_IDS.RED_BRICK);
  fillCylinderY(volume, 345, 8, 44, 315, 14, BUILTIN_MATERIAL_IDS.DARK_METAL);

  // 6. Material showcase: [34.5m..40m, z=11m..40m]
  // Dark glazed floor that mirrors everything standing on it
  fillBox(volume, 345, 7, 110, 400, 7, 280, BUILTIN_MATERIAL_IDS.GLAZED_TILE);

  // Finish chart at the north edge, facing south into the morning Sun: a cast-iron frame holding 0.8m x 1.2m
  // panels, steel in the bottom row and red enamel in the top row, with roughness growing from west to east.
  // Each column continues as a strip of its steel on the floor, where the Sun's glare widens with the roughness.
  fillBox(volume, 345, 8, 110, 399, 34, 111, BUILTIN_MATERIAL_IDS.CAST_IRON);
  CHART_ROUGHNESS_STEPS.forEach((_, i) => {
    const x0 = 346 + i * 9;
    fillBox(volume, x0, 9, 110, x0 + 7, 20, 111, CHART_STEEL_ID_BASE + i);
    fillBox(volume, x0, 22, 110, x0 + 7, 33, 111, CHART_ENAMEL_ID_BASE + i);
    fillBox(volume, x0, 7, 112, x0 + 7, 7, 135, CHART_STEEL_ID_BASE + i);
  });
  // Things for the panels to reflect, kept low and to the sides so they do not hide the chart: a gold and a
  // brass block, and a warm and a cool lamp on short posts
  fillBox(volume, 347, 8, 143, 354, 15, 150, BUILTIN_MATERIAL_IDS.GOLD);
  fillBox(volume, 390, 8, 143, 397, 15, 150, BUILTIN_MATERIAL_IDS.BRASS);
  const chartLamps = [
    [360, BUILTIN_MATERIAL_IDS.WARM_LAMP],
    [383, BUILTIN_MATERIAL_IDS.COOL_LAMP],
  ] as const;
  for (const [cx, lampId] of chartLamps) {
    fillBox(volume, cx, 8, 146, cx + 1, 12, 147, BUILTIN_MATERIAL_IDS.CAST_IRON);
    fillBox(volume, cx - 1, 13, 145, cx + 2, 15, 148, lampId);
  }

  // Freestanding glass panes (0.1m thick, 2.4m tall) the morning Sun shines through onto the floor
  fillBox(volume, 350, 8, 246, 364, 31, 246, BUILTIN_MATERIAL_IDS.GLASS);
  fillBox(volume, 366, 8, 246, 380, 31, 246, BUILTIN_MATERIAL_IDS.AMBER_GLASS);
  fillBox(volume, 382, 8, 246, 396, 31, 246, BUILTIN_MATERIAL_IDS.BLUE_GLASS);
  // A solid glass block, to show absorption growing with the thickness crossed
  fillBox(volume, 352, 8, 262, 361, 17, 271, BUILTIN_MATERIAL_IDS.BLUE_GLASS);

  // Sample avenue on a polished-concrete floor: a 1m x 1.6m board of every finish, metals along the east side
  // and non-metals along the west side, each side from its smoothest finish to its roughest
  fillBox(volume, 360, 7, 281, 400, 7, 399, BUILTIN_MATERIAL_IDS.POLISHED_CONCRETE);
  const metalSamples = [
    BUILTIN_MATERIAL_IDS.CHROME,
    BUILTIN_MATERIAL_IDS.GOLD,
    BUILTIN_MATERIAL_IDS.COPPER,
    BUILTIN_MATERIAL_IDS.BRUSHED_STEEL,
    BUILTIN_MATERIAL_IDS.DARK_METAL,
    BUILTIN_MATERIAL_IDS.BRASS,
    BUILTIN_MATERIAL_IDS.GALVANIZED_STEEL,
    BUILTIN_MATERIAL_IDS.CAST_IRON,
    BUILTIN_MATERIAL_IDS.RUSTED_STEEL,
  ];
  const nonMetalSamples = [
    BUILTIN_MATERIAL_IDS.GLAZED_TILE,
    BUILTIN_MATERIAL_IDS.POLISHED_MARBLE,
    BUILTIN_MATERIAL_IDS.CERAMIC_TILE,
    BUILTIN_MATERIAL_IDS.LACQUERED_WOOD,
    BUILTIN_MATERIAL_IDS.POLISHED_CONCRETE,
    BUILTIN_MATERIAL_IDS.RED_ENAMEL,
    BUILTIN_MATERIAL_IDS.BLUE_PLASTIC,
    BUILTIN_MATERIAL_IDS.TERRACOTTA,
    BUILTIN_MATERIAL_IDS.RUBBER,
  ];
  metalSamples.forEach((materialId, i) => {
    const z0 = 284 + i * 13;
    fillBox(volume, 397, 8, z0, 399, 23, z0 + 9, materialId);
  });
  nonMetalSamples.forEach((materialId, i) => {
    const z0 = 284 + i * 13;
    fillBox(volume, 362, 8, z0, 364, 23, z0 + 9, materialId);
  });

  return new SimulationWorld({
    staticVolume: volume,
    materials,
  });
}

/** Creates a procedural MagicaVoxel `.vox` crate binary, parses it through `parseVoxBuffer`, and returns a `VoxelVolume`. */
export function buildSampleVoxCrate(registry: MaterialRegistry): VoxelVolume {
  const voxels: Array<[number, number, number, number]> = [];
  const size = 8; // 0.8m x 0.8m x 0.8m crate
  for (let z = 0; z < size; z++) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const isFrame =
          (x === 0 || x === size - 1 ? 1 : 0) +
            (y === 0 || y === size - 1 ? 1 : 0) +
            (z === 0 || z === size - 1 ? 1 : 0) >=
          2;
        const isShell =
          x === 0 || x === size - 1 || y === 0 || y === size - 1 || z === 0 || z === size - 1;
        if (isFrame) {
          voxels.push([x, y, z, 2]); // Dark metal reinforcement rim
        } else if (isShell) {
          voxels.push([x, y, z, 1]); // Wood plank panel
        }
      }
    }
  }

  const bytes = encodeVoxBuffer(size, size, size, voxels);
  const parsed = parseVoxBuffer(bytes);
  return voxModelToVolume(parsed, registry, {
    paletteMaterialMap: {
      1: BUILTIN_MATERIAL_IDS.WOOD_PLANK,
      2: BUILTIN_MATERIAL_IDS.DARK_METAL,
    },
  });
}

/** Generates a watertight 1.0m x 1.2m x 0.6m `.glb` block with material `mat_brick` and solid-voxelizes it with a concrete core! */
export function buildSampleGlbSolidBlock(registry: MaterialRegistry): VoxelVolume {
  const hx = 0.5;
  const hy = 0.6;
  const hz = 0.3;
  const positions = new Float32Array([
    -hx,
    -hy,
    -hz,
    hx,
    -hy,
    -hz,
    hx,
    hy,
    -hz,
    -hx,
    hy,
    -hz,
    -hx,
    -hy,
    hz,
    hx,
    -hy,
    hz,
    hx,
    hy,
    hz,
    -hx,
    hy,
    hz,
  ]);
  const indices = new Uint16Array([
    0,
    2,
    1,
    0,
    3,
    2, // -Z
    4,
    5,
    6,
    4,
    6,
    7, // +Z
    0,
    1,
    5,
    0,
    5,
    4, // -Y
    3,
    6,
    2,
    3,
    7,
    6, // +Y
    0,
    4,
    7,
    0,
    7,
    3, // -X
    1,
    2,
    6,
    1,
    6,
    5, // +X
  ]);

  const glbBytes = encodeMinimalGlb(positions, indices, 'mat_brick');
  const primitives = parseGlbPrimitives(glbBytes);
  const res = voxelizeMeshPrimitives(primitives, registry, {
    solidFill: true,
    defaultInnerCoreMaterialId: BUILTIN_MATERIAL_IDS.CONCRETE,
  });
  return res.volume;
}
