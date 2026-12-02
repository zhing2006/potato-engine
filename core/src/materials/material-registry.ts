import { AIR_MATERIAL_ID } from '../constants.ts';

/** vec4 slots per material in the GPU lookup table (see `MaterialRegistry.packGpuLut`). */
export const MATERIAL_GPU_LUT_VEC4_STRIDE = 4;
/** Floats per material in the light transmission table (see `MaterialRegistry.getTransmissionLut`). */
export const MATERIAL_TRANSMISSION_LUT_STRIDE = 4;
/** A finish smoother than this is mirror-like: it is traced for reflections and never picked by colour. */
const MIRROR_SMOOTH_ROUGHNESS = 0.2;

export interface VoxelMaterialDef {
  id: number;
  name: string;
  textureLayer: number;
  uvScaleMeters: number;
  /** Linear RGB [0..1] reflectance used for raster fallback and GI multi-bounce color. */
  albedo: readonly [number, number, number];
  roughness: number;
  metallic: number;
  /** Linear HDR RGB emission [0..N] for emissive light blocks. */
  emissive: readonly [number, number, number];
  /**
   * Keeps the emission to the eye: the material still glows on screen and in reflections, but lights nothing
   * around it through the global illumination. Meant for the glowing face of a fixture whose light comes from a
   * local light, which would otherwise be counted twice. Defaults to false.
   */
  glowOnly?: boolean;
  /**
   * Makes the material see-through (glass): the share of light per colour channel, each in (0, 1], that passes
   * through one voxel (0.1m) of it. Light, shadows and global illumination pass through tinted accordingly, while
   * physics, bullets and structural connectivity still treat it as solid. Omit for opaque materials.
   */
  transmission?: readonly [number, number, number];
  /** Density in kg/m^3 (1 voxel = 0.001 m^3). */
  density: number;
  /** Structural hitpoints / hardness against carving and blasts. */
  durability: number;
  /** Energy lost per 0.1m voxel traversed by penetrating rays. */
  penetrationDecay: number;
  /** Whether voxels of this material can be carved, crust-damaged, or detached (defaults to true). */
  destructible?: boolean;
  /** Optional inner/fractured material ID exposed on chipped borders. */
  damagedMaterialId?: number;
}

export const BUILTIN_MATERIAL_IDS = {
  AIR: AIR_MATERIAL_ID,
  CONCRETE: 1,
  RED_BRICK: 2,
  WOOD_PLANK: 3,
  WHITE_PLASTER: 4,
  DARK_METAL: 5,
  DAMAGED_CORE: 6,
  WARM_LAMP: 7,
  COOL_LAMP: 8,
  STONE_TILE: 9,
  ASPHALT: 10,
  TERRACOTTA: 11,
  GLASS: 12,
  AMBER_GLASS: 13,
  BLUE_GLASS: 14,
  CHROME: 15,
  GOLD: 16,
  COPPER: 17,
  POLISHED_MARBLE: 18,
  GLAZED_TILE: 19,
  BRUSHED_STEEL: 20,
  GALVANIZED_STEEL: 21,
  CAST_IRON: 22,
  BRASS: 23,
  RUSTED_STEEL: 24,
  LACQUERED_WOOD: 25,
  POLISHED_CONCRETE: 26,
  CERAMIC_TILE: 27,
  RED_ENAMEL: 28,
  BLUE_PLASTIC: 29,
  RUBBER: 30,
} as const;

export interface CpuMaterialTables {
  /** 1 if material id > 0 and destructible !== false, else 0. */
  destructible: Uint8Array;
  /** Durability per material id (default 50 for unregistered ids). */
  durability: Float32Array;
  /** Damaged crust material id, or -1 if none. */
  damagedMaterialId: Int32Array;
  /** Mass in kg of one 0.1m voxel (density * 0.001), 0 for air. */
  voxelMassKg: Float32Array;
  /** Penetration energy decay per 0.1m voxel (default 15). */
  penetrationDecay: Float32Array;
  /** 4 floats per material id: [r, g, b, validFlag (1 for non-air registered, 0 otherwise)]. */
  albedo4: Float32Array;
}

export class MaterialRegistry {
  private readonly byId = new Map<number, VoxelMaterialDef>();
  private readonly byName = new Map<string, VoxelMaterialDef>();
  private maxRegisteredId = 0;
  private transmissionLut: Float32Array | null = null;
  private cpuTables: CpuMaterialTables | null = null;

  constructor(includeDefaults = true) {
    if (includeDefaults) {
      this.registerDefaults();
    }
  }

  register(def: VoxelMaterialDef): VoxelMaterialDef {
    const normalizedName = def.name.trim().toLowerCase();
    this.byId.set(def.id, def);
    this.byName.set(normalizedName, def);
    if (def.id > this.maxRegisteredId) {
      this.maxRegisteredId = def.id;
    }
    this.transmissionLut = null;
    this.cpuTables = null;
    return def;
  }

  /** Flat typed lookup tables for hot CPU loops (destruction, cuboid merging, penetration, albedo). */
  getCpuTables(): CpuMaterialTables {
    if (this.cpuTables) return this.cpuTables;
    const count = Math.max(256, this.maxRegisteredId + 1);
    const destructible = new Uint8Array(count);
    destructible.fill(1, 1);
    const durability = new Float32Array(count);
    durability.fill(50);
    durability[AIR_MATERIAL_ID] = 0;
    const damagedMaterialId = new Int32Array(count);
    damagedMaterialId.fill(-1);
    const voxelMassKg = new Float32Array(count);
    voxelMassKg.fill(1.8);
    voxelMassKg[AIR_MATERIAL_ID] = 0;
    const penetrationDecay = new Float32Array(count);
    penetrationDecay.fill(15);
    penetrationDecay[AIR_MATERIAL_ID] = 0;
    const albedo4 = new Float32Array(count * 4);

    for (const mat of this.byId.values()) {
      const id = mat.id;
      if (id === AIR_MATERIAL_ID) {
        destructible[id] = 0;
        continue;
      }
      destructible[id] = mat.destructible === false ? 0 : 1;
      durability[id] = mat.durability;
      damagedMaterialId[id] = mat.damagedMaterialId !== undefined ? mat.damagedMaterialId : -1;
      voxelMassKg[id] = mat.density * 0.001;
      penetrationDecay[id] = mat.penetrationDecay;
      const aBase = id * 4;
      albedo4[aBase] = mat.albedo[0];
      albedo4[aBase + 1] = mat.albedo[1];
      albedo4[aBase + 2] = mat.albedo[2];
      albedo4[aBase + 3] = 1;
    }

    this.cpuTables = {
      destructible,
      durability,
      damagedMaterialId,
      voxelMassKg,
      penetrationDecay,
      albedo4,
    };
    return this.cpuTables;
  }

  /** True for see-through materials (those registered with `transmission`). */
  isTransmissive(id: number): boolean {
    return this.byId.get(id)?.transmission !== undefined;
  }

  /**
   * Light transmission table indexed by `materialId * MATERIAL_TRANSMISSION_LUT_STRIDE`:
   * `[absorptionR, absorptionG, absorptionB, isTransmissive]`, where absorption is the optical depth of one voxel
   * of path (`-ln(transmission)`) and `isTransmissive` is 1 for see-through materials and 0 otherwise.
   * Cached until the next `register`.
   */
  getTransmissionLut(): Float32Array {
    if (this.transmissionLut) return this.transmissionLut;
    const slotCount = Math.max(256, this.maxRegisteredId + 1);
    const lut = new Float32Array(slotCount * MATERIAL_TRANSMISSION_LUT_STRIDE);
    for (const mat of this.byId.values()) {
      if (!mat.transmission) continue;
      const base = mat.id * MATERIAL_TRANSMISSION_LUT_STRIDE;
      lut[base] = -Math.log(Math.max(1e-4, mat.transmission[0]));
      lut[base + 1] = -Math.log(Math.max(1e-4, mat.transmission[1]));
      lut[base + 2] = -Math.log(Math.max(1e-4, mat.transmission[2]));
      lut[base + 3] = 1;
    }
    this.transmissionLut = lut;
    return lut;
  }

  get(id: number): VoxelMaterialDef | undefined {
    return this.byId.get(id);
  }

  /** Returns false only when the registered material explicitly sets `destructible: false`. */
  isDestructible(id: number): boolean {
    if (id === AIR_MATERIAL_ID) return false;
    return this.byId.get(id)?.destructible !== false;
  }

  getByName(name: string): VoxelMaterialDef | undefined {
    const key = name.trim().toLowerCase();
    const exact = this.byName.get(key);
    if (exact) return exact;
    const stripped = key.replace(/^mat[_-]/, '');
    return this.byName.get(stripped);
  }

  /**
   * Finds the registered material closest in linear RGB space (used for .vox / fallback mapping).
   * A palette colour says nothing about glow, transparency or gloss, so emissive, see-through and
   * mirror-smooth materials are never picked this way; they are chosen by name or explicit mapping.
   */
  findClosestByColor(r: number, g: number, b: number): number {
    let bestId: number = BUILTIN_MATERIAL_IDS.CONCRETE;
    let bestDist = Number.POSITIVE_INFINITY;
    for (const mat of this.byId.values()) {
      if (mat.id === AIR_MATERIAL_ID) continue;
      if (mat.emissive[0] > 0 || mat.emissive[1] > 0 || mat.emissive[2] > 0) continue;
      if (mat.transmission || mat.roughness < MIRROR_SMOOTH_ROUGHNESS) continue;
      const dr = mat.albedo[0] - r;
      const dg = mat.albedo[1] - g;
      const db = mat.albedo[2] - b;
      const dist = dr * dr + dg * dg + db * db;
      if (dist < bestDist) {
        bestDist = dist;
        bestId = mat.id;
      }
    }
    return bestId;
  }

  getAll(): VoxelMaterialDef[] {
    return Array.from(this.byId.values()).sort((a, b) => a.id - b.id);
  }

  getMaxId(): number {
    return this.maxRegisteredId;
  }

  /**
   * Packs materials [0..maxCount-1] into `MATERIAL_GPU_LUT_VEC4_STRIDE` vec4s each for GPU lookup:
   * - vec4[i*4 + 0] = (albedo.r, albedo.g, albedo.b, roughness)
   * - vec4[i*4 + 1] = (emissive.r, emissive.g, emissive.b, metallic)
   * - vec4[i*4 + 2] = (absorption.r, absorption.g, absorption.b, isTransmissive), as in `getTransmissionLut`
   * - vec4[i*4 + 3] = (textureLayer, uvScaleMeters, share of the emission that lights the scene through the
   *   global illumination: 0 for `glowOnly`, else 1, 0)
   */
  packGpuLut(minSlots = 256): Float32Array {
    const slotCount = Math.max(minSlots, this.maxRegisteredId + 1);
    const floatsPerMaterial = MATERIAL_GPU_LUT_VEC4_STRIDE * 4;
    const lut = new Float32Array(slotCount * floatsPerMaterial);
    const transmission = this.getTransmissionLut();
    for (const mat of this.byId.values()) {
      const base = mat.id * floatsPerMaterial;
      lut[base] = mat.albedo[0];
      lut[base + 1] = mat.albedo[1];
      lut[base + 2] = mat.albedo[2];
      lut[base + 3] = mat.roughness;
      lut[base + 4] = mat.emissive[0];
      lut[base + 5] = mat.emissive[1];
      lut[base + 6] = mat.emissive[2];
      lut[base + 7] = mat.metallic;
      const tBase = mat.id * MATERIAL_TRANSMISSION_LUT_STRIDE;
      lut[base + 8] = transmission[tBase];
      lut[base + 9] = transmission[tBase + 1];
      lut[base + 10] = transmission[tBase + 2];
      lut[base + 11] = transmission[tBase + 3];
      lut[base + 12] = mat.textureLayer;
      lut[base + 13] = mat.uvScaleMeters > 0 ? mat.uvScaleMeters : 1;
      lut[base + 14] = mat.glowOnly ? 0 : 1;
    }
    return lut;
  }

  private registerDefaults(): void {
    this.register({
      id: BUILTIN_MATERIAL_IDS.DAMAGED_CORE,
      name: 'damaged_core',
      textureLayer: 5,
      uvScaleMeters: 0.8,
      albedo: [0.42, 0.4, 0.38],
      roughness: 0.95,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2100,
      durability: 70,
      penetrationDecay: 16,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.CONCRETE,
      name: 'concrete',
      textureLayer: 0,
      uvScaleMeters: 1.2,
      albedo: [0.58, 0.59, 0.6],
      roughness: 0.88,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2400,
      durability: 100,
      penetrationDecay: 22,
      damagedMaterialId: BUILTIN_MATERIAL_IDS.DAMAGED_CORE,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.RED_BRICK,
      name: 'brick',
      textureLayer: 1,
      uvScaleMeters: 1.0,
      albedo: [0.64, 0.27, 0.2],
      roughness: 0.85,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 1900,
      durability: 75,
      penetrationDecay: 15,
      damagedMaterialId: BUILTIN_MATERIAL_IDS.DAMAGED_CORE,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.WOOD_PLANK,
      name: 'wood',
      textureLayer: 2,
      uvScaleMeters: 1.0,
      albedo: [0.62, 0.44, 0.25],
      roughness: 0.72,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 650,
      durability: 30,
      penetrationDecay: 5,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
      name: 'plaster',
      textureLayer: 3,
      uvScaleMeters: 1.6,
      albedo: [0.85, 0.84, 0.8],
      roughness: 0.78,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 1400,
      durability: 45,
      penetrationDecay: 9,
      damagedMaterialId: BUILTIN_MATERIAL_IDS.DAMAGED_CORE,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.DARK_METAL,
      name: 'metal',
      textureLayer: 4,
      uvScaleMeters: 1.0,
      albedo: [0.3, 0.33, 0.36],
      roughness: 0.35,
      metallic: 0.85,
      emissive: [0, 0, 0],
      density: 7800,
      durability: 220,
      penetrationDecay: 45,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.WARM_LAMP,
      name: 'lamp_warm',
      textureLayer: 6,
      uvScaleMeters: 0.8,
      albedo: [0.98, 0.9, 0.72],
      roughness: 0.2,
      metallic: 0.0,
      emissive: [7.5, 5.8, 3.6],
      density: 1200,
      durability: 15,
      penetrationDecay: 4,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.COOL_LAMP,
      name: 'lamp_cool',
      textureLayer: 7,
      uvScaleMeters: 0.8,
      albedo: [0.82, 0.93, 1.0],
      roughness: 0.2,
      metallic: 0.0,
      emissive: [4.5, 6.8, 8.5],
      density: 1200,
      durability: 15,
      penetrationDecay: 4,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.STONE_TILE,
      name: 'stone_tile',
      textureLayer: 8,
      uvScaleMeters: 1.0,
      albedo: [0.68, 0.64, 0.56],
      roughness: 0.62,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2500,
      durability: 95,
      penetrationDecay: 20,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.ASPHALT,
      name: 'asphalt',
      textureLayer: 9,
      uvScaleMeters: 1.6,
      albedo: [0.24, 0.25, 0.27],
      roughness: 0.92,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2300,
      durability: 110,
      penetrationDecay: 25,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.TERRACOTTA,
      name: 'terracotta',
      textureLayer: 10,
      uvScaleMeters: 1.0,
      albedo: [0.78, 0.38, 0.18],
      roughness: 0.68,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2000,
      durability: 65,
      penetrationDecay: 14,
    });

    // See-through glass. `albedo` only colours shards and other places glass is drawn as a plain solid.
    this.register({
      id: BUILTIN_MATERIAL_IDS.GLASS,
      name: 'glass',
      textureLayer: 12,
      uvScaleMeters: 1.0,
      albedo: [0.82, 0.9, 0.9],
      roughness: 0.03,
      metallic: 0.0,
      emissive: [0, 0, 0],
      transmission: [0.95, 0.975, 0.965],
      density: 2500,
      durability: 6,
      penetrationDecay: 3,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.AMBER_GLASS,
      name: 'glass_amber',
      textureLayer: 13,
      uvScaleMeters: 1.0,
      albedo: [0.95, 0.6, 0.15],
      roughness: 0.03,
      metallic: 0.0,
      emissive: [0, 0, 0],
      transmission: [0.96, 0.58, 0.12],
      density: 2500,
      durability: 6,
      penetrationDecay: 3,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.BLUE_GLASS,
      name: 'glass_blue',
      textureLayer: 14,
      uvScaleMeters: 1.0,
      albedo: [0.2, 0.5, 0.95],
      roughness: 0.03,
      metallic: 0.0,
      emissive: [0, 0, 0],
      transmission: [0.18, 0.5, 0.96],
      density: 2500,
      durability: 6,
      penetrationDecay: 3,
    });

    // Metals: `albedo` is the specular colour (reflectance at normal incidence); they have no diffuse colour.
    this.register({
      id: BUILTIN_MATERIAL_IDS.CHROME,
      name: 'chrome',
      textureLayer: 15,
      uvScaleMeters: 1.0,
      albedo: [0.55, 0.56, 0.56],
      roughness: 0.04,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 7190,
      durability: 240,
      penetrationDecay: 48,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.GOLD,
      name: 'gold',
      textureLayer: 16,
      uvScaleMeters: 1.0,
      albedo: [1.0, 0.71, 0.29],
      roughness: 0.1,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 19300,
      durability: 90,
      penetrationDecay: 40,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.COPPER,
      name: 'copper',
      textureLayer: 17,
      uvScaleMeters: 1.0,
      albedo: [0.95, 0.64, 0.54],
      roughness: 0.16,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 8960,
      durability: 120,
      penetrationDecay: 40,
    });

    // Polished non-metals: a clear coat of reflection over the diffuse colour.
    this.register({
      id: BUILTIN_MATERIAL_IDS.POLISHED_MARBLE,
      name: 'marble_polished',
      textureLayer: 18,
      uvScaleMeters: 1.6,
      albedo: [0.8, 0.78, 0.75],
      roughness: 0.06,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2700,
      durability: 90,
      penetrationDecay: 20,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.GLAZED_TILE,
      name: 'tile_glazed',
      textureLayer: 19,
      uvScaleMeters: 1.0,
      albedo: [0.07, 0.08, 0.1],
      roughness: 0.05,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2300,
      durability: 60,
      penetrationDecay: 14,
    });

    // Metals from satin to rough: the rougher the finish, the wider its highlight and the blurrier what it
    // reflects, down to a plain tinted sheen.
    this.register({
      id: BUILTIN_MATERIAL_IDS.BRUSHED_STEEL,
      name: 'steel_brushed',
      textureLayer: 20,
      uvScaleMeters: 1.0,
      albedo: [0.54, 0.55, 0.56],
      roughness: 0.3,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 7850,
      durability: 230,
      penetrationDecay: 48,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.GALVANIZED_STEEL,
      name: 'steel_galvanized',
      textureLayer: 21,
      uvScaleMeters: 1.0,
      albedo: [0.43, 0.46, 0.48],
      roughness: 0.5,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 7850,
      durability: 200,
      penetrationDecay: 45,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.CAST_IRON,
      name: 'iron_cast',
      textureLayer: 22,
      uvScaleMeters: 1.0,
      albedo: [0.14, 0.14, 0.15],
      roughness: 0.75,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 7200,
      durability: 260,
      penetrationDecay: 50,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.BRASS,
      name: 'brass',
      textureLayer: 23,
      uvScaleMeters: 1.0,
      albedo: [0.89, 0.67, 0.26],
      roughness: 0.38,
      metallic: 1.0,
      emissive: [0, 0, 0],
      density: 8500,
      durability: 130,
      penetrationDecay: 40,
    });

    // Rust is an oxide crust: mostly a rough non-metal, with a little bare steel showing through.
    this.register({
      id: BUILTIN_MATERIAL_IDS.RUSTED_STEEL,
      name: 'steel_rusted',
      textureLayer: 24,
      uvScaleMeters: 1.0,
      albedo: [0.28, 0.08, 0.025],
      roughness: 0.9,
      metallic: 0.2,
      emissive: [0, 0, 0],
      density: 7000,
      durability: 150,
      penetrationDecay: 35,
    });

    // Non-metals from glossy to matte.
    this.register({
      id: BUILTIN_MATERIAL_IDS.LACQUERED_WOOD,
      name: 'wood_lacquered',
      textureLayer: 25,
      uvScaleMeters: 1.0,
      albedo: [0.22, 0.07, 0.025],
      roughness: 0.18,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 750,
      durability: 34,
      penetrationDecay: 6,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.POLISHED_CONCRETE,
      name: 'concrete_polished',
      textureLayer: 26,
      uvScaleMeters: 1.6,
      albedo: [0.3, 0.3, 0.31],
      roughness: 0.25,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2400,
      durability: 105,
      penetrationDecay: 22,
      damagedMaterialId: BUILTIN_MATERIAL_IDS.DAMAGED_CORE,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.CERAMIC_TILE,
      name: 'tile_ceramic',
      textureLayer: 27,
      uvScaleMeters: 1.0,
      albedo: [0.83, 0.83, 0.79],
      roughness: 0.14,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2300,
      durability: 40,
      penetrationDecay: 10,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.RED_ENAMEL,
      name: 'enamel_red',
      textureLayer: 28,
      uvScaleMeters: 1.0,
      albedo: [0.45, 0.015, 0.012],
      roughness: 0.3,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 2700,
      durability: 90,
      penetrationDecay: 25,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.BLUE_PLASTIC,
      name: 'plastic_blue',
      textureLayer: 29,
      uvScaleMeters: 1.0,
      albedo: [0.035, 0.16, 0.35],
      roughness: 0.45,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 1200,
      durability: 25,
      penetrationDecay: 4,
    });

    this.register({
      id: BUILTIN_MATERIAL_IDS.RUBBER,
      name: 'rubber',
      textureLayer: 30,
      uvScaleMeters: 0.8,
      albedo: [0.02, 0.02, 0.022],
      roughness: 0.9,
      metallic: 0.0,
      emissive: [0, 0, 0],
      density: 1150,
      durability: 40,
      penetrationDecay: 8,
    });
  }
}
