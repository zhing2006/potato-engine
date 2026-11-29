import {
  DataArrayTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  RepeatWrapping,
  RGBAFormat,
  SRGBColorSpace,
  UnsignedByteType,
} from 'three/webgpu';

export const VOXEL_TEXTURE_LAYER_COUNT = 31;
export const DEFAULT_VOXEL_TEXTURE_SIZE = 128;

function hash2d(x: number, y: number, seed: number): number {
  let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  h = ((h ^ (h >>> 13)) * 1274126177) | 0;
  return ((h ^ (h >>> 16)) >>> 0) / 0xffffffff;
}

/** Value noise repeating every `period` cells along x and every `periodY` cells along y (`period` if omitted). */
function valueNoiseTileable(
  x: number,
  y: number,
  period: number,
  seed: number,
  periodY = period,
): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);

  const x0 = ((ix % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y0 = ((iy % periodY) + periodY) % periodY;
  const y1 = (y0 + 1) % periodY;

  const a = hash2d(x0, y0, seed);
  const b = hash2d(x1, y0, seed);
  const c = hash2d(x0, y1, seed);
  const d = hash2d(x1, y1, seed);

  const k0 = a + (b - a) * ux;
  const k1 = c + (d - c) * ux;
  return k0 + (k1 - k0) * uy;
}

function clampByte(v: number): number {
  return Math.max(0, Math.min(255, Math.round(v)));
}

export type VoxelTexturePixelWriter = (
  layer: number,
  x: number,
  y: number,
  r: number,
  g: number,
  b: number,
) => void;

export type ExtraVoxelLayersPainter = (
  baseLayerCount: number,
  size: number,
  writePixel: VoxelTexturePixelWriter,
) => void;

/**
 * Generates self-authored procedural tileable textures into a `DataArrayTexture`.
 * Each layer corresponds to `VoxelMaterialDef.textureLayer`:
 * 0: concrete, 1: red brick, 2: wood planks, 3: white plaster, 4: dark metal,
 * 5: damaged core, 6: warm lamp, 7: cool lamp, 8: stone tile, 9: asphalt, 10: terracotta, 11: olive trim,
 * 12: glass, 13: amber glass, 14: blue glass, 15: chrome, 16: gold, 17: copper, 18: polished marble, 19: glazed tile,
 * 20: brushed steel, 21: galvanized steel, 22: cast iron, 23: brass, 24: rusted steel, 25: lacquered wood,
 * 26: polished concrete, 27: ceramic tile, 28: red enamel, 29: blue plastic, 30: rubber
 */
export function createProceduralVoxelTextureArray(
  size = DEFAULT_VOXEL_TEXTURE_SIZE,
): DataArrayTexture {
  return createExtendedProceduralVoxelTextureArray(0, undefined, size);
}

/**
 * Builds the engine's base procedural texture array plus `extraLayerCount` caller-authored layers appended
 * right after `VOXEL_TEXTURE_LAYER_COUNT`, keeping base layer indices stable across engine updates.
 */
export function createExtendedProceduralVoxelTextureArray(
  extraLayerCount: number,
  paintExtraLayers?: ExtraVoxelLayersPainter,
  size = DEFAULT_VOXEL_TEXTURE_SIZE,
): DataArrayTexture {
  const baseLayers = VOXEL_TEXTURE_LAYER_COUNT;
  const layers = baseLayers + Math.max(0, extraLayerCount | 0);
  const pixelsPerLayer = size * size;
  const data = new Uint8Array(pixelsPerLayer * layers * 4);

  const writePixel: VoxelTexturePixelWriter = (layer, x, y, r, g, b) => {
    const idx = ((layer * size + y) * size + x) * 4;
    data[idx] = clampByte(r);
    data[idx + 1] = clampByte(g);
    data[idx + 2] = clampByte(b);
    data[idx + 3] = 255;
  };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const nFine = valueNoiseTileable(u * 32, v * 32, 32, 11);
      const nMed = valueNoiseTileable(u * 8, v * 8, 8, 23);

      // Layer 0: Architectural Concrete (subtle formwork panel lines + aggregate pores)
      {
        const seam = x < 2 || y < 2 ? -18 : 0;
        const pore = hash2d(x, y, 101) > 0.96 ? -24 : 0;
        const base = 168 + (nMed - 0.5) * 24 + (nFine - 0.5) * 14 + seam + pore;
        writePixel(0, x, y, base * 0.98, base, base * 1.02);
      }

      // Layer 1: Running-Bond Red Brick
      {
        const rows = 6;
        const cols = 3;
        const ry = v * rows;
        const rowIdx = Math.floor(ry);
        const rowFrac = ry - rowIdx;
        const cx = u * cols + (rowIdx % 2 === 1 ? 0.5 : 0);
        const colIdx = Math.floor(cx) % cols;
        const colFrac = cx - Math.floor(cx);

        const isMortar = rowFrac < 0.1 || colFrac < 0.05;
        if (isMortar) {
          const m = 175 + (nFine - 0.5) * 22;
          writePixel(1, x, y, m, m * 0.97, m * 0.92);
        } else {
          const brickTone = hash2d(colIdx, rowIdx, 77);
          const r = 172 + (brickTone - 0.5) * 34 + (nFine - 0.5) * 18;
          const g = 78 + (brickTone - 0.5) * 18 + (nFine - 0.5) * 12;
          const b = 58 + (brickTone - 0.5) * 14 + (nFine - 0.5) * 10;
          writePixel(1, x, y, r, g, b);
        }
      }

      // Layer 2: Wood Planks
      {
        const plankCount = 4;
        const py = v * plankCount;
        const plankIdx = Math.floor(py);
        const plankFrac = py - plankIdx;
        const grain = valueNoiseTileable(u * 4, v * 48, 48, 303 + plankIdx);
        const gap = plankFrac < 0.04 ? -45 : 0;
        const tone = (hash2d(plankIdx, 0, 55) - 0.5) * 20;
        const r = 178 + tone + (grain - 0.5) * 30 + gap;
        const g = 132 + tone * 0.8 + (grain - 0.5) * 24 + gap;
        const b = 82 + tone * 0.5 + (grain - 0.5) * 16 + gap;
        writePixel(2, x, y, r, g, b);
      }

      // Layer 3: Warm White Interior Plaster (great for bouncing GI!)
      {
        const base = 228 + (nMed - 0.5) * 10 + (nFine - 0.5) * 8;
        writePixel(3, x, y, base, base * 0.99, base * 0.95);
      }

      // Layer 4: Brushed Dark Metal Panel
      {
        const brush = valueNoiseTileable(u * 64, v * 6, 64, 404);
        const bevel = x < 3 || y < 3 || x > size - 3 || y > size - 3 ? -22 : 0;
        const rivet =
          Math.hypot(x - 8, y - 8) < 2.5 ||
          Math.hypot(x - (size - 8), y - 8) < 2.5 ||
          Math.hypot(x - 8, y - (size - 8)) < 2.5 ||
          Math.hypot(x - (size - 8), y - (size - 8)) < 2.5
            ? 28
            : 0;
        const m = 98 + (brush - 0.5) * 20 + bevel + rivet;
        writePixel(4, x, y, m * 0.94, m * 0.98, m * 1.05);
      }

      // Layer 5: Damaged Fractured Concrete Core
      {
        const crag = valueNoiseTileable(u * 16, v * 16, 16, 509);
        const gravel = hash2d(x, y, 613);
        const base = 118 + (crag - 0.5) * 48 + (gravel - 0.5) * 32;
        writePixel(5, x, y, base * 1.02, base * 0.98, base * 0.93);
      }
      writePixel(6, x, y, 255, 240, 205);
      writePixel(7, x, y, 215, 242, 255);

      // Layer 8: Courtyard Stone Pavers
      {
        const gx = (u * 2) % 1;
        const gy = (v * 2) % 1;
        const grout = gx < 0.04 || gy < 0.04 ? -32 : 0;
        const s = 188 + (nMed - 0.5) * 22 + (nFine - 0.5) * 14 + grout;
        writePixel(8, x, y, s, s * 0.96, s * 0.88);
      }

      // Layer 9: Dark Asphalt
      {
        const spec = (hash2d(x, y, 919) - 0.5) * 30;
        const a = 76 + (nFine - 0.5) * 16 + spec;
        writePixel(9, x, y, a, a * 1.01, a * 1.04);
      }

      // Layer 10: Warm Terracotta Floor Tile (vivid warm sunlight color bounce!)
      {
        const tx = (u * 3) % 1;
        const ty = (v * 3) % 1;
        const grout = tx < 0.045 || ty < 0.045;
        if (grout) {
          const gVal = 152 + (nFine - 0.5) * 18;
          writePixel(10, x, y, gVal, gVal * 0.95, gVal * 0.88);
        } else {
          const tTone = (nMed - 0.5) * 22 + (nFine - 0.5) * 12;
          writePixel(10, x, y, 214 + tTone, 118 + tTone * 0.6, 68 + tTone * 0.4);
        }
      }

      // Layer 11: Olive Tactical Trim
      {
        const o = 112 + (nMed - 0.5) * 18 + (nFine - 0.5) * 12;
        writePixel(11, x, y, o * 0.86, o * 1.02, o * 0.78);
      }

      // Layers 12-14: Glass (only seen on shards and other places glass is drawn as a plain solid)
      writePixel(12, x, y, 232, 242, 242);
      writePixel(13, x, y, 248, 204, 108);
      writePixel(14, x, y, 124, 188, 249);

      // Layers 15-17: Metals. The texture is the specular colour, so it stays nearly flat: a mirror shows
      // any pattern in it as a pattern in the reflection.
      {
        const m = (nMed - 0.5) * 4;
        writePixel(15, x, y, 196 + m, 198 + m, 198 + m);
        writePixel(16, x, y, 255, 219 + m, 145 + m);
        writePixel(17, x, y, 249 + m, 208 + m, 193 + m);
      }

      // Layer 18: Polished Marble (pale slab with soft grey veins)
      {
        const warp = valueNoiseTileable(u * 4, v * 4, 4, 57) * 6;
        const vein = Math.abs(Math.sin((u * 2 + v * 3) * Math.PI + warp));
        const veinDark = vein < 0.08 ? (0.08 - vein) * 520 : 0;
        const s = 232 + (nMed - 0.5) * 10 - veinDark;
        writePixel(18, x, y, s, s * 0.985, s * 0.96);
      }

      // Layer 19: Dark Glazed Tile (thin pale grout lines every half meter of UV)
      {
        const gx = (u * 2) % 1;
        const gy = (v * 2) % 1;
        if (gx < 0.02 || gy < 0.02) {
          writePixel(19, x, y, 118, 120, 124);
        } else {
          const t = 78 + (nMed - 0.5) * 6;
          writePixel(19, x, y, t * 0.94, t, t * 1.1);
        }
      }

      // Layer 20: Brushed Steel (fine streaks along U, as left by a belt sander)
      {
        const streak = valueNoiseTileable(u * 4, v * 128, 4, 2011, 128);
        const fine = valueNoiseTileable(u * 16, v * 128, 16, 2029, 128);
        const s = 194 + (streak - 0.5) * 16 + (fine - 0.5) * 8;
        writePixel(20, x, y, s * 0.99, s, s * 1.01);
      }

      // Layer 21: Galvanized Steel (zinc spangle: a patchwork of flat crystals of slightly different tone)
      {
        const cells = 10;
        const gx = u * cells;
        const gy = v * cells;
        let nearest = 9;
        let tone = 0;
        for (let oy = -1; oy <= 1; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            const cellX = Math.floor(gx) + ox;
            const cellY = Math.floor(gy) + oy;
            const wrapX = ((cellX % cells) + cells) % cells;
            const wrapY = ((cellY % cells) + cells) % cells;
            const dx = cellX + hash2d(wrapX, wrapY, 2111) - gx;
            const dy = cellY + hash2d(wrapX, wrapY, 2113) - gy;
            const dist = dx * dx + dy * dy;
            if (dist < nearest) {
              nearest = dist;
              tone = hash2d(wrapX, wrapY, 2129);
            }
          }
        }
        const s = 178 + (tone - 0.5) * 30 + (nFine - 0.5) * 6;
        writePixel(21, x, y, s * 0.96, s * 1.0, s * 1.03);
      }

      // Layer 22: Cast Iron (dark, with the sand-mould grain it was poured in)
      {
        const grain = (hash2d(x, y, 2203) - 0.5) * 22;
        const s = 102 + (nMed - 0.5) * 14 + grain;
        writePixel(22, x, y, s, s, s * 1.04);
      }

      // Layer 23: Brass (warm yellow, lightly brushed)
      {
        const streak = valueNoiseTileable(u * 4, v * 96, 4, 2309, 96);
        const m = (streak - 0.5) * 12;
        writePixel(23, x, y, 242 + m, 214 + m, 140 + m);
      }

      // Layer 24: Rusted Steel (orange bloom over dark brown scale, pitted)
      {
        const bloom = valueNoiseTileable(u * 6, v * 6, 6, 2411);
        const scale = valueNoiseTileable(u * 24, v * 24, 24, 2417);
        const t = Math.min(1, Math.max(0, (bloom - 0.3) * 1.8 + (scale - 0.5) * 0.6));
        const pit = hash2d(x, y, 2423) > 0.94 ? -26 : 0;
        writePixel(24, x, y, 112 + t * 68 + pit, 58 + t * 38 + pit, 32 + t * 12 + pit);
      }

      // Layer 25: Lacquered Wood (dark reddish boards under a clear varnish)
      {
        const plankCount = 4;
        const py = v * plankCount;
        const plankIdx = Math.floor(py);
        const plankFrac = py - plankIdx;
        const grain = valueNoiseTileable(u * 3, v * 64, 3, 2503 + plankIdx, 64);
        const gap = plankFrac < 0.025 ? -30 : 0;
        const tone = (hash2d(plankIdx, 3, 2521) - 0.5) * 18;
        const base = tone + (grain - 0.5) * 26 + gap;
        writePixel(25, x, y, 130 + base, 74 + base * 0.7, 42 + base * 0.45);
      }

      // Layer 26: Polished Concrete (ground smooth: cloudy, with a few exposed aggregate specks)
      {
        const cloud = valueNoiseTileable(u * 4, v * 4, 4, 2609);
        const speck = hash2d(x, y, 2617) > 0.985 ? 20 : 0;
        const s = 148 + (cloud - 0.5) * 22 + (nFine - 0.5) * 6 + speck;
        writePixel(26, x, y, s * 0.99, s, s * 1.02);
      }

      // Layer 27: White Ceramic Tile (four tiles per meter of UV, thin grey grout)
      {
        const gx = (u * 4) % 1;
        const gy = (v * 4) % 1;
        if (gx < 0.04 || gy < 0.04) {
          writePixel(27, x, y, 168, 168, 164);
        } else {
          const s = 236 + (nMed - 0.5) * 6;
          writePixel(27, x, y, s, s, s * 0.975);
        }
      }

      // Layers 28-29: Enamel and plastic are plain colours; their finish is what tells them apart
      writePixel(28, x, y, 178, 32 + (nMed - 0.5) * 4, 28);
      writePixel(29, x, y, 52, 110 + (nMed - 0.5) * 6, 160);

      // Layer 30: Rubber (black mat with a fine raised stud pattern)
      {
        const sx = (u * 16) % 1;
        const sy = (v * 16) % 1;
        const stud = Math.hypot(sx - 0.5, sy - 0.5) < 0.28 ? 12 : 0;
        const s = 34 + stud + (nFine - 0.5) * 6;
        writePixel(30, x, y, s, s, s * 1.05);
      }
    }
  }

  if (extraLayerCount > 0 && paintExtraLayers) {
    paintExtraLayers(baseLayers, size, writePixel);
  }

  const tex = new DataArrayTexture(data, size, size, layers);
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.colorSpace = SRGBColorSpace;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.magFilter = LinearFilter;
  tex.anisotropy = 8;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}
