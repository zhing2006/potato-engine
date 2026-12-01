# Potato Engine

**English** | [简体中文](./README_CN.md)

[![WebGPU](https://img.shields.io/badge/Graphics-WebGPU%20Only-0066ff)](https://www.w3.org/TR/webgpu/)
[![Three.js](https://img.shields.io/badge/Three.js-r187%20%2B%20TSL-black)](https://threejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178c6)](https://www.typescriptlang.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)

**Potato Engine** is a **WebGPU-only** `0.1m` destructible voxel engine featuring **Lumen-inspired real-time multi-bounce global illumination & glossy reflections**, **physically-based atmospheric sky**, and **Teardown-style structural collapse**.

Originally built for [Call of Potato](https://github.com/zhing2006/call-of-potato), the engine is decoupled from game-specific logic and runs in WebGPU-capable desktop browsers as well as Electron apps, with a pure headless simulation core that also runs on Node.js and Bun.

---

## Highlights

- **0.1m Two-Tier Sparse Voxel Engine**: Supports bounded arenas up to `256m × 128m × 256m` (~8.4 billion voxel coordinates) within WebGPU's 128 MiB storage buffer budget via `8³` sparse brick indirection (`Empty` / `Uniform Solid` / `Mixed`), 64-bit macro occupancy masks, incremental 1 KiB per-brick GPU uploads, Web Worker greedy meshing, and `DataArrayTexture` volume-local physical tiling with zero atlas bleeding.
- **Lumen-Style Real-Time GI, Glossy Reflections & SVGF Denoising**: Pure compute-shader hierarchical integer Amanatides & Woo DDA raytracer combining a **3D World-Space Radiance Cache** (infinite multi-bounce frame accumulation) with **Screen-Space Radiance Probes**, stochastic sampling, sub-pixel plane-validated temporal reprojection, and edge-stopping Ā-Trous wavelet denoising for both diffuse GI and glossy reflections.
- **Point & Spot Lights**: Analytic local lights that trace voxel shadow rays toward the light like the Sun does, tinted through glass; lit per light on screen without noise, with bounced light sampling one light per ray and leaving the noise to temporal accumulation. Fixture materials can be `glowOnly`, glowing to the eye without lighting the scene twice.
- **Physically-Based Sky & Exposure**: Integrates `@takram/three-atmosphere` and `astronomy-engine` for solar/lunar ephemeris, physical sky radiance, auto-exposure, and filmic tone mapping.
- **Teardown-Inspired Structural Collapse**: Incremental 3D flood-fill connectivity analysis detaches unsupported walls and roofs into dynamic rigid bodies driven by `@dimforge/rapier3d-simd-compat` with greedy-merged compound cuboids, secondary voxel destruction, automatic rubble stair-stepping (`≤ 0.32m`), and exact local sparse-voxel GI raytracing on rotating debris.
- **Headless Simulation & Multi-Format Asset Pipeline**: `@potato-engine/core` runs at a deterministic 60 Hz fixed timestep with zero DOM or `Three.js` dependencies (ready for both local single-player and authoritative Node.js / Bun servers), paired with declarative CSG brushes, a MagicaVoxel `.vox` importer, and a Blender `.glb` watertight solid voxelizer (`.vmap` binary baking).

---

## Packages

```mermaid
flowchart TB
  Sandbox["@potato-engine/sandbox<br/>Interactive WebGPU Sandbox"]
  Renderer["@potato-engine/renderer<br/>WebGPU · TSL · Lumen GI + Reflections · Sky · Worker Meshing"]
  Tools["@potato-engine/tools<br/>CLI .glb Solid Voxelizer -> .vmap"]
  Core["@potato-engine/core<br/>Headless 60Hz Sim · Sparse Bricks · DDA · Rapier3D SIMD"]

  Sandbox --> Renderer
  Sandbox --> Core
  Renderer --> Core
  Tools --> Core
```

```text
potato-engine/
├── core/              # @potato-engine/core: headless voxel storage, CSG, .vox/.glb importers, DDA, Rapier3D physics
├── renderer/          # @potato-engine/renderer: WebGPU guard, Worker greedy meshing, Lumen GI + SVGF, sky, foreground pass, 3D audio
├── tools/             # @potato-engine/tools: offline .glb -> .vmap binary voxel baker CLI (potato-voxelize)
├── examples/
│   └── sandbox/       # @potato-engine/sandbox: interactive WebGPU sandbox for verifying and benchmarking the engine
└── patches/           # pnpm patches for @takram/three-atmosphere & @takram/three-geospatial (Three.js r187 WebGPU)
```

---

## Prerequisites

- **Node.js** `>= 24.0.0`
- **pnpm** `>= 12.0.0`
- **WebGPU-capable desktop browser** (Chrome, Edge, Firefox, or Safari with hardware acceleration enabled; WebGL2 fallback is intentionally disabled).
  > _Note: WebGPU requires a secure context (`http://localhost` or `https://`)._

---

## Development

```bash
# Install workspace dependencies
pnpm install

# Launch the interactive WebGPU sandbox at http://localhost:5173
pnpm dev

# Production bundle of the sandbox
pnpm build

# Run parallel Vitest unit & physics suite across all packages
pnpm test

# Run TypeScript project-reference typecheck
pnpm typecheck

# Run Biome formatting & static analysis check
pnpm check
```

> _Note: Scripts never install dependencies on their own. When the engine is checked out as a submodule of a game, install, test and check from the game's root; `pnpm dev` and `pnpm build` also work from here._

### Sandbox Controls

| Input / Action            | Description                                                                                     |
| :------------------------ | :---------------------------------------------------------------------------------------------- |
| **Click Canvas** / `ESC`  | Lock / unlock mouse pointer for free-look                                                       |
| `W` `A` `S` `D` + `Shift` | Move camera (`Space` up / `C` down in fly mode; `Space` jump in walk mode)                      |
| **Left Mouse Button**     | Carve a precise `0.25m` hole (test sunlight shafts & multi-bounce GI in dark rooms)             |
| **Right Mouse Button**    | Trigger a `0.75m` demolition blast (sever load-bearing pillars & shatter fallen slabs)          |
| `G`                       | Toggle between **Free-Fly** and **Swept-AABB Walk** mode (auto-steps over `≤ 0.32m` rubble)     |
| **Top-Right Debug Panel** | One-click GI breach & roof collapse demos, `32³` / `16³` chunk toggle, `.vox` & `.glb` spawners |

---

## Minimal Usage

```ts
import {
  BUILTIN_MATERIAL_IDS,
  hollowRoom,
  initPhysicsEngine,
  SimulationWorld,
  VoxelVolume,
} from '@potato-engine/core';
import { EngineRenderer } from '@potato-engine/renderer';

await initPhysicsEngine();

const volume = new VoxelVolume({ sizeX: 320, sizeY: 160, sizeZ: 320, chunkSize: 32 });
hollowRoom(volume, {
  minX: 80,
  minY: 8,
  minZ: 80,
  maxX: 200,
  maxY: 48,
  maxZ: 200,
  wallThickness: 3,
  outerWallMaterial: BUILTIN_MATERIAL_IDS.RED_BRICK,
  innerWallMaterial: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
  floorMaterial: BUILTIN_MATERIAL_IDS.TERRACOTTA,
});

const simulation = new SimulationWorld({ staticVolume: volume });
const engine = await EngineRenderer.create({
  canvas: document.querySelector('canvas')!,
  simulation,
});
engine.camera.position.set(4, 3.2, 4);
engine.camera.lookAt(14, 2.4, 14);

engine.renderer.setAnimationLoop((time) => {
  engine.renderTick(time);
});
```

---

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
