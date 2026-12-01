# Potato Engine

[English](./README.md) | **简体中文**

[![WebGPU](https://img.shields.io/badge/Graphics-WebGPU%20Only-0066ff)](https://www.w3.org/TR/webgpu/)
[![Three.js](https://img.shields.io/badge/Three.js-r187%20%2B%20TSL-black)](https://threejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178c6)](https://www.typescriptlang.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)

**Potato Engine** 是一款纯 **WebGPU** 驱动的 `0.1m` 高精度可破坏体素引擎，融合 **Lumen 风格的实时多弹射全局光照与光泽反射**、**物理大气天空** 与 **Teardown 式的连通性建筑坍塌破坏**。

引擎源自 [《土豆召唤》（Call of Potato）](https://github.com/zhing2006/call-of-potato)，在架构上与具体游戏业务完全解耦：渲染层支持 WebGPU 桌面浏览器与 Electron 应用，核心无头仿真层可直接运行在浏览器 Worker 以及 Node.js / Bun 服务端。

---

## 核心特性

- **0.1m 两级稀疏体素引擎**：通过 `8³` 稀疏砖块索引（`Empty` 全空 / `Uniform Solid` 全满同材质 / `Mixed` 混合块）与 64-bit 宏块占用掩码，在 WebGPU 单 Buffer 128 MiB 保底预算内支撑最高 `256m × 128m × 256m`（约 84 亿体素坐标）的场景规模；支持单砖块 `1 KiB` 增量上传、Web Worker 池异步 Greedy Meshing，以及基于 `DataArrayTexture` 的体素体局部物理尺度贴图平铺（远景零渗色、断墙旋转不滑移）。
- **真 Lumen 双层全局光照、光泽反射与 SVGF 降噪**：纯 Compute Shader 整数 Amanatides & Woo 分级 DDA 光线追踪，由下层 **3D 世界空间辐射缓存**（跨帧无限次漫反射反弹累积）与上层 **屏幕空间辐射探针** 协同工作；采用随机采样、亚像素平面校验时域重投影以及面向漫反射 GI 与光泽反射的边缘保持 Ā-Trous 小波降噪。
- **点光与聚光**：解析的局部光源，和太阳一样朝灯走体素阴影射线、穿过玻璃时染色；屏幕上逐灯计算、没有噪点，反弹光每条射线随机挑一盏灯，交给多帧累积。灯具材质可设 `glowOnly`，只发光给人看，不重复照明。
- **物理大气天空与自动曝光**：集成 `@takram/three-atmosphere` 与 `astronomy-engine`，支持按时空经纬度计算日月星历、物理天空辐亮度、自动曝光与电影级色调映射。
- **Teardown 式连通性断裂坍塌**：局部破坏后增量执行 3D 洪水连通性检测，自动将悬空结构剥离为由 `@dimforge/rapier3d-simd-compat` 驱动的动态体素刚体（贪心聚合复合长方体碰撞），支持倒地断墙二次打穿、自动跨越 `≤ 0.32m` 碎砖台阶，以及旋转动态体素块内部的稀疏 `8³` 实时光追受光与投影。
- **无头确定性仿真与多源资产管线**：`@potato-engine/core` 采用 60Hz 固定步长推进，零 DOM / 零 `Three.js` 依赖（同一套核心代码同时驱动本地单机与 Node.js / Bun 权威联机服务端）；内置声明式 CSG 画刷、MagicaVoxel `.vox` 解析器，以及支持闭合内芯自动填实的 Blender `.glb` 体素化器（`.vmap` 二进制烘焙）。

---

## 包结构

```mermaid
flowchart TB
  Sandbox["@potato-engine/sandbox<br/>交互式 WebGPU 沙盒"]
  Renderer["@potato-engine/renderer<br/>WebGPU · TSL · Lumen GI + 反射 · 大气天空 · Worker 网格池"]
  Tools["@potato-engine/tools<br/>CLI .glb 实心体素化烘焙 -> .vmap"]
  Core["@potato-engine/core<br/>无头 60Hz 仿真 · 稀疏体素 · DDA · Rapier3D SIMD"]

  Sandbox --> Renderer
  Sandbox --> Core
  Renderer --> Core
  Tools --> Core
```

```text
potato-engine/
├── core/              # @potato-engine/core：无头体素存储、CSG、.vox/.glb 导入、DDA 射线、Rapier3D 物理仿真
├── renderer/          # @potato-engine/renderer：WebGPU 守卫、Worker 贪心网格、Lumen GI + SVGF、大气天空、清深度前景层、3D 音效
├── tools/             # @potato-engine/tools：离线 .glb -> .vmap 二进制体素包烘焙 CLI（potato-voxelize）
├── examples/
│   └── sandbox/       # @potato-engine/sandbox：交互式 WebGPU 沙盒，用于验证引擎功能和测试性能
└── patches/           # 面向 Three.js r187 WebGPU 的 @takram/three-atmosphere 与 @takram/three-geospatial 兼容补丁
```

---

## 环境要求

- **Node.js** `>= 24.0.0`
- **pnpm** `>= 12.0.0`
- **支持 WebGPU 的现代桌面浏览器**（开启硬件加速的 Chrome、Edge、Firefox 或 Safari；不提供 WebGL2 降级回退）。
  > _提示：浏览器仅在安全上下文（`http://localhost` 或 `https://`）下暴露 WebGPU 接口。_

---

## 开发与验证

```bash
# 安装工作区依赖
pnpm install

# 启动交互式 WebGPU 沙盒（默认 http://localhost:5173）
pnpm dev

# 构建沙盒生产包
pnpm build

# 并行运行全工作区 Vitest 单元与物理测试套件
pnpm test

# 运行 TypeScript 工程引用类型检查
pnpm typecheck

# 运行 Biome 代码格式与静态检查
pnpm check
```

> _提示：这些脚本不会自动安装依赖。引擎作为某个游戏的子模块检出时，请在游戏仓库根目录安装依赖、运行测试和检查；`pnpm dev` 与 `pnpm build` 在这里也能直接用。_

### 沙盒操作说明

| 按键 / 操作               | 说明                                                                          |
| :------------------------ | :---------------------------------------------------------------------------- |
| **点击画面** / `ESC`      | 锁定 / 解锁鼠标自由视角                                                       |
| `W` `A` `S` `D` + `Shift` | 移动镜头（飞行模式下 `Space` 上升 / `C` 下降；步行模式下 `Space` 跳跃）       |
| **鼠标左键**              | `0.25m` 精准凿洞（可在暗室墙面开孔测试阳光射入与多次反弹亮屋）                |
| **鼠标右键**              | `0.75m` 爆破拆除（可炸断承重柱触发屋顶坍塌，或对落地断墙二次破坏）            |
| `G`                       | 切换 **自由飞行** / **体素碰撞步行** 模式（自动跨越 `≤ 0.32m` 碎石台阶）      |
| **右上角调试面板**        | 一键破墙漏光与断柱塌顶演示、`32³` / `16³` 区块对比、`.vox` 与 `.glb` 实体生成 |

---

## 最小接入示例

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

## 开源协议

本项目基于 [Apache License 2.0](./LICENSE) 协议开源。
