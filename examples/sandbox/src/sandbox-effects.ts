import type { Vec3Tuple, VfxEffectDefinition } from '@potato-engine/renderer';

/**
 * The sandbox's sample effect, to check the engine's effect rendering on its own: a stylized campfire with a
 * stepped glowing flame volume, rising buoyant embers, and a flickering shadow-casting light.
 */
export const SANDBOX_CAMPFIRE: VfxEffectDefinition = {
  kind: 'compound',
  loop: true,
  layers: [
    {
      name: 'flame-body',
      kind: 'volume',
      cellSize: 0.1,
      size: [26, 28, 26],
      origin: [0.5, 0, 0.5],
      shape: {
        type: 'cone',
        center: [0, 0, 0],
        size: [0.52, 1.75, 0.04],
        up: [0, 1, 0],
        softness: 0.32,
      },
      noise: {
        frequency: 1.65,
        octaves: 3,
        strength: 1.25,
        scroll: [0.18, 2.35, 0.08],
        shapeWarp: 0.54,
        shapeWarpScale: 0.75,
        warp: 0.26,
        densityFloor: 0.14,
      },
      color: {
        gradient: [
          { t: 0, color: [0.015, 0.012, 0.016] },
          { t: 0.2, color: [0.28, 0.018, 0.005] },
          { t: 0.4, color: [0.8, 0.085, 0.008] },
          { t: 0.62, color: [1.5, 0.28, 0.015] },
          { t: 0.84, color: [2.3, 0.96, 0.06] },
          { t: 1, color: [3.3, 2.25, 0.58] },
        ],
        brightness: 1,
        heightFalloff: 0.42,
        steps: 6,
      },
      extinction: 9,
      lifetime: {
        seconds: 4,
        loop: true,
        size: [],
        density: [],
        brightness: [[0, 1.05]],
      },
    },
    {
      name: 'embers',
      kind: 'particles',
      cellSize: 0.05,
      offset: [0, 0.3, 0],
      lifetime: {
        seconds: 4,
        loop: true,
        size: [],
        density: [],
        brightness: [],
      },
      particles: {
        count: 0,
        rate: 7,
        spawnRadius: [0.3, 0.15, 0.3],
        speed: [0.35, 0.9],
        spreadDeg: 35,
        direction: [0, 1, 0],
        gravity: -1.4,
        drag: 1.5,
        turbulence: { amplitude: 2.4, frequency: 1.5 },
        collision: 'bounce',
        bounce: 0.25,
        friction: 0.8,
        life: [0.9, 1.9],
        color: [
          { t: 0, color: [1, 0.85, 0.25] },
          { t: 0.45, color: [1, 0.38, 0.04] },
          { t: 1, color: [0.45, 0.05, 0.02] },
        ],
        colorSteps: 4,
        emissive: [
          [0, 10],
          [0.55, 5],
          [1, 0.2],
        ],
      },
    },
    {
      name: 'fire-light',
      kind: 'light',
      lifetime: {
        seconds: 4,
        loop: true,
        size: [],
        density: [],
        brightness: [],
      },
      light: {
        color: [1, 0.52, 0.18],
        intensity: 2.0,
        rangeMeters: 5,
        offset: [0, 0.5, 0],
        flicker: { amplitude: 0.25, speed: 9 },
      },
    },
  ],
};

/**
 * Where the campfire burns: on the floor in the middle of the plaza, under the roof slab, so its light shows on
 * the slab and the four pillars. The plaza view looks at it.
 */
export const SANDBOX_CAMPFIRE_POSITION: Vec3Tuple = [30.6, 0.8, 19.6];
