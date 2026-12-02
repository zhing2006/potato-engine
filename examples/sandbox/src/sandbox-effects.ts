import type { Vec3Tuple, VfxEffectDefinition } from '@potato-engine/renderer';

/**
 * The sandbox's sample effect, to check the engine's effect rendering on its own: a campfire, a glowing volume
 * with a flickering light that casts shadows. The game keeps its own effects and tunes them in its viewer.
 */
export const SANDBOX_CAMPFIRE: VfxEffectDefinition = {
  kind: 'volume',
  cellSize: 0.1,
  size: [16, 20, 16],
  origin: [0.5, 0, 0.5],
  shape: {
    type: 'cone',
    center: [0, 0, 0],
    size: [0.55, 1.5, 0.04],
    up: [0, 1, 0],
    softness: 0.35,
  },
  noise: { frequency: 2.4, octaves: 3, strength: 1.2, scroll: [0, 1.5, 0] },
  color: {
    gradient: [
      { t: 0, color: [0, 0, 0] },
      { t: 0.2, color: [0.25, 0.02, 0] },
      { t: 0.45, color: [1.4, 0.3, 0.03] },
      { t: 0.75, color: [2.8, 1.3, 0.28] },
      { t: 1, color: [4.2, 3.4, 2] },
    ],
    brightness: 2,
    heightFalloff: 0.45,
  },
  extinction: 8,
  lifetime: {
    seconds: 4,
    loop: true,
    size: [],
    density: [],
    brightness: [[0, 1.1]],
  },
  light: {
    color: [1, 0.55, 0.22],
    intensity: 1.8,
    rangeMeters: 5,
    offset: [0, 0.45, 0],
    flicker: { amplitude: 0.25, speed: 9 },
  },
};

/**
 * Where the campfire burns: on the floor in the middle of the plaza, under the roof slab, so its light shows on
 * the slab and the four pillars. The plaza view looks at it.
 */
export const SANDBOX_CAMPFIRE_POSITION: Vec3Tuple = [30.6, 0.8, 19.6];
