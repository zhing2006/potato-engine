import { moonlightFraction } from './celestial.ts';

/** Luminance in cd/m^2 of one atmosphere radiance unit (the tables are normalized to the Sun's luminous efficacy). */
export const ATMOSPHERE_NITS_PER_UNIT = 75717;

/** The Sun this far below the horizon, in degrees, hands the direct light and the shadows to the Moon. */
const MOON_KEY_SUN_DEG = -2;
/** With the Sun higher than this the air's scattering of moonlight is not worked out. */
const MOON_SKY_SUN_DEG = 3;
/** The lowest Sun the scattering tables hold, and the Sun at the end of astronomical twilight, in degrees. */
const TABLES_END_DEG = -12;
const TWILIGHT_END_DEG = -18;
/** A body this far below the horizon is not drawn and scatters no light. */
const BODY_GONE_DEG = -3;
/** What the twilight's light away from the Sun is multiplied by with the Sun 5 degrees down, before its luminance is put back. */
const TWILIGHT_BLUE = [0.55, 0.85, 1.5] as const;

export interface SkyLightParams {
  /** Multiplier on the direct light of the Sun and the Moon (default 1). */
  sunIntensity: number;
  /** Multiplier on the light scattered by the air (default 1). */
  skyIntensity: number;
  /**
   * How many times brighter than life the moonlit night is drawn (default 10): real moonlight is below what the
   * exposure range and half-float targets hold, while a dark-adapted eye sees into it. Kept low enough that
   * pale moonlit surfaces stay under the luminance where night vision starts to see colour.
   */
  nightLightBoost: number;
  /** Zenith luminance in cd/m^2 of the glow that man-made light gives the night sky (default 0.0043). */
  nightSkyGlowNits: number;
  /**
   * How much of the sky a grey cloud deck hides, from 0 (clear, the default) to 1 (overcast). The sky turns grey
   * and its light comes evenly from above, carrying part of what the clear day would put on the ground; the Sun's
   * disc dims behind it. The direct light is left to `sunIntensity`, for the Sun breaking through the gaps.
   */
  overcast: number;
  /**
   * How much of the colour the air gives the direct light and the discs is kept: 1 (the default) is the
   * physical colour, golden with the Sun low; 0 is white light of the same luminance. Light breaking through an
   * overcast reads far less golden than a clear morning's.
   */
  keyColorSaturation: number;
}

export const DEFAULT_SKY_LIGHT_PARAMS: SkyLightParams = {
  sunIntensity: 1,
  skyIntensity: 1,
  nightLightBoost: 10,
  nightSkyGlowNits: 0.0043,
  overcast: 0,
  keyColorSaturation: 1,
};

export interface SkyBody {
  elevationDeg: number;
  direction: readonly [number, number, number];
}

export interface SkyLightState {
  /** Toward the body the direct light and the shadows come from: the Sun, or the Moon once the Sun is well down. */
  keyDirection: [number, number, number];
  keyIsMoon: boolean;
  /** The key light as a multiple of unattenuated sunlight (intensity and night boost included). */
  keyScale: number;
  sunDirection: [number, number, number];
  moonDirection: [number, number, number];
  /** The two bodies whose light the air scatters, each with its share of sunlight. B is only worked out above 0. */
  skyDirectionA: [number, number, number];
  skyScaleA: number;
  skyDirectionB: [number, number, number];
  skyScaleB: number;
  /** Tint, of luminance 1, applied to body A's scattered light away from that body. */
  twilightTint: [number, number, number];
  /** How much of body A's scattered colour is kept (1 = all, 0 = luminance only). */
  twilightColour: number;
  /** What the two discs are drawn with, as multiples of the Sun's own luminance. */
  sunDisc: number;
  moonDisc: number;
  /** Undoes the phase's dimming on the lit part of the Moon's disc, whose surface is as bright at any phase. */
  moonFullOverPhase: number;
  /** Night sky glow at the zenith in atmosphere radiance units. */
  glow: number;
  /** How much of dusk or dawn it is: 0 by day and at night, 1 with the Sun 4 to 8 degrees down. */
  dusk: number;
}

function smoothstep(x: number, edge0: number, edge1: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Places the light of the Sun and the Moon. The air scatters the light of both, so the twilight fades on its own
 * while the moonlit night comes up under it. The direct light and the shadows come from one body: the Sun, then the
 * Moon once the Sun is 2 degrees down, where neither gives any direct light worth seeing.
 *
 * From sunset to 10 degrees below, the Moon and the night sky's glow are drawn brighter and brighter, up to
 * `nightLightBoost` times. The twilight and emissive surfaces keep their own brightness.
 */
export function resolveSkyLight(
  sun: SkyBody,
  moon: SkyBody | null,
  params: SkyLightParams,
): SkyLightState {
  const sunDir: [number, number, number] = [sun.direction[0], sun.direction[1], sun.direction[2]];
  const moonDir: [number, number, number] = moon
    ? [moon.direction[0], moon.direction[1], moon.direction[2]]
    : [0, -1, 0];
  const { ofSun, ofFull } = moon ? moonlightFraction(sunDir, moonDir) : { ofSun: 0, ofFull: 1 };

  const t = Math.max(0, Math.min(1, -sun.elevationDeg / 10));
  const boost = params.nightLightBoost ** (t * t * (3 - 2 * t));
  const moonScale = moon && moon.elevationDeg > BODY_GONE_DEG ? ofSun * boost : 0;

  // The tables end with the Sun 12 degrees down and would hold the twilight there all night. Below that it is
  // dimmed as the real one fades, a decade every 2.3 degrees, down to the end of astronomical twilight.
  const twilight =
    sun.elevationDeg <= TWILIGHT_END_DEG
      ? 0
      : 10 ** (0.43 * Math.min(0, sun.elevationDeg - TABLES_END_DEG));

  const keyIsMoon = moonScale > 0 && sun.elevationDeg < MOON_KEY_SUN_DEG;
  const keyBodyScale = keyIsMoon ? moonScale : 1;

  let skyDirectionA: [number, number, number];
  let skyScaleA: number;
  let skyScaleB: number;
  let twilightTint: [number, number, number] = [1, 1, 1];
  let twilightColour = 1;

  if (twilight > 0) {
    skyDirectionA = sunDir;
    skyScaleA = twilight;
    // The tables' twilight is pink to purple overhead. The sky after sunset is blue overhead, from the ozone the
    // light crosses on its long way there, with the colour left to the horizon under the Sun. So away from the Sun
    // the tables' light is turned toward blue as the Sun goes down its first 5 degrees, keeping its luminance.
    // Deeper, the eye sees less colour in what light is left: by 10 degrees down a third of it is kept.
    const down = -sun.elevationDeg;
    const blue = smoothstep(down, 0, 5);
    const tint = [
      1 + (TWILIGHT_BLUE[0] - 1) * blue,
      1 + (TWILIGHT_BLUE[1] - 1) * blue,
      1 + (TWILIGHT_BLUE[2] - 1) * blue,
    ];
    const luminance = 0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2];
    twilightTint = [tint[0] / luminance, tint[1] / luminance, tint[2] / luminance];
    twilightColour = 1 - 0.67 * smoothstep(down, 5, 10);
    // By day the Moon's share is a few millionths of the Sun's
    skyScaleB = sun.elevationDeg < MOON_SKY_SUN_DEG ? moonScale : 0;
  } else {
    skyDirectionA = moonDir;
    skyScaleA = moonScale;
    skyScaleB = 0;
  }

  return {
    keyDirection: keyIsMoon ? moonDir : sunDir,
    keyIsMoon,
    keyScale: params.sunIntensity * keyBodyScale,
    sunDirection: sunDir,
    moonDirection: moonDir,
    skyDirectionA,
    skyScaleA,
    skyDirectionB: moonDir,
    skyScaleB,
    twilightTint,
    twilightColour,
    sunDisc: sun.elevationDeg > BODY_GONE_DEG ? params.sunIntensity : 0,
    moonDisc: params.sunIntensity * moonScale,
    moonFullOverPhase: 1 / ofFull,
    glow: (params.nightSkyGlowNits * boost) / ATMOSPHERE_NITS_PER_UNIT,
    dusk: smoothstep(-sun.elevationDeg, 1, 4) * (1 - smoothstep(-sun.elevationDeg, 8, 11)),
  };
}
