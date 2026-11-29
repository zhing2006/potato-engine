export interface AutoExposureParams {
  /** Exposure the reference view is drawn with. */
  baseExposure: number;
  /** Metered log-average luminance of the reference view, in engine radiance units. */
  keyLuminance: number;
  /** Share of a brightness change the exposure makes up for (1 = all of it, 0 = fixed exposure). */
  adaptation: number;
  /** Below this metered luminance the eye is fully dark-adapted: any further darkening is made up in full. */
  nightLuminance: number;
  /** Exposure range in EV relative to `baseExposure`. */
  minEv: number;
  maxEv: number;
  /** Weight of sky pixels against surface pixels in the meter. */
  skyWeight: number;
  /** Time constants in seconds for the exposure to rise (scene got darker) and to fall (scene got brighter). */
  brightenSeconds: number;
  darkenSeconds: number;
}

export const DEFAULT_AUTO_EXPOSURE_PARAMS: AutoExposureParams = {
  baseExposure: 1.1,
  keyLuminance: 0.64,
  adaptation: 0.7,
  nightLuminance: 9e-4,
  minEv: -2,
  maxEv: 12,
  skyWeight: 0.3,
  brightenSeconds: 3,
  darkenSeconds: 0.4,
};

/** Columns and rows of the meter target. */
export const EXPOSURE_METER_WIDTH = 32;
export const EXPOSURE_METER_HEIGHT = 18;
/**
 * Added to ln(luminance) before it is written, because colour outputs clamp negatives. ln(1e-10) is about -23,
 * so with the meter's luminance floor of 1e-10 the stored value is always positive.
 */
export const EXPOSURE_METER_LOG_BIAS = 32;

/**
 * Log-average luminance from a meter readback of RGBA texels holding
 * (sum of weight * (ln(luminance) + EXPOSURE_METER_LOG_BIAS), sum of weight, -, -).
 * Returns null when nothing was metered.
 */
export function reduceExposureMeter(rgba: ArrayLike<number>): number | null {
  let biasedLogSum = 0;
  let weightSum = 0;
  for (let i = 0; i + 1 < rgba.length; i += 4) {
    const w = rgba[i + 1];
    if (!(w > 0) || !Number.isFinite(rgba[i])) continue;
    biasedLogSum += rgba[i];
    weightSum += w;
  }
  return weightSum > 0 ? Math.exp(biasedLogSum / weightSum - EXPOSURE_METER_LOG_BIAS) : null;
}

/**
 * Exposure for a metered luminance. A dimmer scene is only partly brightened (`adaptation` < 1), so dusk still
 * looks like dusk; below `nightLuminance` the whole of any further darkening is made up, up to `maxEv`.
 */
export function exposureForLuminance(metered: number, params: AutoExposureParams): number {
  const lum = Math.max(metered, 1e-10);
  const adapted = Math.max(lum, params.nightLuminance);
  const raw =
    params.baseExposure * (params.keyLuminance / adapted) ** params.adaptation * (adapted / lum);
  const minExposure = params.baseExposure * 2 ** params.minEv;
  const maxExposure = params.baseExposure * 2 ** params.maxEv;
  return Math.max(minExposure, Math.min(maxExposure, raw));
}

/** Moves `current` toward `target` in log space, fast when the scene brightened and slowly when it darkened. */
export function stepExposure(
  current: number,
  target: number,
  dtSeconds: number,
  params: AutoExposureParams,
): number {
  if (!(current > 0) || !(target > 0)) return target;
  const diffEv = Math.log2(target / current);
  if (Math.abs(diffEv) < 0.02) return current;
  const tau = target > current ? params.brightenSeconds : params.darkenSeconds;
  const k = 1 - Math.exp(-dtSeconds / Math.max(0.01, tau));
  return 2 ** (Math.log2(current) + diffEv * k);
}
