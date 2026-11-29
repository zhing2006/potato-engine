/** Coefficients of Narkowicz's rational fit of the ACES filmic curve: x (a x + b) / (x (c x + d) + e). */
export const ACES_FIT = { a: 2.51, b: 0.03, c: 2.43, d: 0.59, e: 0.14 } as const;

/** The ACES fit of an exposed linear value, before clamping to [0, 1]. */
export function acesFilmic(x: number): number {
  const { a, b, c, d, e } = ACES_FIT;
  return (x * (a * x + b)) / (x * (c * x + d) + e);
}

/** Output stops per input stop of `acesFilmic` at `x` (its slope on log-log axes). */
export function acesStopsPerStop(x: number): number {
  const { a, b, c, d, e } = ACES_FIT;
  return (2 * a * x + b) / (a * x + b) - (x * (2 * c * x + d)) / (x * (c * x + d) + e);
}

/**
 * Below `pivot` the curve is `pivotValue * (x / pivot) ^ gamma`, so any darkening by a factor k there leaves the
 * screen darker by k ^ gamma. `pivot` is 0 when the toe is off.
 */
export interface ToneCurveToe {
  pivot: number;
  pivotValue: number;
  gamma: number;
}

/**
 * Joins a power-law shadow toe of `gamma` stops per stop to the ACES fit where the two match in value and slope.
 *
 * In the shadows the ACES fit climbs to about 1.58 stops per stop, so a crease darkened to a third reads as a
 * seventh there while the same crease in the mid-tones reads as about 0.4. The toe caps that gain at `gamma`;
 * the curve above the pivot (mid-tones and highlights) is unchanged.
 */
export function solveToneCurveToe(gamma: number): ToneCurveToe {
  // The slope rises from 1 at black to a single peak and then falls toward 0 in the highlights
  let peakX = 1e-4;
  let peakSlope = acesStopsPerStop(peakX);
  for (let x = peakX; x < 4; x *= 1.02) {
    const s = acesStopsPerStop(x);
    if (s > peakSlope) {
      peakSlope = s;
      peakX = x;
    }
  }
  if (gamma >= peakSlope) return { pivot: 0, pivotValue: 0, gamma };

  // Join on the falling side of the peak, where ACES is steeper just below the pivot, so the toe starts out above
  // it and lifts the shadows. Toward black the ACES slope falls back to 1 and the toe dips under it again: for a
  // gamma of 1.2 only below an output of about 2e-6 (far under one 8-bit step), for 1.5 already near 2e-3.
  let lo = peakX;
  let hi = 64;
  for (let i = 0; i < 80; i++) {
    const mid = Math.sqrt(lo * hi);
    if (acesStopsPerStop(mid) > gamma) lo = mid;
    else hi = mid;
  }
  const pivot = Math.sqrt(lo * hi);
  return { pivot, pivotValue: acesFilmic(pivot), gamma };
}
