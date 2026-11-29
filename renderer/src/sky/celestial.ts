import { Body, Equator, Horizon, Observer } from 'astronomy-engine';

const DEG = Math.PI / 180;

export interface SkyLocation {
  latitudeDeg: number;
  longitudeDeg: number;
  /** Height above mean sea level in meters (default 0). */
  elevationMeters?: number;
  /**
   * Compass bearing, in degrees clockwise from true north, that the world -Z axis points to (default 0).
   * World +Y is up; with a bearing of 0, +X is east and -Z is north.
   */
  worldNorthBearingDeg?: number;
}

export interface CelestialPosition {
  /** Degrees clockwise from true north, in [0, 360). */
  azimuthDeg: number;
  /** Unrefracted geometric elevation above the local horizon in degrees, in [-90, 90]. */
  elevationDeg: number;
  /** Unit vector from the observer toward the body in world axes. */
  direction: [number, number, number];
}

/** Converts a compass azimuth and an elevation into a world-space unit direction. */
export function horizontalToWorldDirection(
  azimuthDeg: number,
  elevationDeg: number,
  worldNorthBearingDeg = 0,
): [number, number, number] {
  const bearing = (azimuthDeg - worldNorthBearingDeg) * DEG;
  const cosEl = Math.cos(elevationDeg * DEG);
  return [Math.sin(bearing) * cosEl, Math.sin(elevationDeg * DEG), -Math.cos(bearing) * cosEl];
}

function bodyPosition(body: Body, date: Date, location: SkyLocation): CelestialPosition {
  if (Number.isNaN(date.getTime())) {
    throw new Error('Invalid date passed to the celestial position solver');
  }
  const observer = new Observer(
    location.latitudeDeg,
    location.longitudeDeg,
    location.elevationMeters ?? 0,
  );
  // Topocentric equator-of-date coordinates, so the Moon's parallax (about 1 degree) is accounted for
  const equatorial = Equator(body, date, observer, true, true);
  const horizontal = Horizon(date, observer, equatorial.ra, equatorial.dec);
  return {
    azimuthDeg: horizontal.azimuth,
    elevationDeg: horizontal.altitude,
    direction: horizontalToWorldDirection(
      horizontal.azimuth,
      horizontal.altitude,
      location.worldNorthBearingDeg ?? 0,
    ),
  };
}

/** Where the Sun is in the sky at `date`, seen from `location`. */
export function sunPosition(date: Date, location: SkyLocation): CelestialPosition {
  return bodyPosition(Body.Sun, date, location);
}

/** Where the Moon is in the sky at `date`, seen from `location` rather than from the Earth's center. */
export function moonPosition(date: Date, location: SkyLocation): CelestialPosition {
  return bodyPosition(Body.Moon, date, location);
}

/**
 * How much light the Moon gives as a share of the Sun's (`ofSun`), and how much of a full Moon's that is (`ofFull`).
 * Allen's magnitude law for the lunar phase; a full Moon is 2.5e-6 of the Sun (magnitudes -12.74 and -26.74).
 */
export function moonlightFraction(
  sunDirection: readonly [number, number, number],
  moonDirection: readonly [number, number, number],
): { ofSun: number; ofFull: number } {
  // The phase angle seen from the Moon is 180 degrees less the Sun-Moon elongation seen from here
  const cosElongation =
    sunDirection[0] * moonDirection[0] +
    sunDirection[1] * moonDirection[1] +
    sunDirection[2] * moonDirection[2];
  const phaseDeg = 180 - Math.acos(Math.max(-1, Math.min(1, cosElongation))) / DEG;
  const ofFull = 10 ** (-0.4 * (0.026 * phaseDeg + 4e-9 * phaseDeg ** 4));
  return { ofSun: 2.5e-6 * ofFull, ofFull };
}
