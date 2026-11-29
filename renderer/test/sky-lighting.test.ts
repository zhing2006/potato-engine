import { describe, expect, test } from 'vitest';
import {
  type AutoExposureParams,
  acesFilmic,
  DEFAULT_AUTO_EXPOSURE_PARAMS,
  DEFAULT_SKY_LIGHT_PARAMS,
  EXPOSURE_METER_LOG_BIAS,
  exposureForLuminance,
  horizontalToWorldDirection,
  moonPosition,
  reduceExposureMeter,
  resolveSkyLight,
  solveToneCurveToe,
  stepExposure,
  sunPosition,
} from '../src/index.ts';

const PALO_ALTO = { latitudeDeg: 37.461, longitudeDeg: -122.115, elevationMeters: 2 };

function directionAt(elevationDeg: number, azimuthDeg = 120) {
  return { elevationDeg, direction: horizontalToWorldDirection(azimuthDeg, elevationDeg) };
}

describe.concurrent('Sky light model and exposure', () => {
  test('compass directions map onto world axes and follow the world north bearing', () => {
    const expectDir = (actual: number[], expected: number[]) => {
      for (let c = 0; c < 3; c++) expect(actual[c]).toBeCloseTo(expected[c], 9);
    };
    expectDir(horizontalToWorldDirection(90, 0), [1, 0, 0]); // East is +X
    expectDir(horizontalToWorldDirection(0, 0), [0, 0, -1]); // North is -Z
    expectDir(horizontalToWorldDirection(180, 0), [0, 0, 1]);
    expectDir(horizontalToWorldDirection(123, 90), [0, 1, 0]);
    // With world -Z pointing east, an eastern body lies along -Z and a northern one along -X
    expectDir(horizontalToWorldDirection(90, 0, 90), [0, 0, -1]);
    expectDir(horizontalToWorldDirection(0, 0, 90), [-1, 0, 0]);
  });

  test('the Sun and the Moon are placed for the observer latitude, longitude and local time', () => {
    // 22:00 PDT on 2024-05-20 at Palo Alto: night, with a waxing gibbous Moon in the south-east
    const night = new Date('2024-05-20T22:00:00-07:00');
    const sun = sunPosition(night, PALO_ALTO);
    const moon = moonPosition(night, PALO_ALTO);
    expect(sun.elevationDeg).toBeLessThan(-15);
    expect(sun.elevationDeg).toBeGreaterThan(-20);
    expect(moon.elevationDeg).toBeGreaterThan(33);
    expect(moon.elevationDeg).toBeLessThan(37);
    expect(moon.azimuthDeg).toBeGreaterThan(150);
    expect(moon.azimuthDeg).toBeLessThan(165);
    expect(moon.direction[1]).toBeCloseTo(Math.sin((moon.elevationDeg * Math.PI) / 180), 9);

    // Local noon: the Sun stands high in the south (it never passes north of the zenith at 37 N)
    const noon = sunPosition(new Date('2024-05-20T13:10:00-07:00'), PALO_ALTO);
    expect(noon.elevationDeg).toBeGreaterThan(70);
    expect(noon.azimuthDeg).toBeGreaterThan(170);
    expect(noon.azimuthDeg).toBeLessThan(190);
    expect(noon.direction[2]).toBeGreaterThan(0);
  });

  test('daylight comes from the Sun, the night from the boosted Moon, and twilight fades between', () => {
    const moonUp = directionAt(40, 200);

    const day = resolveSkyLight(directionAt(30), moonUp, DEFAULT_SKY_LIGHT_PARAMS);
    expect(day.keyIsMoon).toBe(false);
    expect(day.keyScale).toBe(1);
    expect(day.skyScaleA).toBe(1);
    expect(day.skyScaleB).toBe(0);
    expect(day.twilightTint).toEqual([1, 1, 1]);
    expect(day.dusk).toBe(0);
    expect(day.sunDisc).toBe(1);

    const night = resolveSkyLight(directionAt(-30), moonUp, DEFAULT_SKY_LIGHT_PARAMS);
    expect(night.keyIsMoon).toBe(true);
    expect(night.keyDirection).toEqual(moonUp.direction);
    expect(night.skyDirectionA).toEqual(moonUp.direction);
    expect(night.sunDisc).toBe(0);
    // Moonlight is millionths of sunlight even after the night boost
    expect(night.keyScale).toBeGreaterThan(1e-7 * DEFAULT_SKY_LIGHT_PARAMS.nightLightBoost);
    expect(night.keyScale).toBeLessThan(2.5e-6 * DEFAULT_SKY_LIGHT_PARAMS.nightLightBoost + 1e-12);
    expect(night.skyScaleA).toBe(night.keyScale);

    // 5 degrees down: the tables still hold the twilight, tinted blue at unchanged luminance
    const dusk = resolveSkyLight(directionAt(-5), moonUp, DEFAULT_SKY_LIGHT_PARAMS);
    expect(dusk.skyScaleA).toBe(1);
    expect(dusk.skyDirectionA).toEqual(directionAt(-5).direction);
    const [tr, tg, tb] = dusk.twilightTint;
    expect(0.2126 * tr + 0.7152 * tg + 0.0722 * tb).toBeCloseTo(1, 9);
    expect(tb).toBeGreaterThan(tr * 2);
    expect(dusk.dusk).toBe(1);
    expect(dusk.keyIsMoon).toBe(true);
    expect(dusk.skyScaleB).toBeGreaterThan(0);

    // Below the tables' last Sun elevation the twilight loses a decade every 2.3 degrees, then ends
    const late = resolveSkyLight(directionAt(-14.3), moonUp, DEFAULT_SKY_LIGHT_PARAMS);
    expect(late.skyScaleA).toBeCloseTo(0.1, 2);
    const ended = resolveSkyLight(directionAt(-19), null, DEFAULT_SKY_LIGHT_PARAMS);
    expect(ended.skyScaleA).toBe(0);
    expect(ended.keyIsMoon).toBe(false);
  });

  test('exposure makes up part of a dimming scene, all of it in the dark, and stays inside its range', () => {
    const p: AutoExposureParams = DEFAULT_AUTO_EXPOSURE_PARAMS;
    expect(exposureForLuminance(p.keyLuminance, p)).toBeCloseTo(p.baseExposure, 9);
    // Ten times dimmer than the reference: brightened 10^0.7 times, not 10 times
    expect(exposureForLuminance(p.keyLuminance / 10, p) / p.baseExposure).toBeCloseTo(
      10 ** p.adaptation,
      6,
    );
    // Below the night luminance every further halving doubles the exposure
    const dark = exposureForLuminance(p.nightLuminance / 2, p);
    expect(exposureForLuminance(p.nightLuminance / 4, p) / dark).toBeCloseTo(2, 6);
    expect(exposureForLuminance(1e-12, p)).toBeCloseTo(p.baseExposure * 2 ** p.maxEv, 6);
    expect(exposureForLuminance(1e6, p)).toBeCloseTo(p.baseExposure * 2 ** p.minEv, 6);
  });

  test('exposure falls quickly when the scene brightens and rises slowly when it darkens', () => {
    const p = DEFAULT_AUTO_EXPOSURE_PARAMS;
    const down = Math.abs(Math.log2(stepExposure(8, 1, 0.1, p) / 8));
    const up = Math.abs(Math.log2(stepExposure(1, 8, 0.1, p) / 1));
    expect(down).toBeGreaterThan(up * 4);

    let exposure = 8;
    for (let i = 0; i < 600; i++) exposure = stepExposure(exposure, 1, 1 / 60, p);
    expect(Math.abs(Math.log2(exposure))).toBeLessThan(0.02);
  });

  test('the exposure meter returns the weighted log-average of what its texels summed', () => {
    // Two texels: one summed 3 samples of luminance 0.01 at weight 1, the other 2 of luminance 4 at weight 0.3
    const texel = (luminance: number, weight: number, count: number) => [
      count * weight * (Math.log(luminance) + EXPOSURE_METER_LOG_BIAS),
      count * weight,
      0,
      1,
    ];
    const data = new Float32Array([...texel(0.01, 1, 3), ...texel(4, 0.3, 2), 0, 0, 0, 1]);
    const expected = Math.exp((3 * Math.log(0.01) + 0.6 * Math.log(4)) / 3.6);
    expect(reduceExposureMeter(data)!).toBeCloseTo(expected, 5);
    expect(reduceExposureMeter(new Float32Array(8))).toBeNull();
  });

  test('the tone curve shadow toe joins the ACES fit with matching slope and only ever lifts the shadows', () => {
    const toe = solveToneCurveToe(1.2);
    const curve = (x: number) =>
      x < toe.pivot ? toe.pivotValue * (x / toe.pivot) ** toe.gamma : acesFilmic(x);
    const h = 1e-6;
    const slopeBelow = (curve(toe.pivot) - curve(toe.pivot * (1 - h))) / (toe.pivot * h);
    const slopeAbove = (acesFilmic(toe.pivot * (1 + h)) - acesFilmic(toe.pivot)) / (toe.pivot * h);
    expect(curve(toe.pivot * (1 - h))).toBeCloseTo(acesFilmic(toe.pivot), 6);
    expect(slopeBelow / slopeAbove).toBeCloseTo(1, 3);
    // Joined on the falling side of the ACES slope peak, so no displayable shadow comes out darker than before
    for (let x = 0.002; x < toe.pivot; x *= 1.1) {
      expect(curve(x)).toBeGreaterThanOrEqual(acesFilmic(x));
    }
    // A cap above the steepest ACES slope leaves the curve as it is
    expect(solveToneCurveToe(1.7).pivot).toBe(0);
  });
});
