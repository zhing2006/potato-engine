import { BoxGeometry, Group, Mesh, PlaneGeometry } from 'three';
import { describe, expect, it } from 'vitest';
import { sealBoxModelSeams } from '../src/assets/quad-seams.ts';

describe('sealBoxModelSeams', () => {
  it('grows every cube face past its edges and keeps its UVs', () => {
    const geometry = new BoxGeometry(0.02, 0.04, 0.08);
    const before = Array.from(geometry.getAttribute('uv').array);
    const root = new Group().add(new Mesh(geometry));
    sealBoxModelSeams(root, 0.001);

    geometry.computeBoundingBox();
    const box = geometry.boundingBox!;
    expect(box.max.x).toBeCloseTo(0.011, 6);
    expect(box.min.y).toBeCloseTo(-0.021, 6);
    expect(box.max.z).toBeCloseTo(0.041, 6);
    // Skin cells are packed with no padding: extrapolated UVs would reach into the neighbouring cell
    expect(Array.from(geometry.getAttribute('uv').array)).toEqual(before);
  });

  it('runs once per geometry and leaves non-rectangular quads alone', () => {
    const geometry = new PlaneGeometry(1, 1);
    const root = new Group().add(new Mesh(geometry), new Mesh(geometry));
    sealBoxModelSeams(root, 0.01);
    sealBoxModelSeams(root, 0.01);
    geometry.computeBoundingBox();
    expect(geometry.boundingBox!.max.x).toBeCloseTo(0.51, 6);

    const skewed = new PlaneGeometry(1, 1);
    skewed.getAttribute('position').setX(0, -0.8);
    const skewedBefore = Array.from(skewed.getAttribute('position').array);
    sealBoxModelSeams(new Mesh(skewed), 0.01);
    expect(Array.from(skewed.getAttribute('position').array)).toEqual(skewedBefore);
  });
});
