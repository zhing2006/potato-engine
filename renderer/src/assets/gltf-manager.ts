import { type GLTF, GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

/**
 * Generic glTF / GLB loader & cache for `engine/renderer` (devoid of any game-specific naming rules).
 */
export class GltfAssetManager {
  private readonly loader = new GLTFLoader();
  private readonly cache = new Map<string, Promise<GLTF>>();

  load(url: string): Promise<GLTF> {
    const cached = this.cache.get(url);
    if (cached) return cached;
    const promise: Promise<GLTF> = this.loader.loadAsync(url).catch((err: unknown) => {
      // Only evict our own entry: after clearCache() a newer request for the same URL may own the slot
      if (this.cache.get(url) === promise) this.cache.delete(url);
      throw err;
    });
    this.cache.set(url, promise);
    return promise;
  }

  parseBuffer(data: ArrayBuffer | Uint8Array, resourcePath = ''): Promise<GLTF> {
    const ab =
      data instanceof Uint8Array
        ? (data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer)
        : data;
    return this.loader.parseAsync(ab, resourcePath);
  }

  clearCache(): void {
    this.cache.clear();
  }
}
