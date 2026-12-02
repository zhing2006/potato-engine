import { WebGPURenderer, type WebGPURendererParameters } from 'three/webgpu';

export type WebGPUSupportResult =
  | { supported: true; adapterInfo?: GPUAdapterInfo; maxSampledTextures?: number }
  | { supported: false; reason: string };

/**
 * Explicitly probes `navigator.gpu` and requests a high-performance WebGPU adapter.
 * No WebGL2 fallback is permitted.
 */
export async function checkWebGPUSupport(): Promise<WebGPUSupportResult> {
  if (typeof window !== 'undefined' && !window.isSecureContext) {
    return {
      supported: false,
      reason:
        'WebGPU requires a secure context (localhost or HTTPS). When accessing over a LAN IP, use localhost port forwarding, HTTPS, or allow this origin in the Chrome flag #unsafely-treat-insecure-origin-as-secure.',
    };
  }

  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return {
      supported: false,
      reason:
        'This browser does not expose navigator.gpu. Please use a recent desktop browser with WebGPU support (Chrome / Edge / Firefox / Safari).',
    };
  }

  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      return {
        supported: false,
        reason:
          'No usable WebGPU hardware adapter was found. Make sure the graphics driver works and hardware acceleration is enabled in the browser.',
      };
    }
    return {
      supported: true,
      adapterInfo: adapter.info,
      maxSampledTextures: adapter.limits.maxSampledTexturesPerShaderStage,
    };
  } catch (err) {
    return {
      supported: false,
      reason: `Requesting a WebGPU adapter failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export function renderWebGPUUnsupportedNotice(container: HTMLElement, reason: string): void {
  container.innerHTML = '';
  const panel = document.createElement('div');
  panel.style.cssText = [
    'display:flex',
    'flex-direction:column',
    'align-items:center',
    'justify-content:center',
    'min-height:100vh',
    'padding:32px',
    'box-sizing:border-box',
    'background:#0c0f14',
    'color:#f1f5f9',
    'font-family:system-ui,-apple-system,sans-serif',
    'text-align:center',
  ].join(';');

  const title = document.createElement('h1');
  title.textContent = 'WebGPU Required';
  title.style.cssText = 'margin:0 0 12px;font-size:24px;font-weight:700;letter-spacing:0.02em;';

  const desc = document.createElement('p');
  desc.textContent = reason;
  desc.style.cssText = 'margin:0;max-width:560px;line-height:1.6;color:#94a3b8;font-size:15px;';

  panel.append(title, desc);
  container.appendChild(panel);
}

/**
 * Creates and initializes a strict WebGPU-only Three.js renderer (`getFallback: null`).
 */
export async function createStrictWebGPURenderer(
  options: Omit<WebGPURendererParameters, 'forceWebGL' | 'getFallback'> & {
    canvas?: HTMLCanvasElement;
  } = {},
): Promise<WebGPURenderer> {
  const check = await checkWebGPUSupport();
  if (!check.supported) {
    throw new Error(check.reason);
  }

  const requiredLimits: Record<string, number> = {
    ...(options.requiredLimits as Record<string, number> | undefined),
  };
  if (
    check.maxSampledTextures !== undefined &&
    check.maxSampledTextures > 16 &&
    requiredLimits.maxSampledTexturesPerShaderStage === undefined
  ) {
    requiredLimits.maxSampledTexturesPerShaderStage = Math.min(check.maxSampledTextures, 32);
  }

  const renderer = new WebGPURenderer({
    ...options,
    requiredLimits,
    forceWebGL: false,
    getFallback: null,
    powerPreference: 'high-performance',
  });

  await renderer.init();

  // Three.js WebGPURenderer can still fall back to WebGL2 if requestDevice() fails after preflight.
  // Enforce strict WebGPU-only execution per engine platform contract.
  const backend = renderer.backend as { isWebGPUBackend?: boolean } | null | undefined;
  if (backend?.isWebGPUBackend !== true) {
    renderer.dispose();
    throw new Error(
      'WebGPU device initialization failed (the renderer tried to fall back to WebGL2, which the engine forbids). Check the graphics driver or the browser WebGPU hardware acceleration settings.',
    );
  }

  return renderer;
}
