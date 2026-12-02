import {
  brickMinimumDistances,
  type ConnectivityInput,
  computeConnectivity,
} from './connectivity.ts';

export interface ConnectivityWorkerRequest {
  jobId: number;
  input: ConnectivityInput;
}

export interface ConnectivityWorkerResponse {
  jobId: number;
  distances: Uint16Array;
  brickMin: Uint16Array;
}

const workerScope = globalThis as unknown as {
  onmessage: ((ev: MessageEvent<ConnectivityWorkerRequest>) => void) | null;
  postMessage: (message: ConnectivityWorkerResponse, transfer: Transferable[]) => void;
};

workerScope.onmessage = (ev: MessageEvent<ConnectivityWorkerRequest>) => {
  const { jobId, input } = ev.data;
  const distances = computeConnectivity(input);
  const brickMin = brickMinimumDistances(distances, input.dims);
  workerScope.postMessage({ jobId, distances, brickMin }, [distances.buffer, brickMin.buffer]);
};
