import type { InspectionResult } from "../types";

export const THRESHOLD_MIN = 0.1;
export const THRESHOLD_MAX = 0.9;
export const ALPHA_MIN = 0.2;
export const ALPHA_MAX = 0.85;

export interface SubmittedSignature {
  fileKey: string;
  checkpointId: string;
  threshold: number;
  overlayAlpha: number;
}

export interface InspectionMachineState {
  fileKey: string | null;
  checkpointId: string;
  threshold: number;
  overlayAlpha: number;
  checkpointReady: boolean;
  submitting: boolean;
  pendingSignature: SubmittedSignature | null;
  pendingCheckpointReady: boolean;
  result: InspectionResult | null;
  submittedSignature: SubmittedSignature | null;
  errorMsg: string | null;
  missingReqs: string[] | null;
}

export function clampNumber(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  return Math.min(max, Math.max(min, Math.round(value * 100) / 100));
}

export function createInitialInspectionState(
  checkpointId: string,
  checkpointReady: boolean,
): InspectionMachineState {
  return {
    fileKey: null,
    checkpointId,
    threshold: 0.5,
    overlayAlpha: 0.55,
    checkpointReady,
    submitting: false,
    pendingSignature: null,
    pendingCheckpointReady: false,
    result: null,
    submittedSignature: null,
    errorMsg: null,
    missingReqs: null,
  };
}

export function isInspectionStale(state: InspectionMachineState): boolean {
  if (!state.result || !state.submittedSignature) return false;
  const sig = state.submittedSignature;
  return (
    sig.fileKey !== (state.fileKey ?? "") ||
    sig.checkpointId !== state.checkpointId ||
    Math.abs(sig.threshold - state.threshold) > 1e-6 ||
    Math.abs(sig.overlayAlpha - state.overlayAlpha) > 1e-6
  );
}

export function canSubmitInspection(state: InspectionMachineState): boolean {
  return state.fileKey !== null && !state.submitting;
}

export function applySelectFile(
  state: InspectionMachineState,
  fileKey: string | null,
): InspectionMachineState {
  return {
    ...state,
    fileKey,
    errorMsg: null,
    missingReqs: null,
  };
}

export function applySelectCheckpoint(
  state: InspectionMachineState,
  checkpointId: string,
  checkpointReady: boolean,
): InspectionMachineState {
  return {
    ...state,
    checkpointId,
    checkpointReady,
  };
}

export function applySetThreshold(
  state: InspectionMachineState,
  threshold: number,
): InspectionMachineState {
  return {
    ...state,
    threshold: clampNumber(threshold, THRESHOLD_MIN, THRESHOLD_MAX),
  };
}

export function applySetOverlayAlpha(
  state: InspectionMachineState,
  overlayAlpha: number,
): InspectionMachineState {
  return {
    ...state,
    overlayAlpha: clampNumber(overlayAlpha, ALPHA_MIN, ALPHA_MAX),
  };
}

export function applySubmitStart(
  state: InspectionMachineState,
): InspectionMachineState {
  if (!canSubmitInspection(state)) {
    throw new Error("Cannot submit without a selected file or while already submitting.");
  }
  return {
    ...state,
    submitting: true,
    pendingSignature: {
      fileKey: state.fileKey!,
      checkpointId: state.checkpointId,
      threshold: state.threshold,
      overlayAlpha: state.overlayAlpha,
    },
    pendingCheckpointReady: state.checkpointReady,
    errorMsg: null,
    missingReqs: null,
  };
}

export function applySubmitSuccess(
  state: InspectionMachineState,
  result: InspectionResult,
): InspectionMachineState {
  if (!state.submitting || !state.pendingSignature) {
    throw new Error("Cannot resolve success when not submitting.");
  }
  if (!state.pendingCheckpointReady) {
    throw new Error("Refused fabricated result: checkpoint is not ready.");
  }
  return {
    ...state,
    submitting: false,
    pendingSignature: null,
    pendingCheckpointReady: false,
    result,
    submittedSignature: { ...state.pendingSignature },
    errorMsg: null,
    missingReqs: null,
  };
}

export function applySubmitNotReady(
  state: InspectionMachineState,
  detail: string,
  missingReqs: string[],
): InspectionMachineState {
  if (!state.submitting) {
    throw new Error("Cannot resolve not-ready when not submitting.");
  }
  return {
    ...state,
    submitting: false,
    pendingSignature: null,
    pendingCheckpointReady: false,
    errorMsg: detail,
    missingReqs: [...missingReqs],
  };
}

export function applySubmitAbort(
  state: InspectionMachineState,
): InspectionMachineState {
  if (!state.submitting) {
    return state;
  }
  return {
    ...state,
    submitting: false,
    pendingSignature: null,
    pendingCheckpointReady: false,
  };
}

export function applyClientValidationError(
  state: InspectionMachineState,
  detail: string,
): InspectionMachineState {
  return {
    ...state,
    errorMsg: detail,
    missingReqs: null,
  };
}

export function applySubmitValidationError(
  state: InspectionMachineState,
  detail: string,
): InspectionMachineState {
  return {
    ...state,
    submitting: false,
    pendingSignature: null,
    pendingCheckpointReady: false,
    errorMsg: detail,
    missingReqs: null,
  };
}

export function computeTileOriginsJs(
  length: number,
  tileSize = 512,
  stride = 384,
): number[] {
  if (length <= tileSize) return [0];
  const origins: number[] = [];
  for (let pos = 0; pos <= length - tileSize; pos += stride) {
    origins.push(pos);
  }
  if (origins[origins.length - 1] !== length - tileSize) {
    origins.push(length - tileSize);
  }
  return origins;
}
