import type {
  ExperimentsData,
  InspectionNotReadyError,
  InspectionResult,
  SystemStatus,
} from "./types";

export class ApiError extends Error {
  status: number;
  missingRequirements?: string[];
  code?: string;

  constructor(
    message: string,
    status: number,
    options?: { missingRequirements?: string[]; code?: string },
  ) {
    super(message);
    this.status = status;
    this.missingRequirements = options?.missingRequirements;
    this.code = options?.code;
  }
}

export async function fetchStatus(): Promise<SystemStatus> {
  const res = await fetch("/api/status");
  if (!res.ok) {
    throw new ApiError("Không thể kết nối tới API trạng thái hệ thống.", res.status);
  }
  return (await res.json()) as SystemStatus;
}

export async function fetchExperiments(): Promise<ExperimentsData> {
  const res = await fetch("/api/experiments");
  if (!res.ok) {
    throw new ApiError("Không thể tải dữ liệu thực nghiệm.", res.status);
  }
  return (await res.json()) as ExperimentsData;
}

export async function runInspection(params: {
  file: File;
  checkpointId: string;
  threshold: number;
  overlayAlpha: number;
  signal?: AbortSignal;
}): Promise<InspectionResult> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("checkpoint_id", params.checkpointId);
  form.append("threshold", params.threshold.toFixed(2));
  form.append("overlay_alpha", params.overlayAlpha.toFixed(2));

  const res = await fetch("/api/inspect", {
    method: "POST",
    body: form,
    signal: params.signal,
  });

  if (res.status === 503) {
    const body = (await res.json()) as InspectionNotReadyError;
    throw new ApiError(body.detail || "Checkpoint chưa sẵn sàng.", 503, {
      code: body.error,
      missingRequirements: body.missing_requirements,
    });
  }

  if (!res.ok) {
    let detail = "Yêu cầu kiểm định thất bại.";
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      } else if (Array.isArray(body.detail)) {
        const msgs = body.detail
          .map((item) =>
            item && typeof item === "object" && "msg" in item && typeof item.msg === "string"
              ? item.msg
              : null,
          )
          .filter((msg): msg is string => Boolean(msg));
        if (msgs.length > 0) {
          detail = msgs.join("; ");
        }
      }
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(detail, res.status);
  }

  return (await res.json()) as InspectionResult;
}
