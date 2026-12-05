export type NavSection = "overview" | "inspect" | "experiments";

export interface CheckpointStatus {
  id: string;
  name: string;
  short_name: string;
  filename: string;
  description: string;
  training_domain: string;
  selection_note: string;
  val_summary: string;
  test_summary: string;
  ready: boolean;
  checkpoint_present: boolean;
  checkpoint_path: string;
  checkpoint_sha256: string | null;
  expected_sha256: string | null;
  sha256_verified: boolean | null;
  missing_requirements: string[];
}

export interface TelemetryRun {
  timestamp: string;
  checkpoint_id: string;
  device: string;
  resolution: string;
  tiles: number;
  dct_source: string;
  total_ms: number;
  suspected_area_percent: number;
}

export interface SystemStatus {
  ready_checkpoints: number;
  total_checkpoints: number;
  checkpoints: CheckpointStatus[];
  runtime: {
    packages: Record<string, boolean>;
    device: string;
    cuda_available: boolean;
    torch_version: string | null;
    upstream_dir: string;
    upstream_dtd_present: boolean;
    upstream_repo_url: string;
    upstream_commit: string;
    checkpoints_dir: string;
    backbones: Record<
      string,
      {
        present: boolean;
        path: string;
        expected_sha256: string;
        sha256?: string | null;
        sha256_verified?: boolean | null;
        description: string;
      }
    >;
  };
  input_contract: {
    allowed_extensions: string[];
    allowed_mime_types: string[];
    max_file_size_bytes: number;
    max_file_size_mb: number;
    min_dimension: number;
    max_dimension: number;
    tile_size: number;
    tile_stride: number;
    threshold_min?: number;
    threshold_max?: number;
    overlay_alpha_min?: number;
    overlay_alpha_max?: number;
  };
  telemetry: {
    runs_recorded: number;
    avg_total_ms: number | null;
    recent_runs: TelemetryRun[];
  };
}

export interface InspectionResult {
  checkpoint_id: string;
  checkpoint_name: string;
  checkpoint_file: string;
  checkpoint_sha256: string | null;
  device: string;
  width: number;
  height: number;
  source_format: string;
  dct_source: "native_jpeg" | "transcoded_jpeg_q95";
  file_size_bytes: number;
  tiles_evaluated: number;
  threshold: number;
  overlay_alpha: number;
  suspected_pixel_count: number;
  total_pixel_count: number;
  suspected_area_percent: number;
  max_probability: number;
  mean_suspected_probability: number;
  flag_above_01pct: boolean;
  preprocess_ms: number;
  model_ms: number;
  render_ms: number;
  total_ms: number;
  original_png_b64: string;
  overlay_png_b64: string;
  heatmap_png_b64: string;
  mask_png_b64: string;
}

export interface InspectionNotReadyError {
  error: "model_not_ready";
  detail: string;
  checkpoint_id: string;
  missing_requirements: string[];
}

export interface MetricTriple {
  iou: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface ExperimentsData {
  dataset_vn: {
    name: string;
    total_triplets: number;
    splits: Array<{
      split: string;
      CopyMove: number;
      Generation: number;
      Splicing: number;
      All: number;
    }>;
    metric_aggregation: string;
    status_note: string;
  };
  vn_comparison: Array<{
    category: string;
    label: string;
    pretrained: MetricTriple;
    finetuned: MetricTriple;
  }>;
  vn_robustness_jpeg: {
    evaluated_checkpoint: string;
    caveat: string;
    rows: Array<{
      quality: string;
      iou: number;
      precision: number;
      recall: number;
      f1: number;
    }>;
  };
  vn_clean_fpr: {
    evaluated_checkpoint: string;
    total_clean_images: number;
    pixel_level_fpr_percent: number;
    image_level_fp_count_gt_01pct: number;
    image_level_fpr_percent_gt_01pct: number;
    caveat: string;
  };
  vn_training_history: Array<{
    epoch: number;
    train_loss: number;
    val_iou: number;
    val_f1: number;
    val_precision: number;
    val_recall: number;
    lr: number;
    saved_best: boolean;
  }>;
  reproduction_cvpr2023: {
    upstream_commit: string;
    gpu: string;
    torch: string;
    python: string;
    total_images_per_qf: number;
    total_evaluations: number;
    metric_aggregation: string;
    table3: Array<{
      split: string;
      quality: number;
      samples: number;
      tampered_iou: number;
      paper_iou: number;
      precision: number;
      paper_precision: number;
      recall: number;
      paper_recall: number;
      f1: number;
      paper_f1: number;
      images_per_sec: number;
    }>;
    table5: Array<{
      split: string;
      quality: number;
      samples: number;
      tampered_iou: number;
      paper_iou: number;
      f1: number;
    }>;
    table7: Array<{
      split: string;
      quality: number;
      samples: number;
      tampered_iou: number;
      paper_iou: number;
      f1: number;
      images_per_sec: number;
    }>;
  };
  application_scope: {
    intended_users: string[];
    practical_contribution: string;
    limitations: string[];
  };
}
