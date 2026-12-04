import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

const BASE: SVGProps<SVGSVGElement> = {
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 2,
  strokeLinecap: "round",
  strokeLinejoin: "round",
  "aria-hidden": true,
};

export function IconGrid(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <rect x="3" y="3" width="7" height="7" rx="1.5" />
      <rect x="14" y="3" width="7" height="7" rx="1.5" />
      <rect x="3" y="14" width="7" height="7" rx="1.5" />
      <rect x="14" y="14" width="7" height="7" rx="1.5" />
    </svg>
  );
}

export function IconDocSearch(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
      <circle cx="11.5" cy="14.5" r="2.5" />
      <line x1="13.5" y1="16.5" x2="16" y2="19" />
    </svg>
  );
}

export function IconBars(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <line x1="18" y1="20" x2="18" y2="10" />
      <line x1="12" y1="20" x2="12" y2="4" />
      <line x1="6" y1="20" x2="6" y2="14" />
    </svg>
  );
}

export function IconArrowRight(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <line x1="5" y1="12" x2="19" y2="12" />
      <polyline points="12 5 19 12 12 19" />
    </svg>
  );
}

export function IconChevronLeft(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <polyline points="15 18 9 12 15 6" />
    </svg>
  );
}

export function IconChevronRight(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <polyline points="9 18 15 12 9 6" />
    </svg>
  );
}

export function IconUpload(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="17 8 12 3 7 8" />
      <line x1="12" y1="3" x2="12" y2="15" />
    </svg>
  );
}

export function IconCopy(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <rect x="9" y="9" width="13" height="13" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

export function IconCheck(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <polyline points="20 6 9 17 4 12" />
    </svg>
  );
}

export function IconDownload(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="7 10 12 15 17 10" />
      <line x1="12" y1="15" x2="12" y2="3" />
    </svg>
  );
}

export function IconZoom(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <circle cx="11" cy="11" r="7" />
      <line x1="21" y1="21" x2="16.65" y2="16.65" />
      <line x1="11" y1="8" x2="11" y2="14" />
      <line x1="8" y1="11" x2="14" y2="11" />
    </svg>
  );
}

export function IconScan(props: IconProps) {
  return (
    <svg {...BASE} {...props}>
      <path d="M3 7V5a2 2 0 0 1 2-2h2" />
      <path d="M17 3h2a2 2 0 0 1 2 2v2" />
      <path d="M21 17v2a2 2 0 0 1-2 2h-2" />
      <path d="M7 21H5a2 2 0 0 1-2-2v-2" />
      <line x1="7" y1="12" x2="17" y2="12" />
    </svg>
  );
}

/**
 * Bespoke scientific diagram illustrating the DTD dual-stream (RGB + 8x8 DCT) pipeline.
 * Pure vector geometry using exact showcase palette tokens.
 */
export function DtdPipelineGraphic() {
  return (
    <div className="chart-scroll-wrap chart-scroll-compact">
      <svg
        className="pipeline-graphic chart-svg"
        viewBox="0 0 540 124"
        role="img"
        aria-label="Sơ đồ hai nhánh DTD: RGB Swin Transformer kết hợp hệ số JPEG DCT 8x8 tạo bản đồ xác suất giả mạo"
      >
        <defs>
          <pattern id="dctGrid" width="8" height="8" patternUnits="userSpaceOnUse">
            <path d="M 8 0 L 0 0 0 8" fill="none" stroke="#c3d9cb" strokeWidth="0.75" />
          </pattern>
        </defs>

        {/* Node 1: Document input */}
        <rect x="6" y="18" width="114" height="88" rx="10" fill="#f5f6f0" stroke="#c3d9cb" strokeWidth="1.25" />
        <rect x="18" y="30" width="90" height="44" rx="4" fill="url(#dctGrid)" stroke="#11665e" strokeWidth="1" />
        <rect x="48" y="43" width="26" height="18" rx="2" fill="#e5db8a" fillOpacity="0.7" stroke="#b45b20" strokeWidth="1.25" />
        <text x="63" y="94" textAnchor="middle" fontSize="12" fontWeight="700" fill="#172c35" fontFamily="Space Grotesk, sans-serif">
          512×512 TILES
        </text>

        {/* Arrows split */}
        <path d="M 120 50 C 140 50, 140 34, 162 34" fill="none" stroke="#11665e" strokeWidth="1.8" />
        <path d="M 120 74 C 140 74, 140 90, 162 90" fill="none" stroke="#b45b20" strokeWidth="1.8" strokeDasharray="4 3" />

        {/* Node 2A: RGB Swin */}
        <rect x="162" y="12" width="166" height="44" rx="8" fill="#e8f2eb" stroke="#11665e" strokeWidth="1.25" />
        <text x="245" y="31" textAnchor="middle" fontSize="12" fontWeight="700" fill="#0b4e49" fontFamily="Space Grotesk, sans-serif">
          NHÁNH RGB · SWIN
        </text>
        <text x="245" y="48" textAnchor="middle" fontSize="12" fill="#536570" fontFamily="DM Sans, sans-serif">
          Biên nét &amp; kết cấu chữ
        </text>

        {/* Node 2B: DCT VPH */}
        <rect x="162" y="68" width="166" height="44" rx="8" fill="#fdf5e6" stroke="#e0c088" strokeWidth="1.25" />
        <text x="245" y="87" textAnchor="middle" fontSize="12" fontWeight="700" fill="#7a4708" fontFamily="Space Grotesk, sans-serif">
          NHÁNH DCT · VPH
        </text>
        <text x="245" y="104" textAnchor="middle" fontSize="12" fill="#536570" fontFamily="DM Sans, sans-serif">
          Hệ số 8×8 &amp; Q-table
        </text>

        {/* Arrows merge */}
        <path d="M 328 34 C 350 34, 350 54, 372 54" fill="none" stroke="#11665e" strokeWidth="1.8" />
        <path d="M 328 90 C 350 90, 350 70, 372 70" fill="none" stroke="#b45b20" strokeWidth="1.8" strokeDasharray="4 3" />

        {/* Node 3: Forensic Map */}
        <rect x="372" y="18" width="162" height="88" rx="10" fill="#183b43" stroke="#11665e" strokeWidth="1.25" />
        <rect x="386" y="30" width="134" height="42" rx="5" fill="#122b31" stroke="#366767" strokeWidth="1" />
        <rect x="428" y="41" width="42" height="20" rx="3" fill="#e5db8a" fillOpacity="0.92" />
        <text x="453" y="94" textAnchor="middle" fontSize="12" fontWeight="700" fill="#f9faf2" fontFamily="Space Grotesk, sans-serif">
          OVERLAY · MASK
        </text>
      </svg>
    </div>
  );
}
