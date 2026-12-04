import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";

interface ScrollableBoxProps {
  className: string;
  cueText: string;
  children: ReactNode;
}

/**
 * Wraps horizontally scrollable tables, charts, or code blocks and renders a
 * subtle right-edge shadow + scroll hint ONLY when the element actually
 * overflows horizontally at the current viewport size.
 */
export function ScrollableBox({ className, cueText, children }: ScrollableBoxProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [overflows, setOverflows] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const check = () => {
      setOverflows(el.scrollWidth > el.clientWidth + 2);
    };

    check();
    const ro = new ResizeObserver(check);
    ro.observe(el);
    window.addEventListener("resize", check);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", check);
    };
  }, [children]);

  return (
    <div className="scrollable-region">
      <div
        ref={ref}
        className={`${className}${overflows ? " is-scrollable" : ""}`}
      >
        {children}
      </div>
      {overflows && (
        <span className="scroll-cue visible" aria-hidden="true">
          {cueText}
        </span>
      )}
    </div>
  );
}
