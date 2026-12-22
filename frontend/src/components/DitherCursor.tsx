"use client";

import { useEffect, useRef } from "react";

const CELL = 6; // grid spacing in px
const RADIUS = 34; // trail width
const LIFE = 700; // ms before a point fades out
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

export default function DitherCursor() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce), (pointer: coarse)").matches) return;

    let points: { x: number; y: number; t: number }[] = [];
    let frame = 0;

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      canvas.width = window.innerWidth * dpr;
      canvas.height = window.innerHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const draw = () => {
      const now = performance.now();
      points = points.filter((p) => now - p.t < LIFE);
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);

      const cells = new Map<string, number>();
      for (const p of points) {
        const strength = 1 - (now - p.t) / LIFE;
        const r = RADIUS * strength;
        for (let gx = Math.floor((p.x - r) / CELL); gx <= (p.x + r) / CELL; gx++) {
          for (let gy = Math.floor((p.y - r) / CELL); gy <= (p.y + r) / CELL; gy++) {
            const d = Math.hypot(gx * CELL - p.x, gy * CELL - p.y);
            if (d >= r) continue;
            const key = `${gx},${gy}`;
            const value = (1 - d / r) * strength;
            if (value > (cells.get(key) ?? 0)) cells.set(key, value);
          }
        }
      }

      ctx.fillStyle = "#a9c4ff";
      cells.forEach((value, key) => {
        const [gx, gy] = key.split(",").map(Number);
        const threshold = (BAYER[(gy & 3) * 4 + (gx & 3)] + 0.5) / 16;
        if (value * 1.4 > threshold) ctx.fillRect(gx * CELL, gy * CELL, 3, 3);
      });

      frame = points.length ? requestAnimationFrame(draw) : 0;
    };

    const move = (e: PointerEvent) => {
      const last = points[points.length - 1];
      const now = performance.now();
      if (last) {
        const steps = Math.min(20, Math.floor(Math.hypot(e.clientX - last.x, e.clientY - last.y) / 10));
        for (let i = 1; i < steps; i++) {
          points.push({
            x: last.x + ((e.clientX - last.x) * i) / steps,
            y: last.y + ((e.clientY - last.y) * i) / steps,
            t: now,
          });
        }
      }
      points.push({ x: e.clientX, y: e.clientY, t: now });
      if (!frame) frame = requestAnimationFrame(draw);
    };

    resize();
    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", move);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", move);
    };
  }, []);

  return (
    <canvas
      ref={ref}
      aria-hidden="true"
      style={{ position: "fixed", inset: 0, width: "100vw", height: "100vh", pointerEvents: "none", zIndex: 9999 }}
    />
  );
}
