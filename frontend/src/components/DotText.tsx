"use client";

import { useEffect, useRef } from "react";

const WORDS = ["QUESTION", "EVIDENCE", "REPORT"];
const HOLD_MS = 2800;

type Dot = { x: number; y: number; tx: number; ty: number; a: number; ta: number };

export default function DotText() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const mouse = { x: -999, y: -999 };
    const dots: Dot[] = [];
    let w = 0;
    let h = 0;
    let word = 0;
    let frame = 0;
    let last = performance.now();

    const setWord = () => {
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const o = off.getContext("2d");
      if (!o || !w || !h) return;
      const text = WORDS[word];
      o.font = "700 100px Arial, sans-serif";
      const size = Math.min((w * 0.94 * 100) / o.measureText(text).width, h * 0.8);
      o.font = `700 ${size}px Arial, sans-serif`;
      o.textAlign = "center";
      o.textBaseline = "middle";
      o.fillText(text, w / 2, h / 2);

      const data = o.getImageData(0, 0, w, h).data;
      const gap = Math.max(4, Math.round(size / 15));
      const points: [number, number][] = [];
      for (let y = 0; y < h; y += gap) {
        for (let x = 0; x < w; x += gap) {
          if (data[(y * w + x) * 4 + 3] > 128) points.push([x, y]);
        }
      }

      while (dots.length < points.length) {
        const x = Math.random() * w;
        const y = Math.random() * h;
        dots.push({ x, y, tx: x, ty: y, a: 0, ta: 0 });
      }
      dots.forEach((d, i) => {
        const p = points[i];
        d.ta = p ? 0.9 : 0;
        if (p) [d.tx, d.ty] = p;
        if (still) {
          d.x = d.tx;
          d.y = d.ty;
          d.a = d.ta;
        }
      });
    };

    const draw = () => {
      ctx.clearRect(0, 0, w, h);
      for (const d of dots) {
        const dx = d.x - mouse.x;
        const dy = d.y - mouse.y;
        const dist = Math.hypot(dx, dy);
        if (!still && dist > 0 && dist < 70) {
          d.x += (dx / dist) * (70 - dist) * 0.18;
          d.y += (dy / dist) * (70 - dist) * 0.18;
        }
        d.x += (d.tx - d.x) * 0.08;
        d.y += (d.ty - d.y) * 0.08;
        d.a += (d.ta - d.a) * 0.08;
        ctx.globalAlpha = d.a;
        ctx.beginPath();
        ctx.arc(d.x, d.y, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const tick = (now: number) => {
      if (now - last > HOLD_MS) {
        word = (word + 1) % WORDS.length;
        last = now;
        setWord();
      }
      draw();
      frame = requestAnimationFrame(tick);
    };

    const resize = () => {
      const ratio = window.devicePixelRatio || 1;
      w = Math.round(canvas.clientWidth);
      h = Math.round(canvas.clientHeight);
      canvas.width = w * ratio;
      canvas.height = h * ratio;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.fillStyle = "#eef2ff";
      setWord();
      if (still) draw();
    };

    const move = (e: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      mouse.x = e.clientX - box.left;
      mouse.y = e.clientY - box.top;
    };

    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    window.addEventListener("pointermove", move);
    if (!still) frame = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("pointermove", move);
    };
  }, []);

  return (
    <canvas
      ref={ref}
      role="img"
      aria-label="Question, evidence, report"
      style={{ display: "block", width: "100%", height: "100%" }}
    />
  );
}
