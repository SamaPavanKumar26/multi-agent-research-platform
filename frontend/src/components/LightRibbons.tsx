const RIBBONS = [
  { d: "M1800 70 C1500 250 1340 510 1010 615 C760 695 600 780 380 790", width: 46 },
  { d: "M1800 350 C1560 380 1360 555 1010 615", width: 34 },
];

export default function LightRibbons() {
  return (
    <svg
      viewBox="0 0 1800 1012"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
      style={{ position: "absolute", inset: 0, width: "100%", height: "100%", background: "#030716" }}
    >
      <style>{`
        .lr-flow { stroke-dasharray: 18 82; animation: lr-move 9s linear infinite; }
        @keyframes lr-move { from { stroke-dashoffset: 100; } to { stroke-dashoffset: 0; } }
        @media (prefers-reduced-motion: reduce) { .lr-flow { animation: none; opacity: 0; } }
      `}</style>
      <defs>
        <linearGradient id="lr-colour" gradientUnits="userSpaceOnUse" x1="0" y1="900" x2="1800" y2="100">
          <stop offset="0" stopColor="#1d3a8a" />
          <stop offset="0.45" stopColor="#7c7cf0" />
          <stop offset="0.68" stopColor="#8fd3ff" />
          <stop offset="1" stopColor="#4a7fe0" />
        </linearGradient>
        <filter id="lr-wide" filterUnits="userSpaceOnUse" x="-200" y="-200" width="2200" height="1412">
          <feGaussianBlur stdDeviation="42" />
        </filter>
        <filter id="lr-soft" filterUnits="userSpaceOnUse" x="-200" y="-200" width="2200" height="1412">
          <feGaussianBlur stdDeviation="9" />
        </filter>
      </defs>
      {RIBBONS.map((r, i) => (
        <g key={r.d} fill="none" stroke="url(#lr-colour)" strokeLinecap="round">
          <path d={r.d} strokeWidth={r.width * 2.6} opacity="0.45" filter="url(#lr-wide)" />
          <path d={r.d} strokeWidth={r.width * 0.6} opacity="0.8" filter="url(#lr-soft)" />
          <path d={r.d} strokeWidth="2" opacity="0.9" />
          <path
            d={r.d}
            className="lr-flow"
            pathLength={100}
            stroke="#e6f4ff"
            strokeWidth="2.5"
            style={{ animationDelay: `${i * -3}s` }}
          />
        </g>
      ))}
    </svg>
  );
}
