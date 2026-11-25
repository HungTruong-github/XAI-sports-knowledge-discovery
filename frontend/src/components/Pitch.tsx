import { ReactNode } from "react";

/** Sân bóng theo hệ tọa độ StatsBomb: 120 x 80, gốc ở góc trên bên trái, đội có bóng luôn tấn công sang phải. */
export function Pitch({ children, attackLabel = true }: { children?: ReactNode; attackLabel?: boolean }) {
  const s = "var(--pitch-line)";
  return (
    <svg className="chart" viewBox="-4 -8 128 92" role="img" aria-label="Sân bóng">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="3.2" markerHeight="3.2" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
        </marker>
      </defs>
      <rect x={0} y={0} width={120} height={80} fill="var(--pitch)" stroke={s} strokeWidth={0.4} rx={0.6} />
      <g fill="none" stroke={s} strokeWidth={0.35}>
        <line x1={60} y1={0} x2={60} y2={80} />
        <circle cx={60} cy={40} r={10} />
        <rect x={0} y={18} width={18} height={44} />
        <rect x={102} y={18} width={18} height={44} />
        <rect x={0} y={30} width={6} height={20} />
        <rect x={114} y={30} width={6} height={20} />
        <path d="M18,32 A10,10 0 0 1 18,48" />
        <path d="M102,32 A10,10 0 0 0 102,48" />
        <rect x={-2} y={36} width={2} height={8} />
        <rect x={120} y={36} width={2} height={8} />
      </g>
      <g fill={s}><circle cx={60} cy={40} r={0.5} /><circle cx={12} cy={40} r={0.5} /><circle cx={108} cy={40} r={0.5} /></g>
      {attackLabel && (
        <g>
          <line x1={48} y1={-4} x2={70} y2={-4} stroke="var(--text-3)" strokeWidth={0.4} markerEnd="url(#arr)" />
          <text x={46} y={-3} textAnchor="end" style={{ fontSize: 3 }}>Hướng tấn công</text>
        </g>
      )}
      {children}
    </svg>
  );
}
