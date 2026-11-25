import { CurveSet, MODEL_COLOR, MODEL_LABEL, MODEL_ORDER, ModelKey, SeedRow, SummaryRow, f3, f4, nf, signed } from "../api";
import { ticks, useTooltip } from "./ui";

export type Metric = "auc_pr" | "auc_roc" | "brier_score";
export const METRIC_LABEL: Record<Metric, string> = { auc_pr: "AUC-PR", auc_roc: "AUC-ROC", brier_score: "Brier" };

const num = (r: SummaryRow, k: string) => Number(r[k]);

/** EPL test vs La Liga cho từng mô hình: điểm = trung bình 5 seed, râu = khoảng tin cậy 95%. */
export function TransferChart({ rows, metric }: { rows: SummaryRow[]; metric: Metric }) {
  const tt = useTooltip();
  const W = 760, rowH = 62, padL = 96, padR = 28, padT = 10, H = padT + rowH * rows.length + 34;
  const vals = rows.flatMap((r) => [num(r, `epl_test_${metric}_ci_lo`), num(r, `epl_test_${metric}_ci_hi`), num(r, `laliga_${metric}_ci_lo`), num(r, `laliga_${metric}_ci_hi`)]);
  const step = 0.05;
  const lo = Math.floor((Math.min(...vals) - 0.01) / step) * step, hi = Math.ceil((Math.max(...vals) + 0.01) / step) * step;
  const x = (v: number) => padL + ((v - lo) / (hi - lo)) * (W - padL - padR);
  return (
    <>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${METRIC_LABEL[metric]} trên tập test Ngoại hạng Anh và trên La Liga`}>
        {ticks(lo, hi, step).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={padT} y2={H - 30} stroke="var(--grid)" />
            <text x={x(t)} y={H - 12} textAnchor="middle" className="num">{t.toFixed(2)}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const yE = padT + rowH * i + 20, yL = yE + 20, c = MODEL_COLOR[r.model];
          const e = num(r, `epl_test_${metric}_mean`), l = num(r, `laliga_${metric}_mean`);
          const tip = (
            <div>
              <b>{r.label}</b> · {METRIC_LABEL[metric]}
              <div className="num">Ngoại hạng Anh (test): {f4(e)} [{f4(num(r, `epl_test_${metric}_ci_lo`))}, {f4(num(r, `epl_test_${metric}_ci_hi`))}]</div>
              <div className="num">La Liga: {f4(l)} [{f4(num(r, `laliga_${metric}_ci_lo`))}, {f4(num(r, `laliga_${metric}_ci_hi`))}]</div>
              <div className="num">Chênh lệch: {signed(num(r, `delta_${metric}`))} [{signed(num(r, `delta_${metric}_ci_lo`))}, {signed(num(r, `delta_${metric}_ci_hi`))}]</div>
            </div>
          );
          return (
            <g key={r.model} onMouseMove={(ev) => tt.show(ev, tip)} onMouseLeave={tt.hide}>
              <rect x={0} y={padT + rowH * i} width={W} height={rowH} fill="transparent" />
              <text x={0} y={yE + 14} className="t-strong" style={{ fontSize: 14 }}>{r.label}</text>
              <line x1={x(num(r, `epl_test_${metric}_ci_lo`))} x2={x(num(r, `epl_test_${metric}_ci_hi`))} y1={yE} y2={yE} stroke={c} strokeWidth={2} opacity={0.45} strokeLinecap="round" />
              <circle cx={x(e)} cy={yE} r={5.5} fill="var(--surface)" stroke={c} strokeWidth={2.5} />
              <line x1={x(num(r, `laliga_${metric}_ci_lo`))} x2={x(num(r, `laliga_${metric}_ci_hi`))} y1={yL} y2={yL} stroke={c} strokeWidth={2} strokeLinecap="round" />
              <circle cx={x(l)} cy={yL} r={6.5} fill={c} stroke="var(--surface)" strokeWidth={2} />
              <text x={x(num(r, `laliga_${metric}_ci_hi`)) + 8} y={yL + 4} className="t-strong num">{f3(l)}</text>
              <text x={x(num(r, `epl_test_${metric}_ci_hi`)) + 8} y={yE + 4} className="num">{f3(e)}</text>
            </g>
          );
        })}
      </svg>
      <div className="legend" style={{ marginTop: 6 }}>
        <span><svg width="16" height="12"><circle cx="8" cy="6" r="4" fill="var(--surface)" stroke="var(--text-2)" strokeWidth="2" /></svg>Ngoại hạng Anh — tập test (57 trận)</span>
        <span><svg width="16" height="12"><circle cx="8" cy="6" r="5" fill="var(--text-2)" /></svg>La Liga — 380 trận</span>
        <span><svg width="22" height="12"><line x1="2" x2="20" y1="6" y2="6" stroke="var(--text-2)" strokeWidth="2" /></svg>Khoảng tin cậy 95%</span>
      </div>
      {tt.node}
    </>
  );
}

/** 5 seed của mỗi mô hình trên hai miền. */
export function SeedStrip({ rows, metric }: { rows: SeedRow[]; metric: Metric }) {
  const tt = useTooltip();
  const W = 760, rowH = 44, padL = 96, padR = 20, padT = 8, H = padT + rowH * MODEL_ORDER.length + 30;
  const vals = rows.map((r) => r[metric]);
  const span = Math.max(...vals) - Math.min(...vals);
  const step = span > 0.2 ? 0.05 : 0.02;
  const lo = Math.floor((Math.min(...vals) - step / 2) / step) * step, hi = Math.ceil((Math.max(...vals) + step / 2) / step) * step;
  const x = (v: number) => padL + ((v - lo) / (hi - lo)) * (W - padL - padR);
  return (
    <>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${METRIC_LABEL[metric]} của từng seed`}>
        {ticks(lo, hi, step).map((t) => (
          <g key={t}><line x1={x(t)} x2={x(t)} y1={padT} y2={H - 26} stroke="var(--grid)" /><text x={x(t)} y={H - 8} textAnchor="middle" className="num">{t.toFixed(2)}</text></g>
        ))}
        {MODEL_ORDER.map((m, i) => {
          const y0 = padT + rowH * i + 14;
          return (
            <g key={m}>
              <text x={0} y={y0 + 12} className="t-strong" style={{ fontSize: 14 }}>{MODEL_LABEL[m]}</text>
              {rows.filter((r) => r.model === m).map((r) => {
                const la = r.domain === "laliga", cy = y0 + (la ? 16 : 0);
                return (
                  <circle key={`${r.seed}${r.domain}`} cx={x(r[metric])} cy={cy} r={5} fill={la ? MODEL_COLOR[m] : "var(--surface)"} stroke={la ? "var(--surface)" : MODEL_COLOR[m]}
                    strokeWidth={2} onMouseMove={(ev) => tt.show(ev, <div><b>{MODEL_LABEL[m]}</b> · seed {r.seed}<div>{la ? "La Liga" : "Ngoại hạng Anh (test)"}</div><div className="num">{METRIC_LABEL[metric]}: {f4(r[metric])}</div><div className="num">Ngưỡng (từ validation NHA): {r.threshold.toFixed(4)}</div></div>)}
                    onMouseLeave={tt.hide} />
                );
              })}
            </g>
          );
        })}
      </svg>
      <div className="legend" style={{ marginTop: 6 }}>
        <span><svg width="16" height="12"><circle cx="8" cy="6" r="4" fill="var(--surface)" stroke="var(--text-2)" strokeWidth="2" /></svg>Ngoại hạng Anh (test)</span>
        <span><svg width="16" height="12"><circle cx="8" cy="6" r="5" fill="var(--text-2)" /></svg>La Liga</span>
        <span>Mỗi chấm là một seed huấn luyện</span>
      </div>
      {tt.node}
    </>
  );
}

/** Đường PR hoặc ROC: nét đứt = Ngoại hạng Anh, nét liền = La Liga. */
export function CurveChart({ curves, kind, model, baseRate }: { curves: { epl_test: CurveSet; laliga: CurveSet }; kind: "pr" | "roc"; model: ModelKey; baseRate?: { epl: number; laliga: number } }) {
  const W = 420, H = 320, pL = 44, pR = 14, pT = 12, pB = 40;
  const x = (v: number) => pL + v * (W - pL - pR), y = (v: number) => H - pB - v * (H - pT - pB);
  const path = (pts: [number, number][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)},${y(b).toFixed(1)}`).join("");
  const c = MODEL_COLOR[model];
  return (
    <div>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={kind === "pr" ? "Đường Precision–Recall" : "Đường ROC"}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={pL} x2={W - pR} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
            <line x1={x(t)} x2={x(t)} y1={pT} y2={H - pB} stroke="var(--grid)" />
            <text x={pL - 8} y={y(t) + 4} textAnchor="end" className="num">{t.toFixed(2)}</text>
            <text x={x(t)} y={H - pB + 16} textAnchor="middle" className="num">{t.toFixed(2)}</text>
          </g>
        ))}
        {kind === "roc" && <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--axis)" />}
        {kind === "pr" && baseRate && <line x1={x(0)} x2={x(1)} y1={y(baseRate.laliga)} y2={y(baseRate.laliga)} stroke="var(--axis)" />}
        <path d={path(curves.epl_test[kind])} fill="none" stroke={c} strokeWidth={2} strokeDasharray="5 4" opacity={0.75} strokeLinejoin="round" />
        <path d={path(curves.laliga[kind])} fill="none" stroke={c} strokeWidth={2.5} strokeLinejoin="round" />
        <text x={(pL + W - pR) / 2} y={H - 6} textAnchor="middle">{kind === "pr" ? "Recall (bắt được bao nhiêu pha có sút)" : "Tỉ lệ báo động giả"}</text>
        <text x={12} y={(pT + H - pB) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(pT + H - pB) / 2})`}>{kind === "pr" ? "Precision" : "Tỉ lệ bắt đúng"}</text>
      </svg>
      <div className="legend">
        <span><svg width="26" height="10"><line x1="1" x2="25" y1="5" y2="5" stroke={c} strokeWidth="2.5" /></svg>La Liga</span>
        <span><svg width="26" height="10"><line x1="1" x2="25" y1="5" y2="5" stroke={c} strokeWidth="2" strokeDasharray="5 4" /></svg>Ngoại hạng Anh (test)</span>
        <span><svg width="26" height="10"><line x1="1" x2="25" y1="5" y2="5" stroke="var(--axis)" /></svg>{kind === "pr" ? "Đoán ngẫu nhiên (tỉ lệ nền La Liga)" : "Đoán ngẫu nhiên"}</span>
      </div>
    </div>
  );
}

/** Hiệu chỉnh xác suất: mô hình nói p thì thực tế bao nhiêu % có sút. */
export function CalibrationChart({ curves, model }: { curves: { epl_test: CurveSet; laliga: CurveSet }; model: ModelKey }) {
  const tt = useTooltip();
  const W = 420, H = 320, pL = 44, pR = 14, pT = 12, pB = 40;
  const x = (v: number) => pL + v * (W - pL - pR), y = (v: number) => H - pB - v * (H - pT - pB);
  const c = MODEL_COLOR[model];
  const line = (pts: CurveSet["calibration"]) => pts.map((p, i) => `${i ? "L" : "M"}${x(p.mean_pred).toFixed(1)},${y(p.observed).toFixed(1)}`).join("");
  return (
    <div>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Biểu đồ hiệu chỉnh xác suất">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={pL} x2={W - pR} y1={y(t)} y2={y(t)} stroke="var(--grid)" />
            <text x={pL - 8} y={y(t) + 4} textAnchor="end" className="num">{t.toFixed(2)}</text>
            <text x={x(t)} y={H - pB + 16} textAnchor="middle" className="num">{t.toFixed(2)}</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--axis)" />
        <path d={line(curves.epl_test.calibration)} fill="none" stroke={c} strokeWidth={2} strokeDasharray="5 4" opacity={0.75} />
        <path d={line(curves.laliga.calibration)} fill="none" stroke={c} strokeWidth={2.5} />
        {curves.laliga.calibration.map((p) => (
          <circle key={p.bin_lo} cx={x(p.mean_pred)} cy={y(p.observed)} r={5} fill={c} stroke="var(--surface)" strokeWidth={2}
            onMouseMove={(e) => tt.show(e, <div><b>La Liga</b> · xác suất {p.bin_lo.toFixed(1)}–{p.bin_hi.toFixed(1)}<div className="num">Mô hình dự đoán TB: {(100 * p.mean_pred).toFixed(1)}%</div><div className="num">Thực tế có sút: {(100 * p.observed).toFixed(1)}%</div><div className="num">{nf(p.n)} pha bóng</div></div>)}
            onMouseLeave={tt.hide} />
        ))}
        <text x={(pL + W - pR) / 2} y={H - 6} textAnchor="middle">Xác suất mô hình đưa ra</text>
        <text x={12} y={(pT + H - pB) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(pT + H - pB) / 2})`}>Tỉ lệ có sút thực tế</text>
      </svg>
      <div className="legend">
        <span><svg width="26" height="10"><line x1="1" x2="25" y1="5" y2="5" stroke={c} strokeWidth="2.5" /></svg>La Liga</span>
        <span><svg width="26" height="10"><line x1="1" x2="25" y1="5" y2="5" stroke={c} strokeWidth="2" strokeDasharray="5 4" /></svg>Ngoại hạng Anh (test)</span>
        <span><svg width="26" height="10"><line x1="1" x2="25" y1="5" y2="5" stroke="var(--axis)" /></svg>Hiệu chỉnh hoàn hảo</span>
      </div>
      {tt.node}
    </div>
  );
}

/** Thanh ngang một chuỗi (ví dụ AUC-PR theo đội). */
export function HBarChart({ rows, color, fmt = f3, baseline, domainMax }: { rows: { label: string; value: number; note?: string }[]; color: string; fmt?: (v: number) => string; baseline?: { value: number; label: string }; domainMax?: number }) {
  const tt = useTooltip();
  const W = 520, rowH = 24, padL = 150, padR = 54, H = rows.length * rowH + 26;
  const max = (domainMax ?? Math.max(...rows.map((r) => r.value), baseline?.value ?? 0)) * 1.05;
  const x = (v: number) => padL + (v / max) * (W - padL - padR);
  return (
    <>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img">
        {rows.map((r, i) => (
          <g key={r.label} onMouseMove={(e) => tt.show(e, <div><b>{r.label}</b><div className="num">{fmt(r.value)}</div>{r.note && <div className="muted">{r.note}</div>}</div>)} onMouseLeave={tt.hide}>
            <rect x={0} y={i * rowH} width={W} height={rowH} fill="transparent" />
            <text x={padL - 10} y={i * rowH + 16} textAnchor="end">{r.label}</text>
            <path d={`M${padL},${i * rowH + 5} H${x(r.value) - 4} a4,4 0 0 1 4,4 v6 a4,4 0 0 1 -4,4 H${padL} Z`} fill={color} />
            <text x={x(r.value) + 6} y={i * rowH + 16} className="num">{fmt(r.value)}</text>
          </g>
        ))}
        <line x1={padL} x2={padL} y1={0} y2={rows.length * rowH} stroke="var(--axis)" />
        {baseline && (
          <g>
            <line x1={x(baseline.value)} x2={x(baseline.value)} y1={0} y2={rows.length * rowH} stroke="var(--text-2)" strokeWidth={1.5} />
            <text x={x(baseline.value)} y={H - 6} textAnchor="middle">{baseline.label}</text>
          </g>
        )}
      </svg>
      {tt.node}
    </>
  );
}
