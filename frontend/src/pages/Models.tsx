import { useState } from "react";
import { MODEL_COLOR, MODEL_LABEL, MODEL_ORDER, ModelKey, ModelsPayload, Overview, SummaryRow, f3, f4, nf, pct, useApi } from "../api";
import { CalibrationChart, CurveChart, HBarChart, Metric, SeedStrip } from "../components/charts";
import { Card, ErrorBox, Loading, Seg } from "../components/ui";

const DESC: Record<ModelKey, string> = {
  mpnn: "Truyền thông điệp có dùng đặc trưng của từng đường chuyền (vị trí, hướng, độ dài, thứ tự). Mô hình đề xuất.",
  graphsage: "Gộp thông tin từ các cầu thủ lân cận; không dùng đặc trưng đường chuyền.",
  gatv2: "Cơ chế chú ý giữa các cầu thủ; không dùng đặc trưng đường chuyền.",
  gcn: "Tích chập đồ thị cơ bản; không dùng đặc trưng đường chuyền.",
};
const n = (r: SummaryRow, k: string) => Number(r[k]);

export default function Models() {
  const ov = useApi<Overview>("/api/overview");
  const md = useApi<ModelsPayload>("/api/models");
  const [model, setModel] = useState<ModelKey>("mpnn");
  const [metric, setMetric] = useState<Metric>("auc_pr");
  const err = ov.error ?? md.error;
  if (err) return <main className="page"><ErrorBox msg={err} /></main>;
  if (!ov.data || !md.data) return <main className="page"><Loading /></main>;
  const o = ov.data, m = md.data;
  const row = o.summary.find((r) => r.model === model)!;
  const teams = m.per_team.filter((t) => t.model === model).sort((a, b) => b.auc_pr - a.auc_pr);

  return (
    <main className="page">
      <div className="page-head">
        <h1>So sánh bốn mô hình</h1>
        <p>Mỗi kiến trúc được huấn luyện 5 lần trên Ngoại hạng Anh. Trang này cho thấy từng lần huấn luyện làm việc ra sao trên La Liga, và mô hình mạnh/yếu ở đâu.</p>
      </div>

      <div className="grid g4">
        {MODEL_ORDER.map((k) => {
          const r = o.summary.find((s) => s.model === k)!;
          return (
            <button key={k} className="tile" onClick={() => setModel(k)} style={{ textAlign: "left", cursor: "pointer", font: "inherit", color: "inherit", outline: model === k ? `2px solid ${MODEL_COLOR[k]}` : "none" }}>
              <div className="label"><i className="dot" style={{ background: MODEL_COLOR[k], marginRight: 6 }} />{MODEL_LABEL[k]} · {nf(m.parameters[k])} tham số</div>
              <div className="value num">{f3(n(r, "laliga_auc_pr_mean"))}</div>
              <div className="hint">AUC-PR trên La Liga (Ngoại hạng Anh: {f3(n(r, "epl_test_auc_pr_mean"))})</div>
            </button>
          );
        })}
      </div>

      <Card title="Độ ổn định giữa các lần huấn luyện" sub="Nếu 5 chấm của một mô hình nằm sát nhau, kết quả không phụ thuộc vào may rủi của một lần huấn luyện."
        right={<Seg value={metric} onChange={setMetric} options={[{ v: "auc_pr", label: "AUC-PR" }, { v: "auc_roc", label: "AUC-ROC" }, { v: "brier_score", label: "Brier" }]} />}>
        <SeedStrip rows={o.per_seed} metric={metric} />
      </Card>

      <Card title={`Chi tiết: ${MODEL_LABEL[model]}`} sub={DESC[model]}
        right={<Seg value={model} onChange={setModel} options={MODEL_ORDER.map((k) => ({ v: k, label: MODEL_LABEL[k] }))} />}>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Miền dữ liệu</th><th className="r">AUC-PR</th><th className="r">AUC-ROC</th><th className="r">Brier</th><th className="r">Accuracy</th><th className="r">Precision</th><th className="r">Recall</th><th className="r">F1</th><th className="r">Tỉ lệ có sút</th></tr></thead>
            <tbody>
              {(["epl_test", "laliga"] as const).map((d) => (
                <tr key={d}>
                  <td>{d === "laliga" ? <b>La Liga (380 trận)</b> : "Ngoại hạng Anh (test)"}</td>
                  <td className="r">{f4(n(row, `${d}_auc_pr_mean`))} ± {f4(n(row, `${d}_auc_pr_std`))}</td>
                  <td className="r">{f4(n(row, `${d}_auc_roc_mean`))} ± {f4(n(row, `${d}_auc_roc_std`))}</td>
                  <td className="r">{f4(n(row, `${d}_brier_score_mean`))}</td>
                  <td className="r">{f3(n(row, `${d}_accuracy_mean`))}</td>
                  <td className="r">{f3(n(row, `${d}_precision_mean`))}</td>
                  <td className="r">{f3(n(row, `${d}_recall_mean`))}</td>
                  <td className="r">{f3(n(row, `${d}_f1_mean`))}</td>
                  <td className="r">{pct(n(row, `${d}_prevalence`))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ margin: "8px 0 18px" }}>Trung bình ± độ lệch chuẩn của 5 seed. Accuracy, Precision, Recall, F1 tính tại ngưỡng của từng seed, chọn trên tập kiểm định Ngoại hạng Anh.</p>
        <div className="grid g3">
          <div><h3>Precision–Recall</h3><CurveChart curves={m.curves[model]} kind="pr" model={model} baseRate={{ epl: o.source.test_prevalence, laliga: o.target.prevalence }} /></div>
          <div><h3>ROC</h3><CurveChart curves={m.curves[model]} kind="roc" model={model} /></div>
          <div><h3>Xác suất có đáng tin không?</h3><CalibrationChart curves={m.curves[model]} model={model} /></div>
        </div>
        <p className="small muted" style={{ marginTop: 10 }}>
          Ba biểu đồ vẽ từ xác suất trung bình của 5 seed. Ở biểu đồ thứ ba, đường nằm dưới đường chéo nghĩa là mô hình đưa xác suất cao hơn thực tế: mô hình được huấn luyện với trọng số lớp dương để ưu tiên bắt các pha có sút, nên xác suất dùng để xếp hạng, không nên đọc như tần suất thật.
        </p>
      </Card>

      <Card title={`${MODEL_LABEL[model]} với từng đội La Liga`} sub="AUC-PR tính riêng trên các pha kiểm soát bóng của mỗi đội (trung bình 5 seed). Cho thấy mô hình có bị lệch về một lối chơi nào không.">
        <div className="grid g2">
          <HBarChart rows={teams.slice(0, 10).map((t) => ({ label: t.team, value: t.auc_pr, note: `${nf(t.n_graphs)} pha · ${pct(t.prevalence)} có sút` }))} color={MODEL_COLOR[model]} domainMax={teams[0].auc_pr} />
          <HBarChart rows={teams.slice(10).map((t) => ({ label: t.team, value: t.auc_pr, note: `${nf(t.n_graphs)} pha · ${pct(t.prevalence)} có sút` }))} color={MODEL_COLOR[model]} domainMax={teams[0].auc_pr} />
        </div>
      </Card>
    </main>
  );
}
