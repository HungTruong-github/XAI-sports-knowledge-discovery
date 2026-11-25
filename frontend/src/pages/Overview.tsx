import { useState } from "react";
import { Link } from "react-router-dom";
import { MODEL_COLOR, Overview as OV, SummaryRow, f3, nf, pct, signed, useApi } from "../api";
import { METRIC_LABEL, Metric, TransferChart } from "../components/charts";
import { Card, ErrorBox, Loading, Seg, Tile } from "../components/ui";

const n = (r: SummaryRow, k: string) => Number(r[k]);

function verdict(rows: SummaryRow[]): string {
  const down = rows.filter((r) => n(r, "delta_auc_pr_ci_hi") < 0);
  const up = rows.filter((r) => n(r, "delta_auc_pr_ci_lo") > 0);
  const flat = rows.filter((r) => !down.includes(r) && !up.includes(r));
  const names = (rs: SummaryRow[]) => rs.map((r) => r.label).join(", ");
  const parts: string[] = [];
  if (flat.length) parts.push(`${names(flat)} giữ nguyên chất lượng (chênh lệch AUC-PR không khác 0 có ý nghĩa thống kê)`);
  if (up.length) parts.push(`${names(up)} đạt AUC-PR cao hơn trên La Liga`);
  if (down.length) parts.push(`${names(down)} giảm AUC-PR trên La Liga`);
  const worst = rows.reduce((a, b) => (n(a, "delta_auc_pr") < n(b, "delta_auc_pr") ? a : b));
  return `${parts.join("; ")}. Mức thay đổi lớn nhất theo chiều giảm là ${signed(n(worst, "delta_auc_pr"))} AUC-PR (${worst.label}).`;
}

export default function Overview() {
  const { data, error } = useApi<OV>("/api/overview");
  const [metric, setMetric] = useState<Metric>("auc_pr");
  if (error) return <main className="page"><ErrorBox msg={error} /></main>;
  if (!data) return <main className="page"><Loading /></main>;
  const best = data.summary.reduce((a, b) => (n(a, "laliga_auc_pr_mean") > n(b, "laliga_auc_pr_mean") ? a : b));
  const lift = n(best, "laliga_auc_pr_mean") / data.target.prevalence;

  return (
    <main className="page">
      <section className="hero">
        <span className="eyebrow">Kiểm thử ngoài miền · Ngoại hạng Anh → La Liga</span>
        <h1>Mô hình học từ Ngoại hạng Anh có đọc được bóng đá La Liga không?</h1>
        <p className="lead">
          Bốn mô hình mạng nơ-ron đồ thị được huấn luyện <b>chỉ</b> trên Ngoại hạng Anh 2015/16 để dự đoán: một pha kiểm soát bóng có kết thúc bằng cú sút hay không.
          Ở đây, chúng được giữ nguyên và chạy thẳng trên toàn bộ {nf(data.target.matches)} trận La Liga 2015/16 — giải đấu mà chúng chưa từng thấy.
        </p>
        <div className="verdict"><b>Kết quả:</b> {verdict(data.summary)}</div>
        <div className="controls">
          <Link className="badge accent" to="/tran-dau" style={{ padding: "6px 12px", fontSize: 14 }}>Xem mô hình dự đoán từng pha bóng →</Link>
          <span className="badge good">Đã kiểm chứng {data.verification.passed}/{data.verification.total} mô hình</span>
        </div>
      </section>

      <div className="grid g4">
        <Tile label="Trận La Liga đã kiểm thử" value={nf(data.target.matches)} hint="Toàn bộ mùa 2015/16, không trận nào dùng để huấn luyện" />
        <Tile label="Pha kiểm soát bóng" value={nf(data.target.graphs)} hint={`${nf(data.target.positives)} pha có sút (${pct(data.target.prevalence)})`} />
        <Tile label="Mô hình được kiểm thử" value="20" hint="4 kiến trúc × 5 lần huấn luyện (seed)" />
        <Tile label={`AUC-PR tốt nhất trên La Liga`} value={f3(n(best, "laliga_auc_pr_mean"))} hint={`${best.label} — gấp ${lift.toFixed(1)} lần đoán ngẫu nhiên`} />
      </div>

      <Card title="Quy trình kiểm thử" sub="Ba bước, và không có bước nào cho mô hình nhìn thấy La Liga trước khi bị chấm điểm.">
        <div className="steps">
          <div className="step"><span className="n">1</span><h3>Huấn luyện trên Ngoại hạng Anh</h3>
            <p>380 trận Premier League 2015/16 chia thành tập huấn luyện, kiểm định và test ({data.source.test_matches} trận test, {nf(data.source.test_graphs)} pha bóng). Mỗi kiến trúc huấn luyện 5 lần với 5 seed khác nhau.</p></div>
          <div className="step"><span className="n">2</span><h3>Đóng băng mô hình</h3>
            <p>Trọng số và ngưỡng quyết định (chọn trên tập kiểm định Ngoại hạng Anh) được giữ nguyên. Không huấn luyện lại, không tinh chỉnh, không chọn lại ngưỡng.</p></div>
          <div className="step"><span className="n">3</span><h3>Chấm điểm trên La Liga</h3>
            <p>Cả {nf(data.target.matches)} trận La Liga 2015/16 là dữ liệu test. Mỗi pha bóng được biểu diễn thành một đồ thị chuyền bóng giống hệt cách làm với Ngoại hạng Anh.</p></div>
        </div>
      </Card>

      <Card title="Chất lượng dự đoán: sân nhà so với sân khách"
        sub={<>Mỗi mô hình có hai điểm: trên tập test Ngoại hạng Anh (vòng rỗng) và trên La Liga (chấm đặc). Hai điểm càng gần nhau thì mô hình càng chuyển giao tốt. {metric === "brier_score" ? "Brier càng thấp càng tốt." : "Càng sang phải càng tốt."}</>}
        right={<Seg value={metric} onChange={setMetric} options={[{ v: "auc_pr", label: "AUC-PR" }, { v: "auc_roc", label: "AUC-ROC" }, { v: "brier_score", label: "Brier" }]} />}>
        <TransferChart rows={data.summary} metric={metric} />
        <div className="table-wrap" style={{ marginTop: 14 }}>
          <table>
            <thead><tr><th>Mô hình</th><th className="r">Ngoại hạng Anh (test)</th><th className="r">La Liga</th><th className="r">KTC 95% (La Liga)</th><th className="r">Chênh lệch</th><th className="r">KTC 95% của chênh lệch</th><th>Kết luận</th></tr></thead>
            <tbody>
              {data.summary.map((r) => {
                const lo = n(r, `delta_${metric}_ci_lo`), hi = n(r, `delta_${metric}_ci_hi`);
                const sig = lo > 0 || hi < 0;
                const better = metric === "brier_score" ? hi < 0 : lo > 0;
                return (
                  <tr key={r.model}>
                    <td><span className="legend"><span><i className="dot" style={{ background: MODEL_COLOR[r.model] }} />{r.label}</span></span></td>
                    <td className="r">{n(r, `epl_test_${metric}_mean`).toFixed(4)}</td>
                    <td className="r"><b>{n(r, `laliga_${metric}_mean`).toFixed(4)}</b></td>
                    <td className="r">[{n(r, `laliga_${metric}_ci_lo`).toFixed(4)}, {n(r, `laliga_${metric}_ci_hi`).toFixed(4)}]</td>
                    <td className="r">{signed(n(r, `delta_${metric}`))}</td>
                    <td className="r">[{signed(lo)}, {signed(hi)}]</td>
                    <td>{!sig ? <span className="badge">Không khác biệt</span> : better ? <span className="badge good">Tốt hơn trên La Liga</span> : <span className="badge bad">Kém hơn trên La Liga</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginTop: 10 }}>
          {METRIC_LABEL[metric]} là trung bình của 5 seed. Khoảng tin cậy 95% tính bằng bootstrap theo trận ({nf(data.bootstrap.n)} lần), lấy mẫu độc lập trên hai giải.
          Lưu ý: tỉ lệ pha có sút khác nhau giữa hai tập ({pct(data.source.test_prevalence)} ở test Ngoại hạng Anh, {pct(data.target.prevalence)} ở La Liga), mà AUC-PR phụ thuộc tỉ lệ này — nên xem thêm AUC-ROC, chỉ số không phụ thuộc tỉ lệ nền.
        </p>
      </Card>

      <div className="grid g2">
        <Card title="Mô hình dự đoán điều gì?">
          <ul className="plain">
            <li><b>Đầu vào:</b> một pha kiểm soát bóng, biểu diễn thành đồ thị — mỗi cầu thủ chạm bóng là một nút, mỗi đường chuyền thành công là một cạnh có hướng.</li>
            <li><b>Đầu ra:</b> xác suất pha bóng đó kết thúc bằng một cú sút. Đồ thị bị cắt trước cú sút đầu tiên, nên mô hình không được “nhìn trộm” đáp án.</li>
            <li><b>Thông tin mô hình thấy:</b> vai trò cầu thủ (thủ môn, hậu vệ, tiền vệ, tiền đạo), vị trí trung bình, số đường chuyền; với mỗi đường chuyền là điểm đầu, điểm cuối, độ dài, hướng, độ cao và thứ tự.</li>
            <li><b>Mô hình không thấy:</b> tên đội, tên cầu thủ, tên giải đấu. Vì vậy nó có thể chạy trên bất kỳ giải nào có cùng định dạng dữ liệu.</li>
          </ul>
        </Card>
        <Card title="Đọc các chỉ số thế nào?">
          <ul className="plain">
            <li><b>AUC-PR:</b> khả năng xếp các pha có sút lên trên các pha không sút. Đoán ngẫu nhiên trên La Liga đạt khoảng {f3(data.target.prevalence)}; 1.0 là hoàn hảo.</li>
            <li><b>AUC-ROC:</b> xác suất mô hình chấm một pha có sút cao hơn một pha không sút chọn ngẫu nhiên. 0.5 là đoán mò.</li>
            <li><b>Brier:</b> sai số bình phương của xác suất dự đoán; càng thấp càng tốt.</li>
            <li><b>Ngưỡng quyết định:</b> mô hình mặc định ({data.default.label}, seed {data.default.seed}) báo “sẽ có sút” khi xác suất ≥ {data.default.threshold.toFixed(2)}, ngưỡng này chọn trên dữ liệu Ngoại hạng Anh.</li>
          </ul>
        </Card>
      </div>
    </main>
  );
}
