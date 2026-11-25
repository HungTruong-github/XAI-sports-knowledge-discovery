import { MODEL_LABEL, ModelsPayload, Overview, nf, pct, useApi } from "../api";
import { Card, ErrorBox, Loading, Tile } from "../components/ui";

export default function Method() {
  const ov = useApi<Overview>("/api/overview");
  const md = useApi<ModelsPayload>("/api/models");
  const err = ov.error ?? md.error;
  if (err) return <main className="page"><ErrorBox msg={err} /></main>;
  if (!ov.data || !md.data) return <main className="page"><Loading /></main>;
  const o = ov.data, m = md.data;
  const ver = new Map(m.verification.map((v) => [`${v.model}-${v.seed}`, v]));

  return (
    <main className="page">
      <div className="page-head">
        <h1>Phương pháp và kiểm chứng</h1>
        <p>Mọi con số trên trang web này sinh ra từ một lần chạy duy nhất, có ghi lại dấu vân tay (SHA-256) của từng mô hình. Trang này trình bày cách làm và những gì đã được kiểm tra để kết quả đáng tin.</p>
      </div>

      <div className="grid g4">
        <Tile label="Mô hình tái lập đúng kết quả gốc" value={`${o.verification.passed}/${o.verification.total}`} hint="So với kết quả test Ngoại hạng Anh đã công bố" />
        <Tile label="Sai lệch xác suất lớn nhất" value={o.verification.max_abs_prob_diff.toExponential(1)} hint="Giữa lần chạy lại và dự đoán đã lưu" />
        <Tile label="Trận La Liga trùng với Ngoại hạng Anh" value="0" hint="Không có rò rỉ dữ liệu giữa hai giải" />
        <Tile label="Huấn luyện trên La Liga" value="Không" hint="Không huấn luyện, không tinh chỉnh, không chọn lại ngưỡng" />
      </div>

      <div className="grid g2">
        <Card title="Quy trình">
          <ul className="plain">
            <li><b>Dữ liệu:</b> StatsBomb Open Data. Nguồn: Premier League 2015/16 (380 trận). Đích: La Liga 2015/16 ({nf(o.target.matches)} trận, {nf(o.target.graphs)} pha kiểm soát bóng, {pct(o.target.prevalence)} có sút).</li>
            <li><b>Pha kiểm soát bóng → đồ thị:</b> nút là cầu thủ, cạnh là đường chuyền thành công theo thứ tự thời gian. Giữ pha có từ 2 đường chuyền; đồ thị cắt trước cú sút đầu tiên. La Liga được xử lý bằng đúng mã nguồn và cấu hình đã dùng cho Premier League.</li>
            <li><b>Nhãn:</b> pha bóng có ít nhất một cú sút của chính đội đang kiểm soát bóng hay không.</li>
            <li><b>Mô hình:</b> GCN, GATv2, GraphSAGE, MPNN; mỗi kiến trúc 5 seed (42, 123, 456, 789, 1024), chọn epoch tốt nhất theo AUC-PR trên tập kiểm định Premier League.</li>
            <li><b>Ngưỡng:</b> mỗi seed dùng ngưỡng tối ưu trên tập kiểm định Premier League của chính nó, áp nguyên sang La Liga.</li>
            <li><b>Khoảng tin cậy:</b> bootstrap theo trận, {nf(o.bootstrap.n)} lần, độc lập trên hai giải; thống kê là trung bình chỉ số của 5 seed.</li>
          </ul>
        </Card>
        <Card title="Những gì đã kiểm tra">
          <ul className="plain">
            <li><b>Đúng mô hình:</b> cả 20 checkpoint được chạy lại trên tập test Premier League; xác suất từng pha bóng và các chỉ số khớp với kết quả đã lưu của lần huấn luyện gốc.</li>
            <li><b>Đúng dữ liệu:</b> đồ thị La Liga dựng lại từ dữ liệu thô bằng mã nguồn hiện tại, cùng 8 đặc trưng nút và 12 đặc trưng cạnh như Premier League.</li>
            <li><b>Không rò rỉ:</b> không trận La Liga nào trùng mã trận với tập huấn luyện, kiểm định hay test của Premier League; không pha bóng nào bị lặp.</li>
            <li><b>Nhất quán:</b> xác suất mô hình tính trực tiếp trên web trùng với xác suất trong bảng kết quả; tỉ số các trận dựng lại từ dữ liệu sự kiện khớp với tỉ số chính thức.</li>
          </ul>
        </Card>
      </div>

      <Card title="Giới hạn cần biết khi đọc kết quả">
        <ul className="plain">
          <li><b>Cùng mùa giải, cùng nhà cung cấp dữ liệu.</b> Cả hai giải đều là mùa 2015/16 và do StatsBomb ghi nhận theo cùng một chuẩn. Kết quả chưa nói gì về mùa giải khác hay nguồn dữ liệu khác.</li>
          <li><b>AUC-PR phụ thuộc tỉ lệ nền.</b> Tỉ lệ pha có sút ở tập test Premier League là {pct(o.source.test_prevalence)}, ở La Liga là {pct(o.target.prevalence)}. So sánh AUC-PR giữa hai giải cần đọc cùng AUC-ROC.</li>
          <li><b>Tập test nguồn nhỏ hơn nhiều.</b> Premier League chỉ có {o.source.test_matches} trận test so với {nf(o.target.matches)} trận La Liga, nên khoảng tin cậy phía Premier League rộng hơn.</li>
          <li><b>Xác suất chưa được hiệu chỉnh.</b> Mô hình huấn luyện với trọng số lớp dương nên xác suất cao hơn tần suất thực; dùng để xếp hạng pha bóng chứ không phải dự báo tần suất.</li>
          <li><b>Lời giải thích mô tả mô hình, không mô tả nhân quả.</b> “Đường chuyền quan trọng” nghĩa là quan trọng với dự đoán của mô hình.</li>
          <li><b>Bảng kết quả cũ trong kho mã.</b> Tệp <code>results/cross_league/model_transfer_metrics.csv</code> được tạo trước đó ghi nhận mức sụt 25–36% ở GCN, GATv2 và GraphSAGE. Với các checkpoint chính thức đã kiểm chứng ở trên, mức sụt đó không tái lập được; các con số trên trang web này thay thế bảng cũ.</li>
        </ul>
      </Card>

      <Card title="Dấu vân tay của 20 mô hình" sub="SHA-256 của từng tệp trọng số được dùng, kèm kết quả đối chiếu trên tập test Premier League.">
        <div className="table-wrap scroll">
          <table>
            <thead><tr><th>Mô hình</th><th className="r">Seed</th><th className="r">Epoch</th><th className="r">Ngưỡng</th><th className="r">AUC-PR test (chạy lại)</th><th className="r">AUC-PR test (gốc)</th><th>Đối chiếu</th><th>SHA-256</th></tr></thead>
            <tbody>
              {m.checkpoints.map((c) => {
                const v = ver.get(`${c.model}-${c.seed}`);
                return (
                  <tr key={`${c.model}-${c.seed}`}>
                    <td>{MODEL_LABEL[c.model]}</td><td className="r">{c.seed}</td><td className="r">{c.epoch}</td><td className="r">{c.threshold_from_epl_validation.toFixed(4)}</td>
                    <td className="r">{v?.auc_pr_recomputed.toFixed(4)}</td><td className="r">{v?.auc_pr_manifest.toFixed(4)}</td>
                    <td>{v?.status === "PASS" ? <span className="badge good">Khớp</span> : <span className="badge bad">Lệch</span>}</td>
                    <td className="mono" title={c.sha256}>{c.sha256.slice(0, 16)}…</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted" style={{ marginTop: 10 }}>
          Lần chạy: {new Date(o.created_at).toLocaleString("vi-VN")}{o.git.commit_sha ? ` · mã nguồn ${String(o.git.commit_sha).slice(0, 7)}` : ""}. Tệp đồ thị La Liga: <span className="mono">{o.target.graphs_sha256.slice(0, 16)}…</span>
        </p>
      </Card>
    </main>
  );
}
