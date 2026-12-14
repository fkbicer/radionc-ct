"""Standalone Turkish PDF summary of an existing model run."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


def _page(title):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, title, fontsize=17, weight="bold")
    return fig


def _paragraph(fig, y, text, size=10):
    fig.text(0.08, y, text, fontsize=size, va="top", linespacing=1.5)


def _table(fig, frame, box, font=8):
    ax = fig.add_axes(box)
    ax.axis("off")
    t = ax.table(cellText=frame.values, colLabels=frame.columns, loc="upper left", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(font)
    t.scale(1, 1.45)
    for (row, _), cell in t.get_celld().items():
        cell.set_edgecolor("#d5dce5")
        if row == 0:
            cell.set_facecolor("#dbe9f5")
            cell.set_text_props(weight="bold")


def build_pdf(run_dir, dest=None):
    run_dir = Path(run_dir)
    dest = Path(dest) if dest else run_dir / "project_results.pdf"
    metrics = pd.read_csv(run_dir / "metrics.csv")
    comparisons = pd.read_csv(run_dir / "comparisons.csv")
    calibration = pd.read_csv(run_dir / "calibration_summary.csv")
    audit_path = Path("data/features/audit.csv")
    audit = pd.read_csv(audit_path) if audit_path.exists() else None
    import json
    record = json.loads((run_dir / "run.json").read_text())
    plt.rcParams["font.family"] = "DejaVu Sans"
    with PdfPages(dest) as pdf:
        fig = _page("Akciğer BT radyomik projesi | Sonuç raporu")
        _paragraph(fig, .90, "NSCLC Radiomics Lung1 • Evre III kohort • 25 Kasım 2026")
        _paragraph(fig, .85, "Amaç: Tedavi öncesi planlama BT'si ve klinik değişkenlerle\n"
                         "iki yıl içindeki ölüm riskini araştırmak.")
        _paragraph(fig, .76, f"Klinik kohort: 287 hasta. Analize giren: {record['n_patients']} hasta.\n"
                         "Dışlanan: LUNG1-409 (BT kesiti yok). Sınıflar: 173 olay, 113 olay yok.\n"
                         "Görüntüden 214 radyomik; klinik veriden 9 özellik üretildi.")
        _paragraph(fig, .64, "Yöntem", 12)
        _paragraph(fig, .60, "GTV-1 primer tümör konturu kullanıldı. Periferi, GTV-1 dışındaki\n"
                         "geometrik 5 mm halkadır; akciğer dokusuyla sınırlı değildir.\n"
                         "Özellik seçimi her eğitim katında tekrarlandı (en çok 15 radyomik).\n"
                         "5 kat x 10 tekrar dış çapraz doğrulama ve 3 kat iç ayar araması yapıldı.")
        _paragraph(fig, .44, "Modeller: elastic-net lojistik regresyon, doğrusal SVM, random forest,\n"
                         "XGBoost. M0: önsel; M1: klinik; M2: GTV; M5: GTV + periferi;\n"
                         "M6: GTV + periferi + klinik.")
        _paragraph(fig, .30, "Ana bulgu", 12)
        _paragraph(fig, .26, "En yüksek ortalama AUC, M5 random forest modelinde 0.606 idi\n"
                         "(%95 hasta bootstrap aralığı 0.550–0.686). M6 random forest\n"
                         "AUC 0.606 ile çok yakındı. Sonuç keşifseldir; harici doğrulama yoktur.")
        pdf.savefig(fig)
        plt.close(fig)

        fig = _page("Model performansı")
        shown = metrics[["set", "model", "auc", "auc_sd", "auc_ci_low", "auc_ci_high", "balanced_accuracy", "brier"]].copy()
        for col in shown.columns[2:]:
            shown[col] = shown[col].map(lambda x: f"{x:.3f}")
        shown.columns = ["Set", "Model", "AUC", "SD", "GA alt", "GA üst", "Deng. doğr.", "Brier"]
        _table(fig, shown, [.07, .31, .86, .59], 7.4)
        _paragraph(fig, .25, "AUC ve dengeli doğruluk: 10 dış CV tekrarının ortalaması. Güven aralığı:\n"
                         "tekrar ortalamalı hasta tahminlerine 1000 hasta bootstrap çekilişi.\n"
                         "En yüksek değeri 17 yapılandırma arasından seçmek iyimserlik yaratabilir.", 9)
        pdf.savefig(fig)
        plt.close(fig)

        fig = _page("Karşılaştırma ve kalibrasyon")
        rf = comparisons[(comparisons.model == "rf") & (comparisons.a.isin(["M5", "M6"]))].copy()
        rf = rf[["a", "b", "auc_diff", "ci_low", "ci_high", "p_holm"]]
        for col in rf.columns[2:]:
            rf[col] = rf[col].map(lambda x: f"{x:.3f}")
        rf.columns = ["Set A", "Set B", "AUC fark", "GA alt", "GA üst", "Holm p"]
        _table(fig, rf, [.08, .64, .84, .23], 8)
        _paragraph(fig, .72, "Random forest için eşli AUC farkları", 11)
        cal = calibration[(calibration.model == "rf") & (calibration["set"].isin(["M5", "M6"]))]
        _paragraph(fig, .57, "Olasılık kalibrasyonu", 11)
        _paragraph(fig, .53, f"M5 RF: Brier {cal[cal['set']=='M5'].brier.iloc[0]:.3f}; sabit prevalans\n"
                         f"tahminine göre Brier iyileşmesi %{100*cal[cal['set']=='M5'].brier_skill_vs_prevalence.iloc[0]:.1f}.\n"
                         "Bu küçük iyileşme, güçlü bireysel risk tahmini iddiasını desteklemez.")
        _paragraph(fig, .39, "Kalite ve sınırlamalar", 11)
        _paragraph(fig, .35, "286 hastada özellik çıkarımı başarılıdır. 20 hastanın üçer BT kesitinde\n"
                         "kontur hizasında belirgin kayma görülmedi; uzman onayı yapılmadı.\n"
                         "Resmî IBSI fantom kıyaslaması ve harici doğrulama yapılmadı.\n"
                         "Permütasyon testi tamamlanmadı; bu raporda p değeri sunulmuyor.")
        if audit is not None:
            _paragraph(fig, .18, f"Denetim: {int((audit.status=='ok').sum())} başarılı, "
                             f"{int((audit.status!='ok').sum())} başarısız hasta.", 9)
        pdf.savefig(fig)
        plt.close(fig)
    return dest
