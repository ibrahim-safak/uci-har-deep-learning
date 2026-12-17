"""Proje 4 (UCI HAR) — Teslime Hazır Akademik Word (.docx) Raporu Oluşturucu.

Bu betik, `outputs/results/` altındaki gerçek deney tablolarını ve
`outputs/figures/` altındaki 13 adet 300-DPI grafiği doğrudan okuyarak
ders yönergesindeki 100 puanlık rubriğe birebir uyumlu Word raporunu üretir.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
RES_DIR = PROJECT_ROOT / "outputs" / "results"
OUT_DOCX = PROJECT_ROOT / "Proje4_Insan_Aktivitesi_Tanima_Raporu.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
STEEL = RGBColor(0x2E, 0x5B, 0x88)
TEXT_DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)

HEX_NAVY = "1B365D"
HEX_ICE = "EEF3F8"
HEX_CALLOUT_BG = "F4F7FB"
HEX_BORDER = "C7D3E3"


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color: str = HEX_BORDER) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def configure_document(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.4)
        section.different_first_page_header_footer = True

        # Üstbilgi (Kapak hariç)
        header_p = section.header.paragraphs[0]
        header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = header_p.add_run(
            "Derin Öğrenme Dersi Dönem Projesi — Proje 4: İnsan Aktivitesi Tanıma (UCI HAR)"
        )
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = MUTED

        # Altbilgi (Sayfa numarası)
        footer_p = section.footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = footer_p.add_run("Sayfa ")
        fr1.font.name = "Calibri"
        fr1.font.size = Pt(9)
        fr1.font.color.rgb = MUTED
        fr_num = footer_p.add_run()
        fr_num.font.name = "Calibri"
        fr_num.font.size = Pt(9)
        fr_num.font.color.rgb = MUTED
        add_page_number_field(fr_num)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = TEXT_DARK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)


def add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="{HEX_NAVY}"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = NAVY


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = STEEL


def add_body(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(5)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.bold = True
        rb.font.color.rgb = TEXT_DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = TEXT_DARK


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.bold = True
        rb.font.color.rgb = TEXT_DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = TEXT_DARK


def add_callout(doc: Document, title: str, text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, HEX_CALLOUT_BG)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="{HEX_NAVY}"/>'
            f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(0)
    rt = p.add_run(title + " ")
    rt.font.name = "Calibri"
    rt.font.size = Pt(10)
    rt.font.bold = True
    rt.font.color.rgb = NAVY
    rb = p.add_run(text)
    rb.font.name = "Calibri"
    rb.font.size = Pt(10)
    rb.font.color.rgb = TEXT_DARK
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(3)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_alignments: list[int] | None = None,
    font_size: float = 9.0,
) -> None:
    # Tablo başlığı (akademik standart: tablo üstünde)
    cp = doc.add_paragraph()
    cp.paragraph_format.space_before = Pt(7)
    cp.paragraph_format.space_after = Pt(3)
    cp.paragraph_format.keep_with_next = True
    rc = cp.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.5)
    rc.font.bold = True
    rc.font.color.rgb = NAVY

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Başlık satırı
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = col_alignments[j] if col_alignments else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h_text))
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Veri satırları
    for i, row_vals in enumerate(rows):
        row = table.rows[i + 1]
        bg = HEX_ICE if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if bg != "FFFFFF":
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = col_alignments[j] if col_alignments else (
                WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = TEXT_DARK
            if i == 0 and "Tablo 5" in caption:
                r.font.bold = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, filename: str, caption: str, width_cm: float = 15.6) -> None:
    img_path = FIG_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Grafik bulunamadı: {img_path}")

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.2)
    rc.font.italic = True
    rc.font.color.rgb = MUTED


def build_cover_page(doc: Document) -> None:
    # Üst kurumsal başlık
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_before = Pt(20)
    r1 = p_uni.add_run("ÇANKIRI KARATEKİN ÜNİVERSİTESİ\n")
    r1.font.name = "Calibri"
    r1.font.size = Pt(14)
    r1.font.bold = True
    r1.font.color.rgb = NAVY
    r2 = p_uni.add_run("[Fakülte Adı] — [Bölüm Adı]\n")
    r2.font.name = "Calibri"
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = STEEL

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.space_before = Pt(28)
    rc = p_course.add_run("DERİN ÖĞRENME DERSİ DÖNEM PROJESİ RAPORU")
    rc.font.name = "Calibri"
    rc.font.size = Pt(12.5)
    rc.font.bold = True
    rc.font.color.rgb = STEEL

    # Ana başlık kutusu
    box = doc.add_table(rows=1, cols=1)
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = box.cell(0, 0)
    set_cell_shading(cell, HEX_NAVY)
    set_cell_margins(cell, top=260, bottom=260, left=220, right=220)
    pt = cell.paragraphs[0]
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_after = Pt(8)
    rt = pt.add_run(
        "AKILLI TELEFON SENSÖR VERİLERİNDEN DERİN ÖĞRENME YAKLAŞIMLARIYLA İNSAN AKTİVİTESİ TANIMA"
    )
    rt.font.name = "Calibri"
    rt.font.size = Pt(17)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    ps = cell.add_paragraph()
    ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ps.paragraph_format.space_after = Pt(0)
    rs = ps.add_run(
        "Proje 4 — UCI HAR Veri Seti Üzerinde 1D-CNN, BiLSTM, Hibrit CNN-BiLSTM-Attention ve Derin MLP Mimarilerinin Karşılaştırmalı Analizi"
    )
    rs.font.name = "Calibri"
    rs.font.size = Pt(11)
    rs.font.color.rgb = RGBColor(0xDC, 0xE6, 0xF2)

    # Boşluk
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(42)

    # Künye tablosu (Öğrenci kolayca kendi bilgilerini doldurabilir)
    meta_rows = [
        ["Proje Konusu", "Proje 4 – Sensör Verilerinden İnsan Aktivitesi Tanıma"],
        ["Veri Seti", "UCI Human Activity Recognition Using Smartphones (30 Denek, 10.299 Örnek)"],
        ["Öğrenci Adı Soyadı", "[Adınız Soyadınız]"],
        ["Öğrenci Numarası", "[Öğrenci Numaranız]"],
        ["Dersin Sorumlusu", "[Öğretim Üyesi Unvanı ve Adı Soyadı]"],
        ["Teslim Tarihi", "Aralık 2026"],
    ]
    meta_tbl = doc.add_table(rows=len(meta_rows), cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(meta_tbl)
    for i, (k, v) in enumerate(meta_rows):
        row = meta_tbl.rows[i]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(5.2)
        c1.width = Cm(10.8)
        set_cell_shading(c0, HEX_ICE)
        set_cell_margins(c0, top=90, bottom=90, left=120, right=120)
        set_cell_margins(c1, top=90, bottom=90, left=120, right=120)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k)
        r0.font.name = "Calibri"
        r0.font.size = Pt(10.5)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(v)
        r1.font.name = "Calibri"
        r1.font.size = Pt(10.5)
        r1.font.color.rgb = TEXT_DARK

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_before = Pt(70)
    rd = p_date.add_run("Çankırı, Aralık 2026")
    rd.font.name = "Calibri"
    rd.font.size = Pt(11)
    rd.font.color.rgb = MUTED

    doc.add_page_break()


def build_report() -> Path:
    # Gerçek CSV sonuçlarını oku
    dist_df = pd.read_csv(RES_DIR / "dataset_sinif_dagilimi.csv")
    ch_df = pd.read_csv(RES_DIR / "kanal_istatistikleri.csv")
    comp_df = pd.read_csv(RES_DIR / "model_karsilastirma.csv")
    bilstm_cls = pd.read_csv(RES_DIR / "sinif_bazli_metrikler_bilstm.csv")
    cnn_cls = pd.read_csv(RES_DIR / "sinif_bazli_metrikler_1d_cnn.csv")
    hybrid_cls = pd.read_csv(RES_DIR / "sinif_bazli_metrikler_cnn_bilstm_attn.csv")
    mlp_cls = pd.read_csv(RES_DIR / "sinif_bazli_metrikler_mlp_561.csv")
    subj_df = pd.read_csv(RES_DIR / "denek_bazli_hatalar_bilstm.csv")
    pairs_df = pd.read_csv(RES_DIR / "karisan_sinif_ciftleri_bilstm.csv")
    wrong_df = pd.read_csv(RES_DIR / "en_yuksek_guvenli_hatalar_bilstm.csv")

    doc = Document()
    configure_document(doc)

    # ==================== KAPAK ====================
    build_cover_page(doc)

    # ==================== ÖZET ====================
    add_h1(doc, "ÖZET")
    add_body(
        doc,
        "Bu çalışmada, akıllı telefonlarda yerleşik üç eksenli ivmeölçer ve jiroskop sensörlerinden "
        "elde edilen çok kanallı zaman serisi verileri kullanılarak altı farklı insan aktivitesinin "
        "(yürüme, merdiven çıkma, merdiven inme, oturma, ayakta durma ve uzanma) derin öğrenme "
        "yöntemleriyle otomatik olarak sınıflandırılması amaçlanmıştır. Deneyler, 30 gönüllüden "
        "50 Hz örnekleme frekansıyla toplanan toplam 10.299 pencereden oluşan UCI Human Activity "
        "Recognition Using Smartphones (UCI HAR) veri seti üzerinde gerçekleştirilmiştir. Kayan "
        "pencerelerdeki %50 örtüşmeden kaynaklanabilecek veri sızıntısını (data leakage) önlemek "
        "amacıyla veri seti rastgele satır bölme yerine tamamen denek bazlı olarak eğitim (17 denek, "
        "5.996 örnek), doğrulama (4 denek, 1.356 örnek) ve test (9 görülmemiş denek, 2.947 örnek) "
        "kümelerine ayrılmıştır; standardizasyon istatistikleri yalnızca eğitim kümesinden hesaplanmıştır.",
    )
    add_body(
        doc,
        "Ham 9 kanallı sensör zaman serileri (128×9) üzerinde 1B Evrişimli Sinir Ağı (1D-CNN), "
        "Çift Yönlü LSTM (BiLSTM) ve zamansal dikkat mekanizmalı hibrit CNN-BiLSTM-Attention "
        "mimarileri geliştirilmiş; ayrıca uçtan uca ham zaman serisi öğrenmesini klasik sinyal işleme "
        "öznitelikleriyle karşılaştırmak amacıyla 561 zaman/frekans özniteliği üzerinde eğitilen bir "
        "Derin MLP modeli referans alınmıştır. Dokunulmamış test kümesinde Derin MLP %96.00 doğruluk "
        "(%95.99 Macro-F1), ham sinyallerle çalışan BiLSTM %95.52 doğruluk (%95.50 Macro-F1 ve en yüksek "
        "0.9971 Macro ROC-AUC), 1D-CNN %94.67 doğruluk (%94.77 Macro-F1) ve CNN-BiLSTM-Attention %92.09 "
        "doğruluk (%92.18 Macro-F1) elde etmiştir. Özellikle 1D-CNN dinamik yürüme/merdiven sınıflarında "
        "(%97.73–%100.00 F1) tüm modelleri geride bırakırken, hata analizi BiLSTM hatalarının %59.1'inin "
        "yerçekimi yönelimi benzerliği nedeniyle SITTING–STANDING çiftinden ve büyük çoğunluğunun "
        "Denek #10'daki bireysel duruş/telefon açısı farkından kaynaklandığını ortaya koymuştur.",
    )
    add_body(
        doc,
        "İnsan Aktivitesi Tanıma (HAR), Derin Öğrenme, Zaman Serisi Sınıflandırma, 1D-CNN, "
        "BiLSTM, Zamansal Dikkat (Temporal Attention), UCI HAR.",
        bold_prefix="Anahtar Kelimeler: ",
    )

    # ==================== 1. PROBLEM TANIMI VE LİTERATÜR ====================
    add_h1(doc, "1. PROBLEM TANIMI, PROJENİN AMACI VE LİTERATÜR ARAŞTIRMASI")

    add_h2(doc, "1.1 Problem Tanımı ve Uygulama Alanları")
    add_body(
        doc,
        "İnsan Aktivitesi Tanıma (Human Activity Recognition — HAR), giyilebilir cihazlar veya "
        "akıllı telefonlardaki atalet ölçüm birimleri (IMU: ivmeölçer ve jiroskop) aracılığıyla "
        "bireylerin günlük fiziksel hareketlerinin otomatik olarak belirlenmesi problemidir. Akıllı "
        "telefonların yaygınlaşmasıyla birlikte ek bir donanım maliyeti gerektirmeden sürekli hareket "
        "takibi yapılabilmesi; yaşlı bireylerde düşme tespiti, uzaktan sağlık ve rehabilitasyon izleme, "
        "sedanter yaşam uyarısı, spor biyomekaniği analizi ve bağlama duyarlı akıllı ev uygulamaları "
        "için yüksek pratik değer taşımaktadır.",
    )

    add_h2(doc, "1.2 Zaman Serisi Aktivite Tanımanın Zorlukları")
    add_body(
        doc,
        "Sensör tabanlı HAR problemi, çok değişkenli ve gürültülü zaman serileri üzerinde çalışma "
        "gerekliliği nedeniyle çeşitli teknik güçlükler barındırır:",
    )
    add_bullet(
        doc,
        "Kişiler arası değişkenlik (Subject Variability): ",
        "Her bireyin adım frekansı, yürüyüş ritmi, boy/kilo oranları ve duruş alışkanlıkları "
        "farklıdır. Eğitimde hiç görülmemiş bir kişiye genelleme yapmak temel zorluktur.",
    )
    add_bullet(
        doc,
        "Statik aktivitelerin fiziksel benzerliği: ",
        "Oturma (SITTING) ve ayakta durma (STANDING) sırasında vücut doğrusal ivmesi ve açısal hız "
        "neredeyse sıfıra yakındır; bu iki sınıfı ayıran temel sinyal, telefonun beldeki hafif eğim "
        "farkından kaynaklanan yerçekimi bileşenidir.",
    )
    add_bullet(
        doc,
        "Örtüşmeli pencerelerde veri sızıntısı riski: ",
        "Zaman serisi veri setleri genellikle %50 örtüşmeli kayan pencereler hâlinde hazırlanır. "
        "Eğitim ve doğrulama ayrımı rastgele yapıldığında aynı zaman diliminin iki parçası farklı "
        "kümelere düşerek yanıltıcı biçimde yüksek doğrulama skorları üretebilir.",
    )

    add_h2(doc, "1.3 Literatür Araştırması")
    add_body(
        doc,
        "Akıllı telefon sensörleriyle aktivite tanıma çalışmalarında ilk kuşak yaklaşımlar yoğun "
        "sinyal işleme ve el ile öznitelik mühendisliğine (hand-crafted feature engineering) dayanmıştır. "
        "Anguita vd. [1], UCI HAR veri setini tanıttıkları çalışmalarında ham 3 eksenli ivme ve jiroskop "
        "sinyallerinden zaman ve frekans (FFT) alanlarında toplam 561 öznitelik türetmiş ve çok sınıflı "
        "Destek Vektör Makineleri (SVM) ile yüksek sınıflandırma başarımı göstermiştir. Ancak el yapımı "
        "öznitelikler alan uzmanlığı gerektirmekte, hesaplama yükü oluşturmakta ve yeni sensör "
        "konfigürasyonlarına kolayca uyarlanamamaktadır.",
    )
    add_body(
        doc,
        "Derin öğrenmenin gelişmesiyle birlikte ham zaman serilerinden uçtan uca otomatik temsil "
        "öğrenen mimariler öne çıkmıştır. Ronao ve Cho [2], 1B Evrişimli Sinir Ağlarının (1D-CNN) ham "
        "sensör verisinden yerel zamansal örüntüleri otomatik çıkarabildiğini ve klasik yöntemlerle "
        "rekabet edebildiğini göstermiştir. Ordóñez ve Roggen [3], önerdikleri DeepConvLSTM mimarisiyle "
        "evrişim katmanlarının yerel öznitelik çıkarım gücünü LSTM katmanlarının sıralı zaman bağımlılığı "
        "modelleme yeteneğiyle birleştirmiştir. Hammerla vd. [4], giyilebilir sensör veri setlerinde "
        "CNN, DNN ve RNN ailelerini sistematik olarak karşılaştırmış; çift yönlü yinelemeli ağların "
        "karmaşık hareket dizilerinde güçlü sonuçlar verdiğini raporlamıştır. Benzer şekilde Murad ve "
        "Pyun [5], derin Çift Yönlü LSTM (BiLSTM) mimarilerinin pencere içindeki geçmiş ve gelecek "
        "bağlamı birlikte işleyerek sınıflandırma doğruluğunu artırdığını göstermiştir. Bahdanau vd. [6] "
        "tarafından önerilen toplamsal dikkat (attention) mekanizmasının zaman serilerine uyarlanması "
        "ise yalnızca performansa değil, modelin karar anında hangi zaman aralıklarına odaklandığının "
        "yorumlanabilirliğine de önemli katkı sağlamaktadır.",
    )

    add_h2(doc, "1.4 Projenin Amacı ve Özgün Katkıları")
    add_body(
        doc,
        "Bu projenin amacı; UCI HAR veri seti üzerinde sıkı bir denek bazlı doğrulama protokolü "
        "uygulayarak dört farklı derin öğrenme yaklaşımını (1D-CNN, BiLSTM, Hibrit CNN-BiLSTM-Attention "
        "ve 561 öznitelikli Derin MLP) adil koşullarda karşılaştırmak, çok boyutlu performans "
        "metrikleri (Accuracy, Macro/Weighted Precision-Recall-F1, ROC-AUC, çıkarım gecikmesi) sunmak, "
        "denek ve sinyal düzeyinde derin hata analizi gerçekleştirmek ve zamansal dikkat haritalarıyla "
        "model kararlarını görselleştirmektir.",
    )

    # ==================== 2. VERİ SETİ VE EDA ====================
    add_h1(doc, "2. VERİ SETİ VE KEŞİFSEL VERİ ANALİZİ (EDA)")

    add_h2(doc, "2.1 Veri Kaynağı ve Toplama Protokolü")
    add_body(
        doc,
        "Çalışmada UCI Machine Learning Repository tarafından yayımlanan Human Activity Recognition "
        "Using Smartphones (v1.0) veri seti kullanılmıştır [1]. Deneyler, 19–48 yaş aralığındaki "
        "30 gönüllünün bel bölgesine sabitlenen Samsung Galaxy S II akıllı telefon ile altı farklı "
        "aktiviteyi gerçekleştirmesi sırasında 50 Hz sabit örnekleme frekansıyla kaydedilmiştir. Ham "
        "ivmeölçer ve jiroskop sinyalleri gürültü filtrelerinden geçirilmiş, 2.56 saniyelik ve %50 "
        "örtüşmeli sabit genişlikli pencerelere (pencere başına 128 örnek) bölünmüştür. Toplam ivme "
        "sinyalinden 0.3 Hz kesim frekanslı Butterworth alçak geçiren filtre kullanılarak yerçekimi "
        "bileşeni ayrıştırılmış ve vücut hareket ivmesi (body_acc) elde edilmiştir.",
    )

    add_h2(doc, "2.2 Veri Yapısı ve Sınıf Dağılımı")
    add_body(
        doc,
        "Veri seti toplam 10.299 pencere içermekte olup hem 9 kanallı ham zaman serisi tensörü "
        "(128 zaman adımı × 9 kanal) hem de 561 elemanlı zaman/frekans öznitelik vektörü olarak "
        "sunulmaktadır. Yapılan veri bütünlüğü kontrollerinde her iki gösterimde de eksik değer (NaN) "
        "sayısının 0 olduğu doğrulanmıştır. Tablo 1 ve Şekil 1, denek bazlı eğitim, doğrulama ve test "
        "bölünmelerindeki sınıf dağılımını göstermektedir. Altı sınıfın tamamı %13.4–%19.1 aralığında "
        "dengeli bir dağılım sergilemektedir; bu nedenle aşırı dengesizlik kaynaklı sentetik örnekleme "
        "(SMOTE vb.) gerekmemiş, ancak yine de sınıf bazlı F1 ve Macro-F1 metrikleri ana değerlendirme "
        "ölçütü olarak benimsenmiştir.",
    )

    t1_headers = [
        "ID", "Aktivite", "Eğitim", "Eğitim (%)", "Doğrulama", "Doğrulama (%)", "Test", "Test (%)", "Toplam"
    ]
    t1_rows = [
        [
            int(r["Sinif_ID"]),
            r["Aktivite"],
            int(r["Egitim"]),
            f"{r['Egitim_%']:.2f}",
            int(r["Dogrulama"]),
            f"{r['Dogrulama_%']:.2f}",
            int(r["Test"]),
            f"{r['Test_%']:.2f}",
            int(r["Toplam"]),
        ]
        for _, r in dist_df.iterrows()
    ]
    t1_rows.append(["—", "TOPLAM", 5996, "100.00", 1356, "100.00", 2947, "100.00", 10299])
    add_styled_table(
        doc,
        "Tablo 1. UCI HAR veri setinin denek bazlı Eğitim (17 denek), Doğrulama (4 denek) ve Test (9 denek) sınıf dağılımı.",
        t1_headers,
        t1_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=8.5,
    )
    add_figure(
        doc,
        "01_sinif_dagilimi.png",
        "Şekil 1. UCI HAR veri setinde 6 aktivite sınıfının denek bazlı Eğitim, Doğrulama ve Test kümelerindeki dağılımı.",
        width_cm=15.0,
    )

    add_h2(doc, "2.3 Ham Sensör Sinyalleri ve Frekans Spektrumu İncelemesi")
    add_body(
        doc,
        "Eğitim bölümündeki 9 ham sensör kanalının standardizasyon öncesi istatistikleri Tablo 2'de "
        "özetlenmiştir. Şekil 2'de altı aktiviteye ait örnek 2.56 saniyelik toplam ivme ve jiroskop "
        "zaman serileri, Şekil 3'te ise Hızlı Fourier Dönüşümü (FFT) ile elde edilen ortalama frekans "
        "spektrumları sunulmuştur. Dinamik aktiviteler (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS) "
        "1–4 Hz aralığında insan adım ritmine karşılık gelen güçlü periyodik salınımlar ve belirgin "
        "frekans tepeleri üretirken, statik aktivitelerde (SITTING, STANDING, LAYING) dinamik salınım "
        "enerjisi sıfıra yaklaşmaktadır.",
    )

    t2_headers = ["Sensör Kanalı", "Fiziksel Birim", "Ortalama", "Std. Sapma", "Minimum", "Maksimum"]
    units = ["g", "g", "g", "rad/sn", "rad/sn", "rad/sn", "g", "g", "g"]
    t2_rows = [
        [
            r["Kanal"],
            units[i],
            f"{r['Ortalama']:+.4f}",
            f"{r['Std_Sapma']:.4f}",
            f"{r['Min']:+.4f}",
            f"{r['Maks']:+.4f}",
        ]
        for i, (_, r) in enumerate(ch_df.iterrows())
    ]
    add_styled_table(
        doc,
        "Tablo 2. Eğitim kümesindeki (17 denek, 5.996 pencere) 9 ham sensör kanalının ön işleme öncesi istatistikleri.",
        t2_headers,
        t2_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=9.0,
    )
    add_figure(
        doc,
        "02_ornek_sensor_sinyalleri.png",
        "Şekil 2. Altı farklı insan aktivitesi için örnek 2.56 saniyelik (128 adım) toplam ivme ve jiroskop zaman serileri.",
        width_cm=15.4,
    )
    add_figure(
        doc,
        "03_frekans_spektrumu_fft.png",
        "Şekil 3. Vücut ivmesi ve jiroskop büyüklükleri için aktivite bazlı ortalama FFT frekans spektrumları.",
        width_cm=15.4,
    )

    add_h2(doc, "2.4 Statik Aktivitelerde Yerçekimi Yönelimi Analizi")
    add_body(
        doc,
        "Şekil 4, üç durağan aktivitenin (SITTING, STANDING, LAYING) pencere içi ortalama toplam ivme "
        "bileşenlerini göstermektedir. Uzanma (LAYING) sırasında telefon yatay eksene geçtiği için "
        "yerçekimi bileşeni X ekseninden (~0g) Y/Z eksenlerine kaymakta ve bu sınıf diğerlerinden "
        "keskin biçimde ayrılmaktadır. Buna karşılık SITTING ve STANDING sınıflarının X, Y ve Z "
        "eksenlerindeki yerçekimi dağılımları yüksek oranda örtüşmektedir; bu fiziksel örtüşme Bölüm 7'de "
        "görüleceği üzere modellerin en temel hata kaynağını oluşturmaktadır.",
    )
    add_figure(
        doc,
        "04_statik_aktiviteler_yercekimi.png",
        "Şekil 4. Statik aktivitelerde (SITTING, STANDING, LAYING) ortalama toplam ivme (yerçekimi yönelimi) dağılımı.",
        width_cm=15.4,
    )

    # ==================== 3. VERİ ÖN İŞLEME ====================
    add_h1(doc, "3. VERİ BÖLME STRATEJİSİ VE VERİ ÖN İŞLEME")

    add_h2(doc, "3.1 Denek Bazlı Bölünme ile Veri Sızıntısının Önlenmesi")
    add_body(
        doc,
        "UCI HAR veri seti resmi olarak 21 eğitim deneği (7.352 örnek) ve 9 test deneği (2.947 örnek) "
        "şeklinde ayrılmıştır. Ders gereksinimleri doğrultusunda hiperparametre seçimi ve erken durdurma "
        "için ayrı bir doğrulama kümesi oluşturulurken rastgele satır bölme yapılmamıştır; çünkü %50 "
        "örtüşmeli kayan pencerelerde ardışık örnekler aynı fiziksel sinyalin yarısını paylaşmaktadır. "
        "Bunun yerine 21 eğitim deneği kişi bazlı olarak iki ayrık kümeye bölünmüştür:",
    )
    add_bullet(
        doc,
        "Eğitim Kümesi (17 Denek — 5.996 örnek, %58.22): ",
        "Denek ID'leri [1, 3, 5, 7, 8, 11, 14, 16, 17, 19, 21, 23, 25, 26, 27, 29, 30].",
    )
    add_bullet(
        doc,
        "Doğrulama Kümesi (4 Denek — 1.356 örnek, %13.17): ",
        "Denek ID'leri [6, 15, 22, 28]. Model seçimi, öğrenme oranı azaltma ve erken durdurma yalnızca bu küme üzerinden yürütülmüştür.",
    )
    add_bullet(
        doc,
        "Test Kümesi (9 Denek — 2.947 örnek, %28.61): ",
        "Denek ID'leri [2, 4, 9, 10, 12, 13, 18, 20, 24]. Eğitim ve ayarlama süreçlerinde kesinlikle kullanılmamış, yalnızca nihai performans ölçümünde değerlendirilmiştir.",
    )

    add_h2(doc, "3.2 Kanal Bazlı ve Öznitelik Bazlı Z-Score Standardizasyonu")
    add_body(
        doc,
        "Tablo 2'de görüldüğü gibi jiroskop kanalları (rad/sn) ile vücut ivme kanalları (g) arasında "
        "4–5 kat genlik farkı bulunmakta ve total_acc_x kanalı +0.8067 g düzeyinde sıfırdan uzak bir "
        "ortalamaya sahip olmaktadır. Gradyan inişinin kararlı yakınsaması için hem 9 ham kanala hem de "
        "561 özniteliğe Z-score standardizasyonu (x' = (x − μ_train) / (σ_train + 10⁻⁸)) uygulanmıştır. "
        "Ortalama ve standart sapma istatistikleri sayısal yuvarlama hatasını önlemek için float64 "
        "hassasiyetinde ve yalnızca 17 eğitim deneğinden hesaplanarak doğrulama ve test kümelerine "
        "aktarılmıştır (Şekil 5).",
    )
    add_figure(
        doc,
        "05_kanal_standardizasyon_karsilastirma.png",
        "Şekil 5. 9 ham sensör kanalının Z-score standardizasyonu öncesi (sol) ve sonrası (sağ) ölçek dağılımları.",
        width_cm=15.4,
    )

    add_h2(doc, "3.3 Zaman Serisi Veri Artırma (Data Augmentation)")
    add_body(
        doc,
        "Ham zaman serisi modelleri (1D-CNN, BiLSTM, CNN-BiLSTM-Attention) için yalnızca eğitim "
        "mini-batch'leri sırasında fiziksel olarak tutarlı üç hafif veri artırma dönüşümü uygulanmıştır: "
        "(i) sensör ölçüm gürültüsünü simüle eden Gauss jitter (σ = 0.025), (ii) bireyler arası hareket "
        "şiddeti farklarına direnç sağlayan kanal bazlı rastgele genlik ölçekleme (N(1.0, 0.05)) ve "
        "(iii) kayan pencere faz kaymasını taklit eden küçük zamansal kaydırma (±4 adım = ±0.08 sn). "
        "Doğrulama, test ve 561 öznitelik tabanlı MLP verilerine veri artırma uygulanmamıştır.",
    )

    # ==================== 4. MODEL MİMARİLERİ ====================
    add_h1(doc, "4. KULLANILAN YÖNTEMLER VE DERİN ÖĞRENME MİMARİLERİ")
    add_body(
        doc,
        "Problemi farklı mimari paradigmalar açısından değerlendirmek amacıyla PyTorch [7] çerçevesinde "
        "dört farklı derin öğrenme modeli tasarlanmış ve Tablo 3'te karşılaştırmalı olarak özetlenmiştir.",
    )

    t3_headers = ["Model", "Giriş Şekli", "Temel Katman Yapısı", "Özetleme / Dikkat", "Parametre"]
    t3_rows = [
        [
            "1D-CNN\n(HAR1DCNN)",
            "(128, 9)\nHam Sinyal",
            "3× [Conv1d(64→128→256, k=5,5,3) + BN + ReLU + MaxPool/Dropout]",
            "Global AvgPool + Global MaxPool (512) → FC(128) → 6",
            "209,606",
        ],
        [
            "BiLSTM\n(HARBiLSTM)",
            "(128, 9)\nHam Sinyal",
            "2 Katmanlı Çift Yönlü LSTM (hidden=128, çıkış=256) + LayerNorm",
            "Zamansal Mean + Max Pooling (512) → FC(128) → 6",
            "604,550",
        ],
        [
            "CNN-BiLSTM-Attn\n(HARCNNBiLSTM)",
            "(128, 9)\nHam Sinyal",
            "2× Conv1d(64→128, 128→32 adım) → 2 Katmanlı BiLSTM(128) + LN",
            "Bahdanau Zamansal Dikkat (256) → FC(128) → 6",
            "754,503",
        ],
        [
            "Derin MLP\n(HARFeatureMLP)",
            "(561,)\nÖznitelik",
            "Linear(561→256→128→64) + BatchNorm1d + ReLU + Dropout(0.4/0.3/0.2)",
            "Doğrudan Tam Bağlantılı Çıkış Katmanı (64 → 6)",
            "185,862",
        ],
    ]
    add_styled_table(
        doc,
        "Tablo 3. Çalışmada geliştirilen ve karşılaştırılan dört derin öğrenme mimarisinin yapısal özeti.",
        t3_headers,
        t3_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=8.6,
    )

    add_h2(doc, "4.1 1B Evrişimli Sinir Ağı (1D-CNN)")
    add_body(
        doc,
        "1D-CNN modeli, zaman ekseni boyunca kayan filtrelerle yerel hareket motiflerini (adım vuruşu, "
        "dönme ivmesi vb.) hiyerarşik olarak öğrenir. İlk blokta 5 adımlık (0.10 sn) çekirdeklerle kısa "
        "ölçekli sinyaller işlenir; iki MaxPool1d(2) adımıyla zaman boyutu 128 → 64 → 32'ye indirgenir. "
        "Özgün mimari tercih olarak son evrişim haritası üzerinde hem Global Average Pooling hem de "
        "Global Max Pooling birlikte birleştirilmiştir (512 boyut): ortalama havuzlama statik aktivitelerde "
        "sürekli yerçekimi yönelimini korurken, maksimum havuzlama yürüyüş ve merdiven sınıflarındaki "
        "keskin ivme tepelerini öne çıkarır.",
    )

    add_h2(doc, "4.2 Çift Yönlü LSTM (BiLSTM)")
    add_body(
        doc,
        "BiLSTM modeli, 128 zaman adımlık ham diziyi hem ileri (t=1→128) hem geri (t=128→1) yönde "
        "işleyen iki katmanlı bir yinelemeli mimaridir. LSTM kapı mekanizmaları uzun dönemli zamansal "
        "bağımlılıkları korur; yalnızca son zaman adımını almak yerine tüm zaman adımları üzerinden "
        "LayerNorm ardından Mean + Max Pooling uygulanarak gradyan akışı ve kararlılık artırılmıştır.",
    )

    add_h2(doc, "4.3 Hibrit CNN-BiLSTM + Zamansal Dikkat (Temporal Attention)")
    add_body(
        doc,
        "Bu hibrit mimari, başlangıçtaki iki 1D-CNN bloğu ile yerel yüksek frekanslı gürültüyü "
        "filtreleyip diziyi 32 özet zaman adımına sıkıştırır; ardından iki katmanlı BiLSTM ile ardışık "
        "bağlamı modeller. Çıkışta yer alan Bahdanau-benzeri toplamsal dikkat katmanı [6], her zaman "
        "adımına e_t = vᵀ tanh(W h_t + b) skoru ve softmax normalizasyonu ile bir önem ağırlığı α_t "
        "atar. Bu sayede hem bağlam vektörü (c = Σ α_t h_t) kritik anlara ağırlık verir hem de α_t "
        "ağırlıkları 128 adıma geri ölçeklenerek kararın görsel açıklaması elde edilir.",
    )

    add_h2(doc, "4.4 561 Öznitelik Üzerinde Derin MLP")
    add_body(
        doc,
        "Derin MLP modeli, UCI HAR veri setinin sunduğu 561 el yapımı zaman ve frekans özniteliğini "
        "(ortalama, standart sapma, korelasyon, FFT enerji bantları, yerçekimi açısı vb.) giriş olarak "
        "alır. Üç gizli katman (256, 128, 64), BatchNorm1d ve kademeli Dropout (0.40 → 0.30 → 0.20) "
        "kullanılarak aşırı öğrenme baskılanmıştır. Bu model, ham zaman serisi modellerinin manuel "
        "öznitelik mühendisliğine kıyasla nerede güçlü veya zayıf kaldığını nesnel biçimde ölçmemizi sağlar.",
    )

    # ==================== 5. DENEYSEL ÇALIŞMALAR ====================
    add_h1(doc, "5. DENEYSEL ÇALIŞMALAR VE EĞİTİM SÜRECİ")

    add_h2(doc, "5.1 Donanım, Yazılım Ortamı ve Hiperparametreler")
    add_body(
        doc,
        "Tüm deneyler tamamen aynı rastgelelik tohumu (seed=42), aynı optimizasyon stratejisi ve "
        "aynı denek bölünmesi üzerinde yürütülmüştür. Aşırı güvenli hatalı tahminleri azaltmak ve "
        "olasılık kalibrasyonunu iyileştirmek amacıyla etiket yumuşatmalı çapraz entropi kaybı "
        "(CrossEntropyLoss, label_smoothing=0.05) kullanılmış; RNN/BiLSTM kararlılığı için gradyan "
        "normu 1.0 ile kırpılmıştır. Öğrenme oranı planlayıcısı ve erken durdurma yalnızca doğrulama "
        "kümesi Macro-F1 skorunu izlemiştir (Tablo 4).",
    )

    t4_headers = ["Parametre / Bileşen", "Seçilen Değer / Yapılandırma", "Tercih Gerekçesi"]
    t4_rows = [
        ["Yazılım Ortamı", "Python 3.11.9, PyTorch 2.6.0+cu124, scikit-learn 1.9.1", "GPU hızlandırmalı modern derin öğrenme ekosistemi"],
        ["Donanım", "NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)", "Hızlı paralel eğitim ve tutarlı çıkarım süresi ölçümü"],
        ["Kayıp Fonksiyonu", "CrossEntropyLoss (label_smoothing = 0.05)", "Olasılık kalibrasyonu ve aşırı güvenin önlenmesi"],
        ["Optimizasyon", "AdamW (lr = 1×10⁻³, weight_decay = 1×10⁻⁴)", "Ayrıştırılmış L2 düzenlileştirme ile hızlı yakınsama"],
        ["LR Planlayıcı", "ReduceLROnPlateau (mode='max', factor=0.5, patience=4)", "Doğrulama Macro-F1 durgunlaştığında ince ayar"],
        ["Gradyan Kırpma", "clip_grad_norm_(max_norm = 1.0)", "BiLSTM katmanlarında gradyan patlamasını önleme"],
        ["Erken Durdurma", "patience = 12 (Doğrulama Macro-F1 en iyi ağırlık kaydı)", "Gereksiz eğitimi ve aşırı öğrenmeyi önleme"],
        ["Mini-Batch / Epoch / Seed", "Batch Size = 64, Maks. Epoch = 60, Seed = 42", "Tekrarlanabilirlik ve dengeli gradyan kestirimi"],
    ]
    add_styled_table(
        doc,
        "Tablo 4. Deneysel ortam ve ortak eğitim hiperparametreleri.",
        t4_headers,
        t4_rows,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=8.7,
    )

    add_h2(doc, "5.2 Öğrenme Eğrileri ve Erken Durdurma Gözlemleri")
    add_body(
        doc,
        "Şekil 6, dört modelin eğitim ve doğrulama kayıpları ile doğrulama doğruluk/Macro-F1 "
        "eğrilerini göstermektedir. Tüm modeller ilk 5–10 epoch içinde hızla yakınsamıştır. "
        "1D-CNN 13. epoch'ta (%97.45 Val Macro-F1), BiLSTM 16. epoch'ta, CNN-BiLSTM-Attention "
        "7. epoch'ta (%97.37 Val Macro-F1) ve Derin MLP 21. epoch'ta (%96.20 Val Macro-F1) en iyi "
        "doğrulama ağırlıklarını kaydetmiş ve erken durdurma mekanizması aşırı öğrenmeyi önleyerek "
        "eğitimi sonlandırmıştır. Derin MLP'de eğitim doğruluğu %99.3'e yaklaşırken doğrulama kaybının "
        "21. epoch sonrasında hafifçe yükselmesi, erken durdurmanın ve en iyi ağırlığa geri dönmenin "
        "ne kadar kritik olduğunu doğrulamaktadır.",
    )
    add_figure(
        doc,
        "06_egitim_egrileri.png",
        "Şekil 6. Dört derin öğrenme modelinin eğitim/doğrulama kayıp ve doğrulama Accuracy / Macro-F1 öğrenme eğrileri.",
        width_cm=15.8,
    )

    # ==================== 6. SONUÇLAR ====================
    add_h1(doc, "6. DENEYSEL SONUÇLAR")

    add_h2(doc, "6.1 Genel Test Kümesi Karşılaştırması")
    add_body(
        doc,
        "Tüm modeller eğitim tamamlandıktan sonra daha önce hiç görmedikleri 9 test deneği "
        "(2.947 pencere) üzerinde değerlendirilmiştir. Tablo 5 ve Şekil 7, zorunlu performans "
        "metriklerinin yanı sıra parametre sayısı, eğitim süresi ve gerçek zamanlı mobil dağıtım "
        "açısından kritik olan örnek başına çıkarım süresini (ms) birlikte sunmaktadır.",
    )

    t5_headers = [
        "Model", "Acc (%)", "Macro P (%)", "Macro R (%)", "Macro F1 (%)",
        "W. F1 (%)", "ROC-AUC", "Parametre", "Eğt. (sn)", "Çık. (ms)"
    ]
    t5_rows = [
        [
            r["Model"],
            f"{r['Accuracy_%']:.2f}",
            f"{r['Macro_Precision_%']:.2f}",
            f"{r['Macro_Recall_%']:.2f}",
            f"{r['Macro_F1_%']:.2f}",
            f"{r['Weighted_F1_%']:.2f}",
            f"{r['ROC_AUC_OvR']:.4f}",
            f"{int(r['Parametre_Sayisi']):,}",
            f"{r['Egitim_Suresi_sn']:.1f}",
            f"{r['Cikarim_ms_ornek']:.4f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Tablo 5. Dört derin öğrenme modelinin dokunulmamış test kümesi (2.947 örnek, 9 denek) performans karşılaştırması.",
        t5_headers,
        t5_rows,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 9,
        font_size=8.0,
    )
    add_figure(
        doc,
        "08_model_karsilastirma_metrikler.png",
        "Şekil 7. Dört modelin test kümesi üzerindeki Accuracy, Macro Precision, Macro Recall, Macro F1 ve ROC-AUC karşılaştırması.",
        width_cm=15.4,
    )

    add_h2(doc, "6.2 Karmaşıklık Matrisleri (Confusion Matrix)")
    add_body(
        doc,
        "Şekil 8'de tüm modellerin hem ham örnek sayısını hem de satır bazlı doğruluk yüzdesini "
        "(Recall) gösteren karmaşıklık matrisleri yan yana sunulmuştur. Dört mimarinin tamamında "
        "LAYING sınıfı %96.6–%100.0 aralığında neredeyse kusursuz ayrılırken, diyagonal dışındaki "
        "hücrelerin büyük çoğunluğunun SITTING ve STANDING sınıfları arasındaki 2×2 blokta "
        "yoğunlaştığı açıkça görülmektedir.",
    )
    add_figure(
        doc,
        "07_confusion_matrix_karsilastirma.png",
        "Şekil 8. Dört modelin test kümesi karmaşıklık matrisleri (hücre içi değerler: örnek sayısı ve satır yüzdesi).",
        width_cm=15.6,
    )

    add_h2(doc, "6.3 Sınıf Bazlı Performans ve ROC-AUC Analizi")
    add_body(
        doc,
        "Tablo 6, tüm modellerin her bir aktivite sınıfındaki F1-score değerlerini ve en yüksek "
        "başarımlı ham zaman serisi modeli olan BiLSTM'in ayrıntılı Precision, Recall ve Support "
        "değerlerini göstermektedir. Şekil 9 sınıf bazlı F1 karşılaştırmasını, Şekil 10 ise "
        "BiLSTM modelinin çok sınıflı (One-vs-Rest) ROC eğrilerini sunmaktadır. BiLSTM tüm sınıflarda "
        "0.99'un üzerinde çok güçlü ayırt ediciliğe ulaşarak 0.9971 Macro ROC-AUC değerini elde etmiştir.",
    )

    t6_headers = [
        "Aktivite", "Destek", "BiLSTM P", "BiLSTM R", "BiLSTM F1",
        "1D-CNN F1", "Hibrit F1", "MLP-561 F1"
    ]
    t6_rows = []
    for i in range(len(bilstm_cls)):
        t6_rows.append([
            f"{bilstm_cls.loc[i, 'Aktivite']} ({bilstm_cls.loc[i, 'Aktivite_TR']})",
            int(bilstm_cls.loc[i, "Support"]),
            f"{bilstm_cls.loc[i, 'Precision']*100:.2f}%",
            f"{bilstm_cls.loc[i, 'Recall']*100:.2f}%",
            f"{bilstm_cls.loc[i, 'F1_Score']*100:.2f}%",
            f"{cnn_cls.loc[i, 'F1_Score']*100:.2f}%",
            f"{hybrid_cls.loc[i, 'F1_Score']*100:.2f}%",
            f"{mlp_cls.loc[i, 'F1_Score']*100:.2f}%",
        ])
    add_styled_table(
        doc,
        "Tablo 6. Aktivite sınıflarına göre BiLSTM ayrıntılı metrikleri ve dört modelin F1-Score karşılaştırması.",
        t6_headers,
        t6_rows,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 7,
        font_size=8.4,
    )
    add_figure(
        doc,
        "09_sinif_bazli_f1_karsilastirma.png",
        "Şekil 9. Altı insan aktivitesi için dört modelin sınıf bazlı F1-score (%) karşılaştırması.",
        width_cm=15.4,
    )
    add_figure(
        doc,
        "10_roc_egrileri_en_iyi_model.png",
        "Şekil 10. En başarılı ham zaman serisi modeli olan BiLSTM'in çok sınıflı (One-vs-Rest) ROC eğrileri ve AUC skorları.",
        width_cm=13.4,
    )

    # ==================== 7. TARTIŞMA, HATA ANALİZİ VE SINIRLILIKLAR ====================
    add_h1(doc, "7. TARTIŞMA, HATA ANALİZİ VE SINIRLILIKLAR")

    add_h2(doc, "7.1 Mimari Karşılaştırma ve Önemli Bilimsel Bulgular")
    add_body(
        doc,
        "Elde edilen sonuçlar, yalnızca genel doğruluk sırasının ötesinde derin öğrenme tasarımı "
        "açısından üç önemli bilimsel çıkarım sunmaktadır:",
    )
    add_bullet(
        doc,
        "Dinamik vs. Statik Sınıflarda Uzmanlaşma: ",
        "Tablo 6 incelendiğinde, 1D-CNN modelinin üç dinamik aktivitenin tamamında (WALKING %100.00 F1, "
        "WALKING_UPSTAIRS %97.73 F1, WALKING_DOWNSTAIRS %98.25 F1) 561 öznitelikli Derin MLP dâhil "
        "tüm modelleri geride bıraktığı görülmektedir. Derin MLP'nin genel sıralamada %96.00 ile birinci "
        "olmasının temel sebebi, el ile tasarlanmış yerçekimi-açı öznitelikleri sayesinde SITTING "
        "(%92.45 F1) ve STANDING (%93.49 F1) sınıflarında ham zaman serisi modellerine göre +2 ile +7 "
        "puan daha yüksek skor elde etmesidir.",
    )
    add_bullet(
        doc,
        "Doğruluk–Hız Ödünleşimi (Mobil/Uç Cihaz Uygunluğu): ",
        "Ham sinyallerde BiLSTM %95.52 doğruluk ve 0.9971 ROC-AUC ile liderdir; ancak yinelemeli "
        "yapısı nedeniyle 0.0768 ms/örnek çıkarım süresine ve 604K parametreye sahiptir. 1D-CNN ise "
        "yalnızca 0.85 puan daha düşük doğrulukla (%94.67) yaklaşık 3 kat daha az parametre (209K) "
        "ve 5.2 kat daha hızlı çıkarım (0.0146 ms/örnek) sunarak gerçek zamanlı akıllı telefon "
        "uygulamaları için en verimli ham sinyal mimarisi olarak öne çıkmaktadır.",
    )
    add_bullet(
        doc,
        "Model Kapasitesi ve Kişiler Arası Aşırı Öğrenme: ",
        "En yüksek parametre sayısına sahip olan CNN-BiLSTM-Attention (754K parametre), 17 eğitim "
        "deneğinde 7. epoch'ta %97.37 doğrulama Macro-F1 değerine ulaşmasına karşın görülmemiş 9 test "
        "deneğinde %92.09 doğruluğa gerilemiştir. Bu durum, görece az sayıda bağımsız denek içeren "
        "sensör veri setlerinde yüksek kapasiteli hibrit modellerin denek-özgü örüntüleri daha hızlı "
        "ezberleyebildiğini göstermektedir.",
    )

    add_h2(doc, "7.2 Detaylı Hata Analizi (Sınıf Çiftleri, Denek Etkisi ve Sinyal İncelemesi)")
    add_body(
        doc,
        "En başarılı ham zaman serisi modeli olan BiLSTM üzerinde yapılan detaylı hata analizinde, "
        "2.947 test penceresinin yalnızca 132'sinin (%4.48) yanlış sınıflandırıldığı belirlenmiştir. "
        "Tablo 7'de en sık karışan sınıf çiftleri, Tablo 8'de 9 test deneğinin bireysel doğruluk "
        "oranları ve Tablo 9'da modelin en yüksek güvenle yanıldığı ilk 6 örnek sunulmuştur (Şekil 11 "
        "ve Şekil 12).",
    )

    t7_headers = ["Sıra", "Gerçek Sınıf", "Tahmin Edilen Sınıf", "Hata Sayısı", "Toplam Hatadaki Pay (%)"]
    total_err = int(pairs_df["Hata_Sayisi"].sum())
    t7_rows = [
        [
            i + 1,
            r["Gercek"],
            r["Tahmin"],
            int(r["Hata_Sayisi"]),
            f"{100.0 * r['Hata_Sayisi'] / total_err:.1f}%",
        ]
        for i, (_, r) in enumerate(pairs_df.head(6).iterrows())
    ]
    add_styled_table(
        doc,
        "Tablo 7. BiLSTM (Ham Sinyal) modelinin test kümesinde en sık karıştırdığı ilk 6 aktivite çifti (toplam 132 hata).",
        t7_headers,
        t7_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=8.7,
    )

    t8_headers = ["Test Deneği ID", "Örnek Sayısı", "Hatalı Örnek", "Doğruluk (%)"]
    t8_rows = [
        [int(r["Denek_ID"]), int(r["Ornek_Sayisi"]), int(r["Hatali_Sayisi"]), f"{r['Dogruluk_%']:.2f}%"]
        for _, r in subj_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Tablo 8. BiLSTM modelinin 9 görülmemiş test deneği üzerindeki kişi bazlı doğruluk dağılımı.",
        t8_headers,
        t8_rows,
        col_alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT],
        font_size=8.8,
    )
    add_figure(
        doc,
        "11_hata_analizi_denek_ve_ciftler.png",
        "Şekil 11. BiLSTM modelinin test deneklerine göre doğruluk dağılımı (sol) ve en sık karıştırılan sınıf çiftleri (sağ).",
        width_cm=15.6,
    )

    add_callout(
        doc,
        "Kritik Hata Analizi Bulgusu (Denek #10 ve SITTING↔STANDING):",
        "Tablo 7 ve Tablo 8 birlikte değerlendirildiğinde iki çarpıcı sonuç ortaya çıkar: "
        "(1) Tüm 132 hatanın %59.1'i (58 SITTING→STANDING + 20 STANDING→SITTING = 78 örnek) yalnızca "
        "oturma ve ayakta durma sınıfları arasındadır. "
        "(2) 9 test deneğinin üçünde (Denek #13, #18, #24) %100.00, üçünde (Denek #4, #12, #20) "
        "%98.42–%99.15 doğruluk elde edilirken, tek başına Denek #10 (%70.07 doğruluk, 88/132 hata) "
        "tüm test hatalarının %66.7'sini oluşturmaktadır.",
    )

    t9_headers = [
        "Test İndeksi", "Denek ID", "Gerçek Sınıf", "Tahmin Edilen", "Tahmin Güveni (%)", "Gerçek Sınıf Olas. (%)"
    ]
    t9_rows = [
        [
            int(r["Test_Indeksi"]),
            int(r["Denek_ID"]),
            r["Gercek_Sinif"],
            r["Tahmin_Edilen"],
            f"{r['Tahmin_Guveni_%']:.2f}%",
            f"{r['Gercek_Sinif_Olasiligi_%']:.2f}%",
        ]
        for _, r in wrong_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Tablo 9. BiLSTM modelinin en yüksek güvenle yanlış sınıflandırdığı 6 test örneği (tamamı Denek #10).",
        t9_headers,
        t9_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=8.6,
    )
    add_body(
        doc,
        "Şekil 12, Tablo 9'da listelenen en yüksek güvenli 6 hatanın ham sensör sinyallerini "
        "göstermektedir. Dikkat çekici biçimde bu 6 örneğin tamamı Denek #10'a aittir. Beş "
        "STANDING→SITTING vakasında toplam ivme X ≈ +1.00 g ve Y ≈ +0.20 g düzeyinde neredeyse "
        "tamamen düz çizgiler oluşturmaktadır; yani Denek #10 ayakta dururken telefon belinde diğer "
        "deneklerin oturma pozisyonuna benzeyen hafif bir yan eğimle konumlanmıştır. Altıncı örnekte "
        "(Test #1152, WALKING→WALKING_DOWNSTAIRS, %95.45 güven) ise X eksenindeki düşey ivme tepelerinin "
        "2.0 g seviyesine ulaşması nedeniyle Denek #10'un sert adımlı düz yürüyüşü merdiven inme darbe "
        "profiliyle karıştırılmıştır.",
    )
    add_figure(
        doc,
        "12_hata_analizi_yanlis_ornekler.png",
        "Şekil 12. BiLSTM modelinin en yüksek güvenle yanlış sınıflandırdığı 6 test penceresinin ham sensör sinyalleri.",
        width_cm=15.6,
    )

    add_h2(doc, "7.3 Zamansal Dikkat (Temporal Attention) Yorumlanabilirliği")
    add_body(
        doc,
        "Şekil 13, CNN-BiLSTM-Attention modelinin altı aktivitede 2.56 saniyelik pencerenin hangi "
        "zaman aralıklarına daha yüksek dikkat ağırlığı (koyu kırmızı bölgeler) verdiğini göstermektedir. "
        "Dinamik sınıflarda (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS) dikkat bantlarının adım "
        "vuruşlarına karşılık gelen yüksek ivme (1.4–2.0 g) ve jiroskop tepe noktalarıyla belirgin "
        "biçimde hizalandığı görülmektedir. STANDING örneğinde ise pencerenin ilk 0.3 saniyesindeki "
        "geçici jiroskop kıpırdanması (0.85 rad/sn) düşük ağırlıkla (açık sarı) bastırılmış, model "
        "kararını sinyalin durgunlaştığı 0.7–2.5 sn aralığına odaklamıştır. Alt soldaki SITTING test "
        "örneğinin düz bir ivme profiliyle STANDING (%92.1) olarak tahmin edilmesi ise statik duruş "
        "belirsizliğini görsel olarak bir kez daha doğrulamaktadır.",
    )
    add_figure(
        doc,
        "13_temporal_attention_haritasi.png",
        "Şekil 13. CNN-BiLSTM-Attention zamansal dikkat haritası (koyu kırmızı bölgeler kararda en etkili zaman aralıklarıdır).",
        width_cm=15.6,
    )

    add_h2(doc, "7.4 Çalışmanın Sınırlılıkları")
    add_bullet(
        doc,
        "Sabit sensör konumu: ",
        "UCI HAR verisi yalnızca telefon bel bölgesine sabitlenerek toplanmıştır; gerçek dünyada "
        "telefonun cepte, elde veya çantada serbest yönelimlerle taşınması performansı etkileyebilir.",
    )
    add_bullet(
        doc,
        "Sınırlı denek sayısı ve laboratuvar ortamı: ",
        "30 gönüllüden (17 eğitim deneği) toplanan kontrollü kayıtlar, yaşlı veya hareket kısıtlılığı "
        "olan popülasyonların doğal yürüyüş çeşitliliğini tam olarak temsil etmeyebilir.",
    )
    add_bullet(
        doc,
        "Geçiş aktivitelerinin kapsam dışı olması: ",
        "Oturmadan ayağa kalkma (sit-to-stand) veya ayaktan oturmaya geçme gibi geçiş pencereleri "
        "veri setinin 6 temel sınıfında yer almamaktadır.",
    )

    # ==================== 8. SONUÇ VE GELECEK ÇALIŞMALAR ====================
    add_h1(doc, "8. SONUÇ VE GELECEK ÇALIŞMALAR")
    add_body(
        doc,
        "Bu çalışmada UCI HAR veri seti üzerinde veri sızıntısız, denek bazlı bir deney düzeneği "
        "kurularak dört farklı derin öğrenme mimarisi sistematik biçimde karşılaştırılmıştır. Sonuçlar, "
        "el ile öznitelik mühendisliği gerektiren Derin MLP'nin %96.00 doğrulukla en yüksek genel "
        "skoru elde etmesine karşın, yalnızca ham 9 kanallı sensör sinyalleriyle çalışan BiLSTM'in "
        "%95.52 doğruluk ve 0.9971 Macro ROC-AUC ile bu performansa neredeyse eşitlendiğini; 1D-CNN'in "
        "ise dinamik yürüme/merdiven sınıflarında %97.73–%100.00 F1 skorlarına 5.2 kat daha hızlı "
        "çıkarım süresiyle ulaştığını göstermiştir. Kapsamlı hata analizi, temel performans darboğazının "
        "statik SITTING–STANDING duruş örtüşmesi ve Denek #10 örneğinde açıkça görülen bireysel telefon "
        "açısı farkları olduğunu kanıtlamıştır.",
    )
    add_body(
        doc,
        "Gelecek çalışmalarda şu geliştirme yönleri değerlendirilebilir: (i) ham zaman serisi "
        "temsillerini (1D-CNN/BiLSTM) yerçekimi açısı ve spektral özniteliklerle birleştiren "
        "çok-kipli (multi-modal) bir füzyon mimarisi kurulması, (ii) telefonun beldeki açısal kaymasına "
        "karşı 3B eksen döndürme (3D random rotation) veri artırması ve alan uyarlama (domain adaptation) "
        "tekniklerinin eklenmesi, (iii) Leave-One-Subject-Out (LOSO) çapraz doğrulama ile denek bazlı "
        "varyansın daha kapsamlı ölçülmesi ve (iv) 1D-CNN modelinin INT8 nicemleme (quantization) ile "
        "ONNX/ExecuTorch üzerinden gerçek zamanlı bir mobil uygulamaya dağıtılması.",
    )

    # ==================== 9. KAYNAKÇA ====================
    add_h1(doc, "9. KAYNAKÇA")
    refs = [
        "[1] Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013), Bruges, Belgium, 437–442.",
        "[2] Ronao, C. A., & Cho, S. B. (2016). Human activity recognition with smartphone sensors using deep learning neural networks. Expert Systems with Applications, 59, 235–244.",
        "[3] Ordóñez, F. J., & Roggen, D. (2016). Deep convolutional and LSTM recurrent neural networks for multimodal wearable activity recognition. Sensors, 16(1), 115.",
        "[4] Hammerla, N. Y., Halloran, S., & Plötz, T. (2016). Deep, convolutional, and recurrent models for human activity recognition using wearables. Proceedings of the 25th International Joint Conference on Artificial Intelligence (IJCAI 2016), 1533–1540.",
        "[5] Murad, A., & Pyun, J. Y. (2017). Deep recurrent neural networks for human activity recognition. Sensors, 17(11), 2556.",
        "[6] Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. 3rd International Conference on Learning Representations (ICLR 2015).",
        "[7] Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems (NeurIPS), 32.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(ref)
        r.font.name = "Calibri"
        r.font.size = Pt(9.8)
        r.font.color.rgb = TEXT_DARK

    # ==================== 10. KATKI VE YAPAY ZEKÂ BEYANI ====================
    add_h1(doc, "10. ÇALIŞMA KATKI TABLOSU VE YAPAY ZEKÂ ARAÇLARI KULLANIM BEYANI")

    add_h2(doc, "10.1 Çalışma Katkı Beyanı")
    add_body(
        doc,
        "Bu proje bireysel olarak yürütülmüştür (grup çalışması yapılması hâlinde aşağıdaki tablo "
        "tüm grup üyelerinin adları ve somut görev dağılımlarıyla güncellenmelidir):",
    )
    add_styled_table(
        doc,
        "Tablo 10. Proje görev ve katkı dağılımı.",
        ["Öğrenci / Üye", "Sorumlu Olduğu Görevler", "Projeye Somut Katkısı"],
        [
            [
                "[Adınız Soyadınız]",
                "Veri analizi, model geliştirme, deneyler ve raporlama",
                "UCI HAR veri setinin incelenmesi, denek bazlı ön işleme hattının kurulması, "
                "4 derin öğrenme modelinin (1D-CNN, BiLSTM, CNN-BiLSTM-Attention, Derin MLP) "
                "eğitilmesi, test değerlendirmesi, hata analizi ve bilimsel raporun hazırlanması.",
            ]
        ],
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size=9.0,
    )

    add_h2(doc, "10.2 Yapay Zekâ Araçları Kullanım Beyanı")
    add_body(
        doc,
        "Dersin akademik beklentileri (Bölüm 8) doğrultusunda şeffaflık ilkesi gereği; bu projenin "
        "kod mimarisinin yapılandırılması, PyTorch eğitim/görselleştirme betiklerinin hata ayıklanması "
        "ve rapor düzenlemesi aşamalarında yapay zekâ destekli kodlama asistanından yararlanılmıştır. "
        "Tüm deneyler NVIDIA GeForce RTX 4050 GPU üzerinde bizzat çalıştırılmış, elde edilen sayısal "
        "çıktılar, tablolar ve 13 adet grafik doğrudan deney sonuçlarından üretilerek yazar tarafından "
        "incelenmiş ve doğrulanmıştır.",
    )

    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    out_file = build_report()
    print(f"[BAŞARILI] Word raporu oluşturuldu: {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
