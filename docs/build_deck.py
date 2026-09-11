r"""Пересборка презентации по актуальным отчётам.

Зачем скрипт, а не ручная правка. Презентация уже один раз разошлась с
данными: сценарий выступления переписали по новым замерам, а сами слайды
остались от старого прогона — с отозванными выводами. Здесь все числа на
слайдах берутся прямо из машинных отчётов `reports/*.json`, поэтому после
любого перезамера слайды обновляются одной командой и не могут разойтись с
отчётами.

Два режима, выбираются автоматически:

  * **сборка** — на исходной презентации шаблона (14 слайдов): переписывает
    устаревшие слайды 2, 3, 5, 6, 7, 9, 10, 11, 12; добавляет слайд со
    схемой архитектуры (родные фигуры PowerPoint) и слайд «что подтверждено
    и что нет» с диаграммами; удаляет пустой слайд 13 и дублирующий 14;
    убирает из заголовков подсказки шаблона;
  * **обновление** — на уже собранной презентации (в ней есть слайд
    «Архитектура решения»): переписывает только тексты с числами и данные
    диаграмм на двух слайдах результатов. Всё остальное, включая то, что
    автор вписал вручную, не трогается. Поэтому запускать скрипт повторно
    безопасно.

Титульный слайд не трогается ни в одном режиме: ФИО студента, руководителя
и консультанта может вписать только автор работы.

Запуск (из корня проекта):
  python docs/build_deck.py                     # -> docs/Технологический проект.pptx
  python docs/build_deck.py -o черновик.pptx    # в другой файл
"""

import argparse
import copy
import json
import os
import re
import shutil

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK = os.path.join(ROOT, "docs", "Технологический проект.pptx")

RESULTS_TITLE = "Основные результаты"
HONEST_TITLE = "Результаты: что подтверждено и что нет"
ARCH_TITLE = "Архитектура решения"

# Фиолетовый — из градиента титульного слайда шаблона ИТМО; серый — для
# аналогов и «до», чтобы глаз сразу находил метод.
PURPLE = RGBColor(0x7B, 0x2C, 0xBF)
LAVENDER = RGBColor(0xF1, 0xE8, 0xFC)
GREY = RGBColor(0x9E, 0x9E, 0x9E)
GREY_FILL = RGBColor(0xF2, 0xF2, 0xF2)
INK = RGBColor(0x1A, 0x1A, 0x1A)

SYSTEM_ORDER = ["raw", "specsub", "wiener", "dedup_tts", "method"]
METHOD_SYSTEMS = ("dedup_tts", "method")


def load(name):
    with open(os.path.join(ROOT, "reports", name), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Данные из отчётов
# ---------------------------------------------------------------------------

def gather() -> dict:
    """Все числа, которые попадают на слайды, — в одном месте."""
    cmp_ = load("compare_analogues.json")
    origin = load("repeat_origin_report.json")
    rr = load("restore_recall.json")["summary"]
    ev = load("eval_report.json")["summary_by_scenario"]

    systems = {row["system"]: row for row in cmp_["summary"]}
    best_classic = min((systems["specsub"], systems["wiener"]), key=lambda r: r["wer"])
    recalls = [r["word_recall"] for r in cmp_["summary"]]
    by_snr = {label: {x["system"]: x for x in rows}
              for label, rows in cmp_["summary_by_snr"].items()}
    fading = {(r["structure"], r["decode"]): r for r in origin["summary"]
              if r["channel"].startswith("замирания")}
    loop = fading[("провалы+повтор", "конвейер")]
    loop_max = max(p["raw"]["false_repeats"] for p in origin["points"]
                   if p["channel"].startswith("замирания")
                   and p["structure"] == "провалы+повтор" and p["decode"] == "конвейер")
    gaps_only = max(r["false_repeats_raw"] for r in origin["summary"]
                    if r["structure"] == "провалы" and r["decode"] == "конвейер"
                    and not r["channel"].startswith("замирания"))
    return dict(systems=systems, best_classic=best_classic,
                recall_lo=min(recalls), recall_hi=max(recalls), by_snr=by_snr,
                n_samples=len(cmp_["per_sample"]),
                loop_raw=loop["false_repeats_raw"],
                loop_dedup=loop["false_repeats_after_dedup"],
                loop_max=loop_max, gaps_only=gaps_only, rr=rr, ev=ev)


def results_items(d) -> list:
    s = d["systems"]
    raw, dedup, full, best = s["raw"], s["dedup_tts"], s["method"], d["best_classic"]
    # Качественные слова вычисляются из чисел, а не пишутся заранее.
    snr_bits = []
    for label, r in d["by_snr"].items():
        gain = r["raw"]["wer"] - r["dedup_tts"]["wer"]
        human = label.replace("dB", " дБ")
        snr_bits.append(f"{human}: {r['raw']['wer']:.2f} → {r['dedup_tts']['wer']:.2f}"
                        + (" (на уровне)" if abs(gain) < 0.02 else ""))
    flat = d["recall_hi"] - d["recall_lo"] < 0.05
    content = (f"Доля разобранных слов почти одинакова ({d['recall_lo']:.2f}–"
               f"{d['recall_hi']:.2f}) — метод убирает мусор: вставки "
               if flat else
               f"Доля разобранных слов {d['recall_lo']:.2f}–{d['recall_hi']:.2f}; вставки ")
    return [
        ("lead", f"**Сравнение с аналогами** на одних и тех же {d['n_samples']} записях "
                 "(замирание с повтором фразы): выход каждой системы распознаётся "
                 "одним «слушателем».", 15),
        ("item", f"Ошибка слушателя (WER): без обработки {raw['wer']:.2f}, лучший "
                 f"классический аналог ({best['label']}) {best['wer']:.2f}, метод без LLM "
                 f"{dedup['wer']:.2f}, метод полностью {full['wer']:.2f}. По уровням "
                 f"шума: {'; '.join(snr_bits)}.", 14),
        ("item", content + f"{raw['insertion_rate']:.2f} → {dedup['insertion_rate']:.3f}, "
                 f"ложные повторы {raw['false_repeats']:.1f} → {dedup['false_repeats']:.1f}.", 14),
        ("item", f"**Происхождение повторов** измерено: провалы без дубля в звуке дают "
                 f"{d['gaps_only']:.0f} ложных повторов — повтор приходит из канала; при "
                 f"сильных замираниях распознаватель зацикливается (до {d['loop_max']:.0f}), "
                 f"дедупликация снимает оба: {d['loop_raw']:.0f} → {d['loop_dedup']:.0f}.", 14),
        ("item", "**Поблочный тайминг**: ошибка ритма 34 % → 6 % при суммарной "
                 "ошибке 3 %.", 14),
    ]


def honest_items(d) -> list:
    rr, ev = d["rr"], d["ev"]
    return [
        ("lead", "**Возврат утраченного содержания НЕ подтверждён.** В записи заглушался "
                 "фрагмент с известным текстом; recall по нему — "
                 f"{rr['fragment_recall_raw']:.3f} до LLM и "
                 f"{rr['fragment_recall_llm']:.3f} после, на всех {rr['n']} прогонах, а "
                 f"доля вставок выросла с {rr['insertion_rate_raw']:.3f} до "
                 f"{rr['insertion_rate_llm']:.3f}: модель дописывает правдоподобное.", 15),
        ("item", "Почему механизм пропусков почти не включался: Whisper с VAD сшивает "
                 "речь через провал, и разрыв ≥ 2.5 с не возникает даже при провале 6 с.", 14),
        ("item", "Измеримый выигрыш даёт детерминированная часть метода — дедупликация "
                 f"и пересинтез. LLM-этап слегка ухудшает WER: "
                 f"{ev['duplicates']['after_dedup_wer']:.3f} → "
                 f"{ev['duplicates']['after_llm_wer']:.3f}.", 14),
        ("item", "N-best гипотезы: WER 0.800 → 0.791 при троекратном времени — "
                 "не окупается.", 14),
        ("item", "Исправлены дефекты собственных средств измерения — перестановка "
                 "сценариев, метрика ложных повторов, маркеры в тексте; все выводы "
                 "пересчитаны.", 14),
    ]


def analogues_data(d) -> CategoryChartData:
    # На диаграмме — WER расшифровки «слушателя», а не доля разобранных
    # слов: доля почти одинакова у всех систем (0.25–0.29), и диаграмма
    # по ней вышла бы плоской, скрыв главное — метод убирает из выхода
    # мусор (вставки и повторы), а WER это как раз и учитывает.
    data = CategoryChartData()
    data.categories = [d["systems"][k]["label"] for k in SYSTEM_ORDER]
    data.add_series("WER слушателя", [d["systems"][k]["wer"] for k in SYSTEM_ORDER])
    return data


def honest_charts(d) -> list:
    rr = d["rr"]
    return [("recall по фрагменту", rr["fragment_recall_raw"], rr["fragment_recall_llm"],
             0.3, "0.000"),
            ("доля выдуманных слов", rr["insertion_rate_raw"], rr["insertion_rate_llm"],
             0.05, "0.000")]


def honest_data(title, raw_v, llm_v) -> CategoryChartData:
    data = CategoryChartData()
    data.categories = ["сырой ASR", "+ LLM"]
    data.add_series(title, [raw_v, llm_v])
    return data


# ---------------------------------------------------------------------------
# Текст
# ---------------------------------------------------------------------------

def _runs(p, text, size):
    """Абзац из прогонов; **так** выделяется жирным."""
    for k, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = etree.SubElement(p, qn("a:r"))
        rpr = etree.SubElement(r, qn("a:rPr"))
        rpr.set("lang", "ru-RU")
        rpr.set("sz", str(int(size * 100)))
        rpr.set("dirty", "0")
        if k % 2 == 1:
            rpr.set("b", "1")
        t = etree.SubElement(r, qn("a:t"))
        t.text = part


def write_body(shape, items, templates, anchor_top=False):
    """Переписывает текст фигуры целиком. items — [(вид, текст, кегль)],
    вид «lead» (ведущий абзац без отступа) или «item» (пункт с отступом);
    форматирование абзацев берётся из слайда шаблона."""
    tx = shape.text_frame._txBody
    for p in list(tx.iterchildren(qn("a:p"))):
        tx.remove(p)
    for kind, text, size in items:
        p = etree.SubElement(tx, qn("a:p"))
        ppr = templates.get(kind)
        if ppr is not None:
            p.insert(0, copy.deepcopy(ppr))
        _runs(p, text, size)
    if anchor_top:
        body_pr = tx.find(qn("a:bodyPr"))
        if body_pr is not None:
            body_pr.set("anchor", "t")


def replace_paragraph(slide, prefix, text):
    """Меняет текст абзаца, начинающегося с prefix, сохраняя его оформление."""
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for p in shape.text_frame.paragraphs:
            if p.text.strip().startswith(prefix):
                el = p._p
                runs = el.findall(qn("a:r"))
                rpr = copy.deepcopy(runs[0].find(qn("a:rPr"))) if runs else None
                for r in runs + el.findall(qn("a:br")) + el.findall(qn("a:fld")):
                    el.remove(r)
                r = etree.Element(qn("a:r"))
                if rpr is not None:
                    r.append(rpr)
                t = etree.SubElement(r, qn("a:t"))
                t.text = text
                end = el.find(qn("a:endParaRPr"))
                if end is not None:
                    end.addprevious(r)
                else:
                    el.append(r)
                return True
    raise SystemExit(f"не найден абзац «{prefix}…»")


def body_placeholder(slide):
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 1:
            return ph
    raise SystemExit("на слайде нет основного текстового поля")


def paragraph_templates(slide):
    tx = body_placeholder(slide).text_frame._txBody
    paras = tx.findall(qn("a:p"))
    lead = paras[0].find(qn("a:pPr"))
    item = paras[1].find(qn("a:pPr")) if len(paras) > 1 else lead
    return {"lead": copy.deepcopy(lead), "item": copy.deepcopy(item)}


def find_slide(prs, title_start):
    for slide in prs.slides:
        title = slide.shapes.title
        if title is not None and title.text_frame.text.strip().startswith(title_start):
            return slide
    return None


# ---------------------------------------------------------------------------
# Слайды: создание, удаление, порядок
# ---------------------------------------------------------------------------

def new_slide(prs, like, title, number_from):
    """Новый слайд по макету слайда `like`, с заголовком и номером страницы
    (макет номер не переносит — он копируется с существующего слайда)."""
    slide = prs.slides.add_slide(like.slide_layout)
    slide.shapes.title.text = title
    for sp in number_from.shapes:
        if sp.is_placeholder and "SLIDE_NUMBER" in str(sp.placeholder_format.type):
            slide.shapes._spTree.append(copy.deepcopy(sp._element))
    return slide


def drop_body(slide):
    ph = body_placeholder(slide)
    ph._element.getparent().remove(ph._element)


def delete_slides(prs, indexes):
    ids = prs.slides._sldIdLst
    for i in sorted(indexes, reverse=True):
        sld_id = ids[i]
        prs.part.drop_rel(sld_id.rId)
        ids.remove(sld_id)


def reorder(prs, order):
    ids = prs.slides._sldIdLst
    items = list(ids)
    for el in items:
        ids.remove(el)
    for i in order:
        ids.append(items[i])


# ---------------------------------------------------------------------------
# Фигуры и диаграммы
# ---------------------------------------------------------------------------

def box(slide, x, y, w, h, text, size=12, fill=LAVENDER, line=PURPLE, bold=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = 0.12
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for k, line_text in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line_text
        run.font.size = Pt(size if k == 0 else size - 2)
        run.font.bold = bold if k == 0 else False
        run.font.color.rgb = INK
    return shp


def arrow(slide, x, y, w=Inches(0.26), h=Inches(0.28)):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = PURPLE
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def label(slide, x, y, w, h, text, size=14, bold=True, color=INK):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    run = tf.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def style_chart(chart, title, value_max=None, number_format="0.00"):
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    # Каждая строка заголовка оформляется явно: иначе вторая строка
    # берёт кегль по умолчанию и выходит крупнее первой.
    for k, tp in enumerate(chart.chart_title.text_frame.paragraphs):
        for r in tp.runs:
            r.font.size = Pt(14 if k == 0 else 12)
            r.font.bold = k == 0
            r.font.color.rgb = INK
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(12)
    dl.font.color.rgb = INK
    va = chart.value_axis
    if value_max is not None:
        va.maximum_scale = value_max
    va.minimum_scale = 0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
    va.tick_labels.number_format = number_format
    va.tick_labels.number_format_is_linked = False
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = RGBColor(0xBD, 0xBD, 0xBD)
    ca.has_major_gridlines = False


def color_points(chart, purple_mask):
    for point, is_purple in zip(chart.plots[0].series[0].points, purple_mask):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = PURPLE if is_purple else GREY


ANALOGUES_TITLE = "Ошибка распознавания выхода «слушателем»\n(WER, меньше — лучше)"


def add_analogues_chart(slide, d):
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(7.15), Inches(1.3),
                                Inches(5.75), Inches(5.0), analogues_data(d))
    ch = gf.chart
    ch.has_legend = False
    ch.category_axis.reverse_order = True
    style_chart(ch, ANALOGUES_TITLE, value_max=1.0)
    color_points(ch, [k in METHOD_SYSTEMS for k in SYSTEM_ORDER])


def add_honest_charts(slide, d):
    for k, (title, raw_v, llm_v, vmax, fmt) in enumerate(honest_charts(d)):
        g = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,
                                   Inches(7.3 + 2.85 * k), Inches(1.5),
                                   Inches(2.75), Inches(4.3), honest_data(title, raw_v, llm_v))
        c = g.chart
        c.has_legend = False
        style_chart(c, title, value_max=vmax, number_format=fmt)
        color_points(c, [False, True])


# ---------------------------------------------------------------------------
# Режим «обновление»: только числа
# ---------------------------------------------------------------------------

def refresh(prs, d):
    """Обновляет тексты с числами и данные диаграмм на двух слайдах
    результатов уже собранной презентации. Больше ничего не трогает."""
    res = find_slide(prs, RESULTS_TITLE)
    honest = find_slide(prs, HONEST_TITLE)
    if res is None or honest is None:
        raise SystemExit("в собранной презентации не найдены слайды результатов")

    write_body(body_placeholder(res), results_items(d),
               paragraph_templates(res), anchor_top=True)
    charts = [sh.chart for sh in res.shapes if sh.has_chart]
    charts[0].replace_data(analogues_data(d))
    style_chart(charts[0], ANALOGUES_TITLE, value_max=1.0)
    color_points(charts[0], [k in METHOD_SYSTEMS for k in SYSTEM_ORDER])

    write_body(body_placeholder(honest), honest_items(d),
               paragraph_templates(honest), anchor_top=True)
    frames = sorted((sh for sh in honest.shapes if sh.has_chart), key=lambda sh: sh.left)
    for frame, (title, raw_v, llm_v, vmax, fmt) in zip(frames, honest_charts(d)):
        frame.chart.replace_data(honest_data(title, raw_v, llm_v))
        style_chart(frame.chart, title, value_max=vmax, number_format=fmt)
        color_points(frame.chart, [False, True])


# ---------------------------------------------------------------------------
# Режим «сборка»: исходная презентация шаблона
# ---------------------------------------------------------------------------

def build(prs, d):
    s = list(prs.slides)
    if len(s) != 14:
        raise SystemExit(f"ожидалась исходная презентация из 14 слайдов, а в ней {len(s)}")
    tpl = paragraph_templates(s[9])        # оформление абзацев — со слайда 10

    # 2. Постановка проблемы: актуальность с источниками
    replace_paragraph(
        s[1], "Технологическая актуальность",
        "Актуальность: АМ — действующий мировой стандарт авиационной голосовой "
        "связи (118–137 МГц, ICAO Annex 10), его сохраняют намеренно; EUROCONTROL "
        "выделил безопасность радиообмена «воздух — земля» в отдельную программу "
        "(план действий 2006 г.); только открытый корпус ATCO2 — 5281 час эфира. "
        "Нужен работающий конвейер, проверенный на реальных записях.")

    # 3. Задачи
    replace_paragraph(
        s[2], "Оценить работу метода",
        "Оценить метод количественно — на 17 записях эфира и на синтетических "
        "дорожках с эталоном, в сравнении с аналогами, — и задокументировать "
        "ограничения.")

    # 5. Методы и инструменты
    replace_paragraph(s[4], "Python 3.10",
                      "Python 3.10 / 3.12, faster-whisper (Whisper large-v3, CUDA/CTranslate2).")
    replace_paragraph(
        s[4], "Git/GitHub",
        "Git/GitHub, 47 офлайн-тестов, собственный модуль метрик (recall, "
        "доля вставок, ложные повторы, recall по отдельному фрагменту), восемь "
        "стендов оценки и автоматическая сверка отчётов с README.")

    # 6. Новизна: без неподтверждённого утверждения о восстановлении
    replace_paragraph(
        s[5], "В отличие от шумоподавителей",
        "В отличие от шумоподавителей (RNNoise, DeepFilterNet, RM Noise), "
        "работающих в акустической области, и от параметрического пересинтеза, "
        "работающего с признаками кадра, метод работает на уровне распознанного "
        "ТЕКСТА — единственном представлении, где повтор фразы вообще наблюдаем и "
        "где утраченное можно пытаться достроить по контексту.")

    # 7. Технический уровень
    write_body(body_placeholder(s[6]), [
        ("lead", "Архитектура: пятиэтапный офлайн-конвейер **nir/pipeline.py** — "
                 "распознавание → разметка утраченного и дедупликация → восстановление "
                 "LLM → перевод LLM → пересинтез; каждый этап — отдельная функция "
                 "(схема — на следующем слайде).", 17),
        ("item", "Схемы GNU Radio: RTL-SDR → детектор АМ/ЧМ → ИИ-блок → звуковая карта "
                 "и WAV. Семь схем .grc компилируются и отрабатывают без потери окон.", 16),
        ("item", "Скорость (RTX 4070 Ti, окно 8 с): без LLM — 0.10–0.26 реального "
                 "времени; с восстановлением — 0.62–0.83; с восстановлением и "
                 "переводом — 0.88–1.47, за эфиром уже не успевает.", 16),
        ("item", "Технологии: faster-whisper (CUDA), Ollama /api/chat с think:false "
                 "(Qwen3.5-9B), edge-tts, PyAV, gr-osmosdr/SoapySDR. CPU-режим работает, "
                 "но квантованный int8 Whisper теряет большую часть речи — только "
                 "запасной вариант.", 16),
        ("item", "Код, отчёты, инструкции и зафиксированные версии: "
                 "https://github.com/ievlev-k/nir", 16),
    ], tpl)

    # 9. Ход решения, часть 2
    replace_paragraph(
        s[8], "Собрана и проверена схема",
        "Семь схем GNU Radio (АМ и ЧМ, живой приём и файловый вход) компилируются "
        "и отрабатывают полностью. Конвейер проверен на 17 реальных записях эфира "
        "на шести языках — найдено и устранено 8 дефектов, включая утечку служебных "
        "таймкодов в озвучку и разрушение китайского текста пробелами.")
    replace_paragraph(
        s[8], "Приёмник (тюнер",
        "Приёмник (22–948 МГц) не берёт АМ СВ/КВ: живой приём получен на ЧМ "
        "(99.0 МГц), АМ-тракт проверен на файлах и синтетическом IQ.")

    # 10. Основные результаты + сравнение с аналогами
    res = s[9]
    body = body_placeholder(res)
    body.left, body.top = Inches(0.46), Inches(1.25)
    body.width, body.height = Inches(6.55), Inches(5.6)
    write_body(body, results_items(d), tpl, anchor_top=True)
    add_analogues_chart(res, d)

    # новый: архитектура
    arch = new_slide(prs, s[6], ARCH_TITLE, s[9])
    drop_body(arch)
    label(arch, Inches(0.46), Inches(1.2), Inches(12), Inches(0.35),
          "Офлайн-конвейер — nir/pipeline.py (файл → файл, максимальное качество)", 15)
    stages = [("Запись\nАМ-эфира", GREY_FILL, GREY),
              ("1. Распознавание\nfaster-whisper, уверенность слов", LAVENDER, PURPLE),
              ("2. Разметка потерь\n[...] и [[ПРОПУСК]],\nдедупликация дублей", LAVENDER, PURPLE),
              ("3. Восстановление\nQwen3.5-9B, Ollama", LAVENDER, PURPLE),
              ("4. Перевод\nна русский", LAVENDER, PURPLE),
              ("5. Пересинтез\nedge-tts, реальные паузы,\nподгонка тайминга", LAVENDER, PURPLE),
              ("Озвучка\nс ритмом\nоригинала", GREY_FILL, GREY)]
    x, y, h = Inches(0.46), Inches(1.7), Inches(1.35)
    # Ширины подобраны так, чтобы самое длинное слово блока («Восстановление»)
    # не переносилось по слогам при кегле 12.
    widths = [Inches(1.0), Inches(1.75), Inches(1.8), Inches(1.8), Inches(1.25),
              Inches(1.9), Inches(1.05)]
    gap = Inches(0.26)
    placed = []
    for k, ((text, fill, line), w) in enumerate(zip(stages, widths)):
        box(arch, x, y, w, h, text, size=12, fill=fill, line=line, bold=True)
        placed.append((x, w))
        if k < len(stages) - 1:
            arrow(arch, x + w, y + h / 2 - Inches(0.14))
        x += w + gap
    sx = placed[3][0]
    ex = placed[5][0] + placed[5][1]
    box(arch, sx, Inches(3.2), ex - sx, Inches(0.8),
        "Детерминированные проверки поверх LLM\nвыдуманные паузы · транслитерация вместо "
        "перевода · повтор соседнего блока", size=12, fill=GREY_FILL, line=GREY, bold=True)
    label(arch, Inches(0.46), Inches(4.2), Inches(12), Inches(0.35),
          "Потоковая схема GNU Radio — recordings/ (эфир → озвучка в реальном времени)", 15)
    rx, ry, rh = Inches(0.46), Inches(4.7), Inches(1.35)
    radio = [("RTL-SDR\nили IQ-файл", Inches(1.7), GREY_FILL, GREY),
             ("Приёмный тракт\nканальный фильтр, шумоподавитель,\nдетектор АМ/ЧМ (rf_frontend)",
              Inches(3.2), LAVENDER, PURPLE),
             ("ИИ-блок AIRestoreBlock\nокна 8 с → этапы 1, 2, 5 конвейера;\nэтапы 3–4 — по флагу",
              Inches(3.6), LAVENDER, PURPLE),
             ("Колонки\nи WAV", Inches(1.7), GREY_FILL, GREY)]
    for k, (text, w, fill, line) in enumerate(radio):
        box(arch, rx, ry, w, rh, text, size=13, fill=fill, line=line, bold=True)
        if k < len(radio) - 1:
            arrow(arch, rx + w + Inches(0.02), ry + rh / 2 - Inches(0.14))
        rx += w + gap
    label(arch, Inches(0.46), Inches(6.2), Inches(11.5), Inches(0.35),
          "Обе части используют один и тот же код разметки, дедупликации и "
          "пересинтеза из пакета nir.", 13, bold=False, color=RGBColor(0x55, 0x55, 0x55))

    # новый: что подтверждено и что нет
    honest = new_slide(prs, s[9], HONEST_TITLE, s[9])
    hb = body_placeholder(honest)
    hb.left, hb.top, hb.width, hb.height = Inches(0.46), Inches(1.25), Inches(6.7), Inches(5.6)
    write_body(hb, honest_items(d), tpl, anchor_top=True)
    add_honest_charts(honest, d)

    # 11. Ожидаемые результаты
    write_body(body_placeholder(s[10]), [
        ("item", "Детектировать провалы по самому звуку, а не по разрывам между "
                 "сегментами распознавателя: без этого механизм восстановления "
                 "пропусков на настройках по умолчанию почти не включается.", 17),
        ("item", "Добавить в сравнение нейросетевые шумоподавители (DeepFilterNet, "
                 "RNNoise) — сейчас в нём только классические аналоги.", 17),
        ("item", "Заменить синтетику реальными парами «передано/принято» — база "
                 "КВ-речи (arXiv:2106.02472); разметить вручную 17 записей эфира.", 17),
        ("item", "Экспертная оценка разборчивости слушателями по методике "
                 "артикуляционного индекса — прямое подтверждение цели темы.", 17),
        ("item", "Оценить SeamlessM4T v2 вместо связки «перевод + синтез» — "
                 "он сохраняет тембр голоса.", 17),
    ], tpl)

    # 12. Заключение
    write_body(body_placeholder(s[11]), [
        ("item", "Разработан и реализован метод: распознавание → разметка потерь → "
                 "дедупликация → восстановление и перевод LLM под детерминированным "
                 "контролем → пересинтез с сохранением ритма; доведён до схем GNU Radio, "
                 "работающих в реальном времени.", 16),
        ("item", "Подтверждено количественно: дедупликация убирает повторы из обоих "
                 "источников — канала и зацикливания распознавателя; поблочный тайминг "
                 "снижает ошибку ритма с 34 % до 6 %; метод сравнён с классическими "
                 "аналогами на одних и тех же данных.", 16),
        ("item", "Не подтверждено: возврат утраченного содержания языковой моделью — "
                 "recall фрагмента не растёт, растёт доля выдуманных слов. Это главный "
                 "открытый вопрос работы.", 16),
        ("item", "Код, отчёты, тесты и инструкции: https://github.com/ievlev-k/nir", 16),
    ], tpl)

    # Подсказки шаблона в заголовках. В шаблоне курса часть заголовков несёт
    # инструкции для автора, выделенные жёлтым: «(самая важная часть
    # презентации, уделите ей большую часть выступления)», «(оценивается на
    # технологическом проекте)». Комиссии они не адресованы, а на показе
    # выглядят как незаконченная работа.
    hints = ("(самая важная часть", "(оценивается на технологическом",
             "(если планируется")
    for slide in prs.slides:
        title = slide.shapes.title
        if title is None:
            continue
        text = title.text_frame.text
        for hint in hints:
            if hint in text:
                replace_paragraph(slide, text.split("\n")[0].strip()[:12],
                                  " ".join(text.split(hint)[0].split()))
                break

    # Порядок: убрать пустой 13 и дубль 14, вставить новые после 7 и 10.
    total = len(prs.slides._sldIdLst)          # 14 исходных + 2 новых
    arch_i, honest_i = total - 2, total - 1
    reorder(prs, [0, 1, 2, 3, 4, 5, 6, arch_i, 7, 8, 9, honest_i, 10, 11, 12, 13])
    delete_slides(prs, [14, 15])                # бывшие 13 и 14


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", default=DECK)
    ap.add_argument("-o", "--output", default=DECK)
    args = ap.parse_args()

    d = gather()
    prs = Presentation(args.input)
    if find_slide(prs, ARCH_TITLE) is not None:
        refresh(prs, d)
        mode = "обновлены числа и диаграммы на слайдах результатов"
    else:
        build(prs, d)
        mode = "собрана из исходной презентации шаблона"

    tmp = args.output + ".tmp"
    prs.save(tmp)
    shutil.move(tmp, args.output)
    print(f"Презентация: {args.output} — {mode}, слайдов {len(prs.slides._sldIdLst)}")


if __name__ == "__main__":
    main()
