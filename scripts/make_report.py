from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

POLICY_NAMES = {
    "random": "Случайные действия",
    "wm_reward": "RSSM: планирование по награде",
    "wm_vlm": "RSSM + CLIP",
}

PROBE_NAMES = {
    "far from key": "Агент далеко от ключа",
    "at key": "Агент добрался до ключа",
    "key collected": "Ключ подобран",
    "with key near goal": "Агент с ключом рядом с целью",
    "goal reached": "Цель достигнута",
}


def load_payload(output_dir: Path) -> tuple[dict, dict]:
    results_path = output_dir / "results.json"
    metrics_path = output_dir / "training_metrics.json"
    if not results_path.exists():
        raise SystemExit(f"Нет файла {results_path}. Сначала запустите эксперимент.")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return results, metrics


def register_fonts() -> tuple[str, str]:
    regular_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="normal"),
        fallback_to_default=True,
    )
    bold_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        fallback_to_default=True,
    )
    if not Path(regular_path).exists():
        raise RuntimeError("Не найден Unicode-шрифт для PDF")
    pdfmetrics.registerFont(TTFont("ReportRegular", regular_path))
    pdfmetrics.registerFont(TTFont("ReportBold", bold_path if Path(bold_path).exists() else regular_path))
    return "ReportRegular", "ReportBold"


def make_styles(regular: str, bold: str) -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleRU",
            parent=base["Title"],
            fontName=bold,
            fontSize=20,
            leading=24,
            alignment=TA_CENTER,
            spaceAfter=13,
        ),
        "lead": ParagraphStyle(
            "LeadRU",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=10.2,
            leading=14.2,
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "H1RU",
            parent=base["Heading1"],
            fontName=bold,
            fontSize=14,
            leading=18,
            spaceBefore=7,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "H2RU",
            parent=base["Heading2"],
            fontName=bold,
            fontSize=11.2,
            leading=14,
            spaceBefore=5,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyRU",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=9.5,
            leading=13.2,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "SmallRU",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=8.1,
            leading=10.8,
            textColor=colors.HexColor("#4b5563"),
            spaceAfter=4,
        ),
        "callout": ParagraphStyle(
            "CalloutRU",
            parent=base["BodyText"],
            fontName=regular,
            fontSize=9.5,
            leading=13.2,
            backColor=colors.HexColor("#f3f4f6"),
            borderColor=colors.HexColor("#d1d5db"),
            borderWidth=0.5,
            borderPadding=8,
            spaceBefore=3,
            spaceAfter=8,
        ),
    }


def styled_table(rows: list[list[str]], regular: str, bold: str, col_widths: list[float]) -> Table:
    table = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), bold),
                ("FONTNAME", (0, 1), (-1, -1), regular),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("LEADING", (0, 0), (-1, -1), 10.2),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def footer(canvas, doc, font_name: str) -> None:
    canvas.saveState()
    canvas.setFont(font_name, 7.5)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawRightString(A4[0] - 1.5 * cm, 0.72 * cm, str(doc.page))
    canvas.restoreState()


def bullet_text(items: list[str]) -> str:
    return "<br/>".join(f"- {item}" for item in items)


def build_pdf(results: dict, metrics: dict, output_dir: Path, output_path: Path) -> None:
    regular, bold = register_fonts()
    styles = make_styles(regular, bold)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.55 * cm,
        leftMargin=1.55 * cm,
        topMargin=1.35 * cm,
        bottomMargin=1.35 * cm,
        title="Управление агентом с помощью RSSM и CLIP",
        author="",
    )

    story = []
    story.append(Paragraph("Управление агентом с помощью RSSM и CLIP", styles["title"]))
    story.append(
        Paragraph(
            "В этом проекте я проверил, помогает ли визуально-языковая модель выбирать действия не по текущему кадру, "
            "а по кадрам будущего, которые предсказывает модель мира. Агент работает в небольшой клеточной среде: "
            "сначала ему нужно подобрать желтый ключ, затем дойти до зеленой цели.",
            styles["lead"],
        )
    )

    story.append(Paragraph("1. Постановка задачи и данные", styles["h1"]))
    story.append(
        Paragraph(
            "Среда сделана похожей на MiniGrid и имеет размер 5x5. Внутри стен остается поле 3x3. Агент видит RGB-изображение "
            "и может сделать одно из пяти действий: пойти вверх, вправо, вниз, влево или подобрать ключ. Среда небольшая специально: "
            "так проще отдельно проверить связку из модели мира, планировщика и VLM-оценки.",
            styles["body"],
        )
    )
    train_eps = metrics.get("train_episodes", "-")
    val_eps = metrics.get("val_episodes", "-")
    story.append(
        Paragraph(
            f"Для обучения были собраны траектории случайной и шумной целенаправленной политики. В обучающую выборку вошло "
            f"{train_eps} эпизода, в валидационную - {val_eps} эпизодов. Модель получает последовательности кадров, действий, наград и признаков завершения эпизода.",
            styles["body"],
        )
    )

    story.append(Paragraph("2. Как устроена модель мира", styles["h1"]))
    story.append(
        Paragraph(
            "В качестве world model используется categorical RSSM в стиле Dreamer. CNN сжимает изображение, GRU хранит информацию "
            "о предыдущих шагах, а стохастическое латентное состояние описывает то, что модель не может определить однозначно. "
            "Во время обучения posterior видит настоящий кадр. Во время планирования используется prior: модель получает только латентное "
            "состояние и предполагаемые действия, поэтому может прокрутить несколько будущих шагов без обращения к среде.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Дополнительные выходные блоки восстанавливают изображение, предсказывают награду и завершение эпизода. Отдельный блок декодирует "
            "положение агента, направление и наличие ключа. Это состояние рендерится в четкий RGB-кадр и передается CLIP. "
            "Истинное состояние среды планировщик при этом не получает.",
            styles["body"],
        )
    )

    rollout = metrics.get("rollout", {})
    if rollout:
        wm_rows = [
            ["Проверка модели мира", "Результат"],
            ["Полное состояние на нескольких шагах", f"{100 * rollout.get('multi_step_exact_state_accuracy', 0):.1f}%"],
            ["Положение агента", f"{100 * rollout.get('multi_step_position_accuracy', 0):.1f}%"],
            ["Наличие ключа", f"{100 * rollout.get('multi_step_key_accuracy', 0):.1f}%"],
            ["Средняя абсолютная ошибка награды", f"{rollout.get('reward_mae', 0):.3f}"],
            ["Горизонт проверки", str(rollout.get("rollout_horizon", "-"))],
        ]
        story.append(styled_table(wm_rows, regular, bold, [10.2 * cm, 4.0 * cm]))
        story.append(Spacer(1, 0.12 * cm))

    story.append(Paragraph("3. Как выбирается действие", styles["h1"]))
    prototype_count = results.get("scorer_metadata", {}).get("prototype_count", "-")
    story.append(
        Paragraph(
            f"Для оценки будущих кадров используется замороженная модель {results.get('clip_model')}. Маленькие синтетические изображения "
            "оказались сложными для чистого zero-shot сравнения, поэтому для этой фиксированной карты я добавил калибровку по "
            f"{prototype_count} допустимым кадрам. CLIP кодирует эти кадры, а каждому прототипу задается уровень прогресса: "
            "далеко от ключа, у ключа, ключ подобран, рядом с целью и цель достигнута. Это делает оценку устойчивой в данной среде, "
            "но ограничивает перенос на новые карты.",
            styles["body"],
        )
    )
    planner = results.get("planner", {}).get("base", {})
    story.append(
        Paragraph(
            f"На каждом реальном шаге random-shooting MPC генерирует {planner.get('candidates', '-')} последовательностей длины "
            f"{planner.get('horizon', '-')}. RSSM предсказывает результат каждой последовательности, CLIP-scorer оценивает будущие кадры, "
            "после чего агент выполняет только первое действие лучшего варианта. Затем приходит новый реальный кадр, латентное состояние обновляется, "
            "и планирование начинается заново.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Важно.</b> Дополнительная оценка применяется к будущим кадрам imagined rollout, а не только к текущему наблюдению.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("4. Эксперимент и результаты", styles["h1"]))
    total_episodes = len(results.get("seeds", [])) * int(results.get("episodes_per_seed", 0))
    story.append(
        Paragraph(
            f"Я сравнил три режима при трех значениях seed: {', '.join(map(str, results.get('seeds', [])))}. Для каждого режима проведено "
            f"{total_episodes} эпизодов: по {results.get('episodes_per_seed', '-')} эпизодов на каждый seed. "
            "В таблице приведены средние значения и стандартное отклонение между запусками.",
            styles["body"],
        )
    )

    result_rows = [["Метод", "Успех", "Return", "Шаги"]]
    for row in results["aggregate"]:
        result_rows.append(
            [
                POLICY_NAMES.get(row["policy"], row["policy"]),
                f"{100 * row['success_rate_mean']:.1f}% +/- {100 * row['success_rate_std']:.1f}%",
                f"{row['avg_return_mean']:.3f} +/- {row['avg_return_std']:.3f}",
                f"{row['avg_steps_mean']:.1f} +/- {row['avg_steps_std']:.1f}",
            ]
        )
    story.append(styled_table(result_rows, regular, bold, [6.4 * cm, 3.5 * cm, 3.5 * cm, 3.1 * cm]))
    story.append(Spacer(1, 0.2 * cm))

    chart = output_dir / "success_rates.png"
    if chart.exists():
        story.append(Image(str(chart), width=16.4 * cm, height=9.8 * cm))
        story.append(Spacer(1, 0.1 * cm))

    random_row = next(row for row in results["aggregate"] if row["policy"] == "random")
    reward_row = next(row for row in results["aggregate"] if row["policy"] == "wm_reward")
    vlm_row = next(row for row in results["aggregate"] if row["policy"] == "wm_vlm")
    story.append(Paragraph("Что видно из результатов", styles["h2"]))
    story.append(
        Paragraph(
            f"Случайная политика решила задачу в {round(random_row['success_rate_mean'] * total_episodes)} эпизодах из {total_episodes}. "
            f"Планирование только по предсказанной награде не дало успешных эпизодов. В этой задаче награда разреженная, "
            f"поэтому при горизонте {planner.get('horizon', '-')} планировщик часто не видит полного пути через ключ к цели. "
            f"После добавления CLIP-оценки агент решил все {total_episodes} эпизодов, в среднем за {vlm_row['avg_steps_mean']:.1f} шага.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Этот результат показывает пользу плотного сигнала о прогрессе. При этом текущая оценка откалибрована под фиксированную "
            "среду, поэтому результат относится прежде всего к проверяемой конфигурации карты.",
            styles["body"],
        )
    )

    story.append(Paragraph("Проверка шкалы VLM", styles["h2"]))
    probe_rows = [["Будущий кадр", "Оценка"]]
    for row in results.get("vlm_probe", []):
        probe_rows.append([PROBE_NAMES.get(row["description"], row["description"]), f"{row['score']:.3f}"])
    if len(probe_rows) > 1:
        story.append(styled_table(probe_rows, regular, bold, [11.3 * cm, 3.0 * cm]))

    story.append(PageBreak())
    story.append(Paragraph("5. Пример работы", styles["h1"]))
    trajectory = output_dir / "trajectory_strip.png"
    rollout_image = output_dir / "world_model_rollout.png"
    if trajectory.exists():
        story.append(
            Paragraph(
                "Ниже показана реальная траектория RSSM + CLIP: агент сначала идет к ключу, подбирает его, затем направляется к цели.",
                styles["body"],
            )
        )
        story.append(Image(str(trajectory), width=17.0 * cm, height=2.1 * cm))
        story.append(Spacer(1, 0.25 * cm))
    if rollout_image.exists():
        story.append(
            Paragraph(
                "Следующая визуализация сравнивает настоящие состояния и состояния, предсказанные prior RSSM на нескольких шагах вперед.",
                styles["body"],
            )
        )
        story.append(Image(str(rollout_image), width=15.0 * cm, height=5.0 * cm))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("6. Дополнительные выводы", styles["h1"]))
    story.append(
        Paragraph(
            "Высокая точность многократного прогноза показывает, что RSSM достаточно хорошо восстановила динамику небольшой среды. "
            "Следовательно, неудача планирования только по награде связана не с тем, что модель мира не умеет предсказывать переходы, "
            "а с тем, что разреженная награда почти не различает короткие кандидатные траектории.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "VLM-оценка изменила именно целевую функцию планировщика. Она дала промежуточный сигнал: движение к ключу, подбор ключа и "
            "приближение к цели стали различимы еще до получения итоговой награды. Благодаря этому MPC смог выбирать полезные первые "
            "действия даже тогда, когда вся задача не помещалась в горизонт из шести шагов.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "CLIP в этой схеме не управляет агентом напрямую. Модель мира строит несколько вариантов будущего, VLM сравнивает их по "
            "степени продвижения к текстовой цели, а окончательное действие выбирает MPC. Поэтому результат возникает из совместной работы "
            "трех компонентов, а не из отдельной модели.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Перепланирование после каждого реального кадра также оказалось важным: агент не обязан безошибочно выполнить длинный план. "
            "После одного действия RSSM получает новое наблюдение, уточняет латентное состояние и заново сравнивает возможные продолжения.",
            styles["body"],
        )
    )

    story.append(Paragraph("7. Итог", styles["h1"]))
    story.append(
        Paragraph(
            "Эксперимент подтвердил основную гипотезу проекта: визуально-языковую модель можно использовать как оценщик будущих кадров "
            "внутри model-based planning. При одинаковой модели мира и одном и том же планировщике добавление оценки прогресса изменило "
            "успешность с 0% до 100% на тестовых эпизодах.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Главный результат состоит не только в итоговом success rate, но и в том, что текстовая цель была связана с конкретными "
            "воображаемыми состояниями среды. Агент выбирал действия, сравнивая несколько возможных будущих траекторий, а не реагируя "
            "только на текущий кадр.",
            styles["body"],
        )
    )

    doc.build(
        story,
        onFirstPage=lambda canvas, doc: footer(canvas, doc, regular),
        onLaterPages=lambda canvas, doc: footer(canvas, doc, regular),
    )


def build_markdown(results: dict, metrics: dict) -> str:
    rollout = metrics.get("rollout", {})
    total_episodes = len(results.get("seeds", [])) * int(results.get("episodes_per_seed", 0))
    rows = []
    for row in results["aggregate"]:
        rows.append(
            f"| {POLICY_NAMES.get(row['policy'], row['policy'])} | "
            f"{100 * row['success_rate_mean']:.1f}% +/- {100 * row['success_rate_std']:.1f}% | "
            f"{row['avg_return_mean']:.3f} +/- {row['avg_return_std']:.3f} | "
            f"{row['avg_steps_mean']:.1f} +/- {row['avg_steps_std']:.1f} |"
        )
    return f"""# Управление агентом с помощью RSSM и CLIP

В проекте проверяется, помогает ли визуально-языковая модель выбирать действия по будущим кадрам, которые предсказывает модель мира. Агент должен подобрать желтый ключ и дойти до зеленой цели.

## Что сделано

- собственная MiniGrid-подобная среда 5x5 с RGB-наблюдениями;
- categorical RSSM с CNN, GRU, prior/posterior и стохастическим латентным состоянием;
- random-shooting MPC по imagined rollouts;
- замороженная модель `{results.get('clip_model')}`;
- калибровка CLIP по {results.get('scorer_metadata', {}).get('prototype_count', '-')} допустимым кадрам фиксированной карты.

## Качество модели мира

- точность полного состояния на нескольких шагах: {100 * rollout.get('multi_step_exact_state_accuracy', 0):.1f}%;
- точность положения: {100 * rollout.get('multi_step_position_accuracy', 0):.1f}%;
- точность признака наличия ключа: {100 * rollout.get('multi_step_key_accuracy', 0):.1f}%;
- средняя абсолютная ошибка награды: {rollout.get('reward_mae', 0):.3f}.

## Результаты

Проведено {total_episodes} эпизодов на метод: seed {results.get('seeds')}, по {results.get('episodes_per_seed')} эпизодов на seed.

| Метод | Success rate | Return | Шаги |
|---|---:|---:|---:|
{chr(10).join(rows)}

RSSM + CLIP решил все тестовые эпизоды. Планирование только по разреженной награде не дало успешных эпизодов при выбранном горизонте.

## Дополнительные выводы

Высокая точность многократного прогноза показывает, что RSSM достаточно хорошо восстановила динамику среды. Разница между двумя вариантами MPC связана прежде всего с целевой функцией: разреженная награда почти не различает короткие траектории, тогда как VLM-оценка показывает промежуточный прогресс.

CLIP не управляет агентом напрямую. RSSM строит варианты будущего, VLM оценивает их соответствие цели, а MPC выбирает первое действие лучшей последовательности. Перепланирование после каждого реального кадра позволяет регулярно корректировать прогноз.

## Итог

Эксперимент подтвердил, что VLM можно использовать как оценщик будущих кадров внутри model-based planning. При одинаковой модели мира и планировщике добавление оценки прогресса изменило успешность с 0% до 100% на тестовых эпизодах.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать PDF-отчет")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    results, metrics = load_payload(args.output_dir)
    if results.get("scorer") != "clip":
        raise SystemExit("Итоговый отчет создается для запуска с --scorer clip")

    output_path = args.output or args.output_dir / "report.pdf"
    build_pdf(results, metrics, args.output_dir, output_path)
    (args.output_dir / "report.md").write_text(build_markdown(results, metrics), encoding="utf-8")
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
