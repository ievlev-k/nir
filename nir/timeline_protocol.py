"""Структурированный обмен таймлайном с LLM без потери блоков и таймкодов."""

import json
import re


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Повторяющееся поле JSON")
        result[key] = value
    return result


def identify_blocks(timeline: list) -> list:
    """Добавляет стабильные ID, не меняя исходный таймлайн."""
    result = [dict(item) for item in timeline]
    used = {item["block_id"] for item in result if "block_id" in item}
    if len(used) != sum("block_id" in item for item in result):
        raise ValueError("Повторяющиеся ID исходных блоков")
    for index, item in enumerate(result):
        if "block_id" not in item:
            candidate = f"b{index:04d}"
            while candidate in used:
                candidate += "_"
            item["block_id"] = candidate
            used.add(candidate)
    return result


def protocol_blocks(timeline: list) -> list:
    blocks = []
    for item in identify_blocks(timeline):
        block = {"id": item["block_id"], "type": item["type"]}
        if item["type"] == "speech":
            block["text"] = item["text"]
        else:
            block["duration"] = item["duration"]
        blocks.append(block)
    return blocks


def structured_prompt(timeline: list, instruction: str) -> str:
    return (
        instruction + "\n\n"
        "Ответ — только JSON вида {\"blocks\": [...]}, без Markdown и пояснений. "
        "Сохрани ВСЕ блоки, их id, type и порядок, ровно один выходной блок на входной. "
        "Менять можно только text у speech. Текст speech должен быть непустой строкой "
        "без маркеров пауз/пропусков. Не объединяй и не удаляй блоки. "
        "У pause и lost сохрани duration БЕЗ ИЗМЕНЕНИЙ; lost заполняет отдельный этап. "
        "Не добавляй полей.\nВход:\n" +
        json.dumps({"blocks": protocol_blocks(timeline)}, ensure_ascii=False)
    )


def parse_structured_timeline(raw: str, original: list) -> list:
    """Проверяет покрытие и порядок; метаданные берутся только из оригинала."""
    source = identify_blocks(original)
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(data, dict) or set(data) != {"blocks"}:
        raise ValueError("Ожидался объект blocks")
    blocks = data["blocks"]
    if not isinstance(blocks, list) or len(blocks) != len(source):
        raise ValueError("Число блоков изменилось")
    result = []
    for block, item in zip(blocks, source):
        if not isinstance(block, dict):
            raise ValueError("Блок должен быть объектом")
        expected = {"id", "type", "text" if item["type"] == "speech" else "duration"}
        if set(block) != expected or block["id"] != item["block_id"] \
                or block["type"] != item["type"]:
            raise ValueError("Изменены ID, порядок, тип или поля блока")
        updated = dict(item)
        if item["type"] == "speech":
            text = block["text"]
            if not isinstance(text, str) or not text.strip() \
                    or re.search(r"\[\[?\s*(?:ПАУЗА|ПРОПУСК)\b", text, re.IGNORECASE):
                raise ValueError("Пустой текст или маркер внутри speech")
            updated["text"] = text.strip()
        elif type(block["duration"]) not in (int, float) \
                or block["duration"] != item["duration"]:
            raise ValueError("Длительность паузы или пропуска изменена")
        result.append(updated)
    return result


def timing_targets_by_id(original: list, translated: list):
    """Длительности речевых блоков по ID, включая заполненные пропуски."""
    source = {item["block_id"]: item for item in identify_blocks(original)}
    targets, seen = [], set()
    for item in translated:
        if item["type"] != "speech" or not item["text"].strip():
            continue
        block_id = item.get("block_id")
        if block_id not in source or block_id in seen:
            return None
        seen.add(block_id)
        old = source[block_id]
        if old["type"] == "lost":
            targets.append(old["duration"])
        elif old["type"] == "speech" and "start" in old and "end" in old:
            targets.append(old["end"] - old["start"])
        else:
            return None
    return targets
