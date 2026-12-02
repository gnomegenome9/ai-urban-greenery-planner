from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Literal, Optional
import urllib.error
import urllib.request

ZoneType = Literal["streets", "yards", "parks"]


@dataclass
class DesignParams:
    priority_zones: list[ZoneType] = field(default_factory=lambda: ["streets", "yards"])
    street_priority: bool = False
    min_trees: Optional[int] = None
    max_trees: Optional[int] = None
    include_trees: bool = True
    include_shrubs: bool = True
    sparse_trees: bool = False
    sparse_shrubs: bool = False
    include_grass: bool = True
    include_flowers: bool = False
    max_flowerbeds: int = 20
    flowerbed_radius: float = 2.0
    shrub_ratio: float = 0.45
    step: float = 4.0
    min_dist_between_trees: float = 4.0
    network_offset: float = 2.0
    no_tall_trees_near_buildings: bool = True
    no_tall_trees_anywhere: bool = False
    forbidden_elements: list[str] = field(default_factory=list)
    explanation: str = "Стандартный баланс озеленения по нормам 743-ПП и СП 42.13330."


_ZONE_PATTERNS: dict[ZoneType, tuple[str, ...]] = {
    "streets": (
        r"\bулиц\w*",
        r"\bмагистрал\w*",
        r"\bпроезж\w*",
        r"\bдорог\w*",
        r"\bтротуар\w*",
        r"\bалле\w*",
        r"\bвдоль\b",
    ),
    "yards": (
        r"\bдвор\w*",
        r"\bпридомо\w*",
        r"\bфасад\w*",
        r"\bок\w*",
        r"\bподъезд\w*",
        r"\bмикрорайон\w*",
    ),
    "parks": (
        r"\bсквер\w*",
        r"\bпарк\w*",
        r"\bбульвар\w*",
        r"\bрекреац\w*",
        r"\bотдых\w*",
    ),
}

_ELEMENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "trees": (r"\bдерев\w*", r"\bалле\w*", r"\bкрон\w*"),
    "shrubs": (r"\bкустарник\w*", r"\bкуст\w*", r"\bизгород\w*"),
    "grass": (r"\bгазон\w*", r"\bлужайк\w*", r"\bтрав\w*", r"\bполян\w*"),
    "flowers": (r"\bцветник\w*", r"\bклумб[а-яё]*", r"\bцвет[а-яё]*", r"\bрабатк\w*", r"\bрассад\w*"),
}

_FLOAT_FIELDS = {
    "flowerbed_radius",
    "shrub_ratio",
    "step",
    "min_dist_between_trees",
    "network_offset",
}

_INT_FIELDS = {
    "max_flowerbeds",
    "min_trees",
    "max_trees",
}


def _has_any_pattern(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pat, text) for pat in patterns)


def _extract_negated_clauses(text: str) -> list[str]:
    """Выделяет фрагменты с отрицанием ('без ...', 'не ...', 'убрать ...')."""
    clauses: list[str] = []
    for m in re.finditer(
        r"(?:без|не\s+нужн\w*|не\s+надо|не\s+сажат\w*|не\s+размеща\w*|исключа\w*|убра\w*)\s+([^.;,]+)",
        text,
    ):
        clauses.append(m.group(1).strip())
    return clauses


def parse_prompt_rules(prompt: str) -> DesignParams:
    """Детерминированный парсер пожеланий пользователя с поддержкой отрицаний и количеств."""
    raw_prompt = (prompt or "").strip()
    text = re.sub(r"\s+", " ", raw_prompt.lower())
    params = DesignParams()

    if not text:
        return params

    # 1. Приоритетные зоны
    zones: list[ZoneType] = []
    for z_name, pats in _ZONE_PATTERNS.items():
        if _has_any_pattern(text, pats):
            zones.append(z_name)
    if zones:
        params.priority_zones = zones
    params.street_priority = ("streets" in params.priority_zones) and _has_any_pattern(
        text, _ZONE_PATTERNS["streets"]
    )

    # 2. Запреты и отрицания
    neg_clauses = _extract_negated_clauses(text)
    neg_text = " ; ".join(neg_clauses)

    has_no_tall_phrase = bool(re.search(r"\bбез\s+высок\w*\s+дерев\w*", text))
    near_buildings_context = bool(
        re.search(r"\bу\s+ок\w*|\bу\s+фасад\w*|\bвозле\s+дом\w*|\bоколо\s+дом\w*", text)
    )

    if has_no_tall_phrase or near_buildings_context:
        params.no_tall_trees_near_buildings = True
        if has_no_tall_phrase and not near_buildings_context:
            params.no_tall_trees_anywhere = True
            if "tall_trees" not in params.forbidden_elements:
                params.forbidden_elements.append("tall_trees")
        elif has_no_tall_phrase:
            if "tall_trees_near_buildings" not in params.forbidden_elements:
                params.forbidden_elements.append("tall_trees_near_buildings")

    # Полный запрет на деревья — только если нет "без высоких деревьев"
    # и в отрицании встречается именно "без деревьев" / "не нужно деревьев" и т.п.
    explicit_no_trees = bool(
        re.search(
            r"(?:без|не\s+нужн\w*|не\s+надо|не\s+сажат\w*|не\s+размеща\w*|исключа\w*|убра\w*)\s+(?:всяк\w*\s+|люб\w*\s+|никак\w*\s+)?дерев\w*",
            text,
        )
    )
    if explicit_no_trees and not has_no_tall_phrase:
        params.include_trees = False
        params.max_trees = 0
        if "trees" not in params.forbidden_elements:
            params.forbidden_elements.append("trees")

    if _has_any_pattern(neg_text, _ELEMENT_PATTERNS["shrubs"]) or re.search(
        r"\bбез\s+кустарник\w*|\bбез\s+куст\w*", neg_text
    ):
        params.include_shrubs = False
        params.shrub_ratio = 0.0
        if "shrubs" not in params.forbidden_elements:
            params.forbidden_elements.append("shrubs")

    if _has_any_pattern(neg_text, _ELEMENT_PATTERNS["grass"]) or re.search(
        r"\bбез\s+газон\w*", neg_text
    ):
        params.include_grass = False
        if "grass" not in params.forbidden_elements:
            params.forbidden_elements.append("grass")

    if _has_any_pattern(neg_text, _ELEMENT_PATTERNS["flowers"]) or re.search(
        r"\bбез\s+цветник\w*|\bбез\s+клумб\w*", neg_text
    ):
        params.include_flowers = False
        params.max_flowerbeds = 0
        if "flowers" not in params.forbidden_elements:
            params.forbidden_elements.append("flowers")

    # Убираем отрицательные хвосты перед анализом положительного состава
    positive_text = re.sub(
        r"(?:без|не\s+нужн\w*|не\s+надо|не\s+сажат\w*|исключа\w*|убра\w*)\s+[^.;]+",
        " ",
        text,
    )

    # 3. Режим «только ...»
    only_match = re.search(r"\bтолько\s+([^.;]+)", positive_text)
    if only_match:
        only_part = only_match.group(1)
        has_t = _has_any_pattern(only_part, _ELEMENT_PATTERNS["trees"])
        has_s = _has_any_pattern(only_part, _ELEMENT_PATTERNS["shrubs"])
        has_g = _has_any_pattern(only_part, _ELEMENT_PATTERNS["grass"])
        has_f = _has_any_pattern(only_part, _ELEMENT_PATTERNS["flowers"])

        if has_t or has_s or has_g or has_f:
            params.include_trees = has_t and "trees" not in params.forbidden_elements
            params.include_shrubs = has_s and "shrubs" not in params.forbidden_elements
            params.include_grass = has_g and "grass" not in params.forbidden_elements
            params.include_flowers = has_f and "flowers" not in params.forbidden_elements
            if not params.include_trees:
                params.max_trees = 0
            if not params.include_shrubs:
                params.shrub_ratio = 0.0

    # 4. Включение цветников по положительному запросу
    if "flowers" not in params.forbidden_elements and _has_any_pattern(
        positive_text, _ELEMENT_PATTERNS["flowers"]
    ):
        params.include_flowers = True
        if params.max_flowerbeds <= 0:
            params.max_flowerbeds = 20

    # 5. Числовые лимиты по деревьям
    min_m = re.search(r"(?:минимум|от|не\s+менее)\s*(\d+)\s*дерев\w*", text)
    max_m = re.search(r"(?:максимум|до|не\s+более)\s*(\d+)\s*дерев\w*", text)
    exact_m = re.search(r"\b(\d+)\s*(?:[-–]\s*\d+\s*)?дерев\w*", text)

    if min_m:
        params.min_trees = int(min_m.group(1))
    if max_m:
        params.max_trees = int(max_m.group(1))
    elif exact_m and not min_m:
        params.min_trees = int(exact_m.group(1))

    # 6. Количественные модификаторы («больше», «немного / меньше»)
    if params.include_shrubs:
        if re.search(r"(?:немного|мало|поменьше|меньше|чуть)\s+кустарник\w*", text):
            params.sparse_shrubs = True
            params.shrub_ratio = min(params.shrub_ratio, 0.2)
        elif re.search(r"(?:больше|побольше|много|плотн\w*)\s+кустарник\w*", positive_text):
            params.shrub_ratio = max(params.shrub_ratio, 0.65)

    if params.include_flowers:
        if re.search(
            r"(?:больше|побольше|много|ярк\w*)\s+(?:клумб\w*|цветник\w*|цвет\w*)",
            positive_text,
        ):
            params.max_flowerbeds = max(params.max_flowerbeds, 35)
            params.flowerbed_radius = max(params.flowerbed_radius, 2.4)
        elif re.search(r"(?:немного|мало|поменьше)\s+(?:клумб\w*|цветник\w*|цвет\w*)", text):
            params.max_flowerbeds = min(params.max_flowerbeds, 8)

    if params.include_trees and params.min_trees is None:
        if re.search(r"(?:больше|побольше|много|плотн\w*|алле\w*)\s+дерев\w*", positive_text):
            params.sparse_trees = False
            params.shrub_ratio = min(params.shrub_ratio, 0.25)
        elif re.search(r"(?:немного|мало|поменьше|меньше|чуть|редк\w*)\s+дерев\w*", text):
            params.sparse_trees = True
            params.shrub_ratio = max(params.shrub_ratio, 0.75)

    # 7. Понятное пояснение того, как разобран запрос
    notes: list[str] = []
    zone_labels = {"streets": "улицы/дороги", "yards": "дворы/фасады", "parks": "скверы/парки"}
    notes.append("приоритет: " + ", ".join(zone_labels[z] for z in params.priority_zones))

    active_elems: list[str] = []
    if params.include_trees:
        active_elems.append("деревья")
    if params.include_shrubs:
        active_elems.append("кустарники")
    if params.include_grass:
        active_elems.append("газон")
    if params.include_flowers:
        active_elems.append("цветники")
    if active_elems:
        notes.append("элементы: " + ", ".join(active_elems))

    if params.forbidden_elements:
        notes.append("исключено: " + ", ".join(params.forbidden_elements))
    if params.min_trees is not None:
        notes.append(f"деревьев от {params.min_trees}")
    if params.max_trees is not None:
        notes.append(f"деревьев до {params.max_trees}")

    params.explanation = "Сформирован план (" + "; ".join(notes) + ")."
    return params


def _parse_via_ollama(prompt: str) -> Optional[DesignParams]:
    """Опциональный разбор через локальную открытую LLM в Ollama (если задан OLLAMA_MODEL)."""
    model = os.getenv("OLLAMA_MODEL", "").strip()
    if not model:
        return None

    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate").strip()
    system_prompt = (
        "Ты ИИ-архитектор городского озеленения (Москва, нормативы 743-ПП и СП 42.13330). "
        "Преобразуй запрос пользователя в строгий JSON без markdown-разметки и лишнего текста. "
        "Ключи: priority_zones (список из 'streets', 'yards', 'parks'), street_priority (bool), "
        "include_trees (bool), include_shrubs (bool), sparse_trees (bool), sparse_shrubs (bool), "
        "include_grass (bool), include_flowers (bool), min_trees (int|null), max_trees (int|null), "
        "shrub_ratio (float от 0.0 до 1.0: при запросе 'больше деревьев' ставь <= 0.25, "
        "при 'немного деревьев' ставь >= 0.75), max_flowerbeds (int: при запросе клумб/цветников "
        "по умолчанию >= 20, при 'больше клумб' >= 35), flowerbed_radius (float), "
        "no_tall_trees_near_buildings (bool), no_tall_trees_anywhere (bool), "
        "forbidden_elements (list[str], например 'tall_trees_near_buildings', 'tall_trees', 'trees', 'shrubs', 'grass', 'flowers'), "
        "explanation (краткое пояснение принятых решений на русском языке, НЕ повторяй дословно запрос пользователя)."
    )
    payload = json.dumps(
        {
            "model": model,
            "prompt": f"{system_prompt}\n\nЗапрос пользователя: {prompt}",
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body.get("response", "")
        data = json.loads(content)
        if not isinstance(data, dict):
            return None

        base = parse_prompt_rules(prompt)
        for k, v in data.items():
            if not hasattr(base, k) or v is None:
                continue
            if k == "explanation":
                exp_str = str(v).strip()
                if exp_str and exp_str.lower() != prompt.strip().lower():
                    base.explanation = exp_str
                continue
            if k in _FLOAT_FIELDS:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    val = float(v)
                    if k == "shrub_ratio":
                        val = max(0.0, min(1.0, val))
                    elif k in ("flowerbed_radius", "step", "min_dist_between_trees", "network_offset"):
                        val = max(0.1, val)
                    setattr(base, k, val)
                continue
            if k in _INT_FIELDS:
                if isinstance(v, int) and not isinstance(v, bool):
                    setattr(base, k, max(0, v) if k == "max_flowerbeds" else v)
                continue
            setattr(base, k, v)

        # Страховка согласованности параметров с базовыми правилами и нормативами
        if base.no_tall_trees_near_buildings and "tall_trees_near_buildings" not in base.forbidden_elements:
            base.forbidden_elements.append("tall_trees_near_buildings")
        if base.no_tall_trees_anywhere and "tall_trees" not in base.forbidden_elements:
            base.forbidden_elements.append("tall_trees")
        if base.include_flowers and base.max_flowerbeds < 20 and not re.search(
            r"(?:немного|мало|поменьше)\s+(?:клумб\w*|цветник\w*|цвет\w*)",
            prompt.lower(),
        ):
            base.max_flowerbeds = 20
        if not base.include_trees:
            base.max_trees = 0
        if not base.include_shrubs:
            base.shrub_ratio = 0.0
        if not base.no_tall_trees_anywhere and "tall_trees" in base.forbidden_elements:
            base.forbidden_elements = [
                item for item in base.forbidden_elements if item != "tall_trees"
            ]

        text_lower = re.sub(r"\s+", " ", (prompt or "").lower().strip())
        positive_text = re.sub(
            r"(?:без|не\s+нужн\w*|не\s+надо|не\s+сажат\w*|исключа\w*|убра\w*)\s+[^.;]+",
            " ",
            text_lower,
        )

        # Страховка по тексту запроса для цветников/клумб
        if "flowers" not in base.forbidden_elements and _has_any_pattern(
            positive_text, _ELEMENT_PATTERNS["flowers"]
        ):
            base.include_flowers = True
            if base.max_flowerbeds <= 0:
                base.max_flowerbeds = 8 if re.search(
                    r"(?:немного|мало|поменьше)\s+(?:клумб\w*|цветник\w*|цвет\w*)",
                    text_lower,
                ) else 20

        # Страховка для остальных групп озеленения, если они явно упомянуты вне отрицаний
        if "trees" not in base.forbidden_elements and _has_any_pattern(
            positive_text, _ELEMENT_PATTERNS["trees"]
        ):
            base.include_trees = True
            if base.max_trees == 0:
                base.max_trees = None

        if "shrubs" not in base.forbidden_elements and _has_any_pattern(
            positive_text, _ELEMENT_PATTERNS["shrubs"]
        ):
            base.include_shrubs = True
            if base.shrub_ratio <= 0.0:
                base.shrub_ratio = 0.45

        if "grass" not in base.forbidden_elements and _has_any_pattern(
            positive_text, _ELEMENT_PATTERNS["grass"]
        ):
            base.include_grass = True

        # Страховка согласованности параметров с базовыми правилами и нормативами
        if base.no_tall_trees_near_buildings and "tall_trees_near_buildings" not in base.forbidden_elements:
            base.forbidden_elements.append("tall_trees_near_buildings")
        if base.no_tall_trees_anywhere and "tall_trees" not in base.forbidden_elements:
            base.forbidden_elements.append("tall_trees")
        if base.include_flowers and base.max_flowerbeds < 20 and not re.search(
            r"(?:немного|мало|поменьше)\s+(?:клумб\w*|цветник\w*|цвет\w*)",
            text_lower,
        ):
            base.max_flowerbeds = 20
        if not base.include_trees:
            base.max_trees = 0
        if not base.include_shrubs:
            base.shrub_ratio = 0.0
        if not base.no_tall_trees_anywhere and "tall_trees" in base.forbidden_elements:
            base.forbidden_elements = [
                item for item in base.forbidden_elements if item != "tall_trees"
            ]
        return base
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
        return None


def parse_user_prompt(prompt: str) -> DesignParams:
    """Основная точка входа: пробует локальную Ollama (если настроена), иначе правила."""
    llm_params = _parse_via_ollama(prompt)
    if llm_params is not None:
        return llm_params
    return parse_prompt_rules(prompt)
