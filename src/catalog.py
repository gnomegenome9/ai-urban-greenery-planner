import random

# Базовые нормативные отступы в метрах (743-ПП, табл. 3.6.1 / МГСН 1.01-99 / СП 42.13330)
NORMATIVE_OFFSETS = {
    "building_wide_tree": 10.0,    # Ширококронные деревья (липа, клен, дуб, каштан) от окон
    "building_compact_tree": 5.0,  # Компактные деревья (рябина, боярышник, туя) от стен
    "building_school_tree": 10.0,  # От стен школ и детских садов
    "building_shrub": 1.5,         # Кустарники от наружных стен
    "road_tree": 2.0,              # Деревья от края проезжей части / бортового камня
    "road_shrub": 1.0,             # Кустарники от края проезжей части
    "sidewalk_tree": 0.7,          # Деревья от края тротуара и садовой дорожки
    "sidewalk_shrub": 0.5,         # Кустарники от края тротуара и садовой дорожки
    "light_pole_tree": 4.0,        # Деревья от мачт и опор освещения
    "utilities_gas_sewer": 1.5,    # Газопровод и канализация (до дерева)
    "utilities_heat_water": 2.0,   # Теплосеть, водопровод, дренаж (до дерева)
    "utilities_cable": 2.0,        # Силовой кабель и кабель связи (до дерева; до кустарника 0.7 м)
}

PROHIBITED_SPECIES = [
    "Тополь (женские экземпляры)",
    "Борщевик Сосновского и карантинные виды",
]

PLANT_CATALOG = {
    "large_tree": {
        "title": "Деревья 1-й величины ширококронные (магистрали, аллеи, скверы)",
        "dxf_layer": "TREES",
        "type": "tree",
        "crown_radius": 2.5,
        "min_dist_between": 5.5,       # 5.0–6.0 м (табл. 3.6.2, однорядная посадка)
        "building_offset": 10.0,       # Прим. 3 к табл. 3.6.1
        "road_offset": 2.0,
        "gost_spec": "Саженцы лиственных пород с комом (ГОСТ 24909-81, 743-ПП п. 3.4)",
        "species": [
            "Липа мелколистная (Tilia cordata)",
            "Клен остролистный (Acer platanoides)",
            "Дуб черешчатый (Quercus robur)",
            "Каштан конский (Aesculus hippocastanum)",
        ],
    },
    "small_tree": {
        "title": "Деревья 2–3-й величины компактные (дворы, микрорайоны)",
        "dxf_layer": "TREES",
        "type": "tree",
        "crown_radius": 1.8,
        "min_dist_between": 3.5,       # От 3.0 м в жилых микрорайонах (табл. 3.7.2)
        "building_offset": 5.0,        # Табл. 3.6.1
        "road_offset": 2.0,
        "gost_spec": "Саженцы 2–3 группы с комом (ГОСТ 24909-81 / хвойные ГОСТ 25769-83)",
        "species": [
            "Рябина обыкновенная (Sorbus aucuparia)",
            "Клен татарский (Acer tataricum)",
            "Боярышник штамбовый (Crataegus)",
            "Яблоня декоративная (Malus baccata)",
            "Туя западная (Thuja occidentalis)",
        ],
    },
    "shrub": {
        "title": "Кустарники (живые изгороди, прифасадные и буферные группы)",
        "dxf_layer": "SHRUBS",
        "type": "shrub",
        "crown_radius": 0.75,
        "min_dist_between": 1.0,       # 0.5–1.0 м для высоких кустарников (табл. 3.6.2)
        "building_offset": 1.5,
        "road_offset": 1.0,
        "gost_spec": "Саженцы кустарников 1–2 группы (ГОСТ 26869-86)",
        "species": [
            "Сирень обыкновенная (Syringa vulgaris)",
            "Кизильник блестящий (Cotoneaster lucidus)",
            "Спирея японская (Spiraea japonica)",
            "Пузыреплодник калинолистный (Physocarpus opulifolius)",
        ],
    },
    "flowerbed": {
        "title": "Цветники (клумбы, рабатки, миксбордеры)",
        "dxf_layer": "FLOWERS",
        "type": "flowerbed",
        "seedlings_per_m2": {
            "perennial_medium": 4,     # Среднерослые многолетники: 3–4 шт./м² (п. 3.9.11)
            "perennial_low": 10,       # Невысокие многолетники: 6–12 шт./м²
            "annual": 50,              # Однолетники (летники): в среднем 50 шт./м²
        },
        "default_density_m2": 12,
        "gost_spec": "Рассада цветочная по приложению 3 к 743-ПП (почва 25–40 см)",
        "species": [
            "Многолетники (хоста, астильба, лилейник, шалфей)",
            "Летники городские (тагетес, цинния, бегония, календула)",
        ],
    },
    "grass": {
        "title": "Газон городской (обыкновенный / мавританский)",
        "dxf_layer": "GRASS",
        "type": "grass",
        "seeding_rate_g_m2": 40.0,     # Норма высева 40 г/м² (п. 3.8.10)
        "gost_spec": "Травосмесь (овсяница красная, мятлик луговой), слой грунта 20 см (п. 3.8.2)",
        "species": [
            "Овсяница красная + Мятлик луговой (стандартный городской газон)",
            "Разнотравно-мавританский газон (клевер белый, ромашка, тысячелистник + злаки)",
        ],
    },
}


def pick_species(category: str) -> str:
    return random.choice(PLANT_CATALOG[category]["species"])


def estimate_flower_seedlings(area_m2: float, mode: str = "default") -> int:
    """Рассчитывает количество рассады по нормам п. 3.9.11 743-ПП."""
    fb = PLANT_CATALOG["flowerbed"]
    rate = fb["seedlings_per_m2"].get(mode, fb["default_density_m2"])
    return int(round(area_m2 * rate))
