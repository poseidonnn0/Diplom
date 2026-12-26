"""Открытые счётчики залов. У Бордо есть метка замера, у Орлеана только время публикации."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import requests

from .storage import Reading

BORDEAUX = "https://datahub.bordeaux-metropole.fr/api/explore/v2.1/catalog/datasets/bor_frequentation_piscine_tr"
ORLEANS = "https://data.orleans-metropole.fr/api/explore/v2.1/catalog/datasets/om-territoire-equipements-mediatheque-sallelecture-frequentationinstantanee"
BORDEAUX_PAGE = "https://datahub.bordeaux-metropole.fr/explore/dataset/bor_frequentation_piscine_tr/"
ORLEANS_PAGE = "https://data.orleans-metropole.fr/explore/assets/om-territoire-equipements-mediatheque-sallelecture-frequentationinstantanee/"
HEADERS = {"User-Agent": "OccupancyStudy/1.0 (academic aggregate counts, no video recording)"}
ROOMS = {
    14: "Grand Parc, основной зал",
    1: "Judaïque, запад",
    8: "Judaïque, восток",
    12: "Galin, бассейны",
    21: "Galin, трибуны",
    24: "Jean Zay, основной зал",
    9: "Tissot, основной зал",
}


@dataclass(frozen=True)
class Channel:
    code: str
    title: str
    url: str
    period: int
    fetch: Callable
    attribution: str
    kind: str = "counter"


def get_json(url):
    response = requests.get(url, headers=HEADERS, timeout=(6, 12))
    response.raise_for_status()
    return response.json()


def stamp(value: str, now: int, max_lag: int) -> int:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Нет часового пояса замера")
    when = int(dt.timestamp())
    if not -60 <= now - when <= max_lag:
        raise ValueError("Время источника вне допустимого интервала")
    return when


def count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Невалидное значение счётчика")
    return value


def bordeaux(now, fetch=get_json):
    data = fetch(BORDEAUX + "/records?limit=30")
    readings = []
    for row in data["results"]:
        zone = count(row["fmizonnum"])
        if zone not in ROOMS:
            continue
        measured = stamp(row["datemiseajour"], now, 20 * 60)
        value, capacity = count(row["fmicourante"]), count(row["fmizonmax"])
        quality = "ok" if value <= capacity else "over_capacity"
        if count(row["entree"]) - count(row["sortie"]) != value:
            quality = "balance_mismatch"
        readings.append(Reading(f"bordeaux-{zone}", ROOMS[zone], measured, value, capacity,
                                "operator_time", quality=quality))
    return readings


def orleans(now, fetch=get_json):
    meta = fetch(ORLEANS)["metas"]["default"]
    posted = stamp(meta["data_processed"], now, 35 * 60)
    data = fetch(ORLEANS + "/exports/json")
    row, = data
    if row["id_equipement"] != "8d3a4dc0-be96-4fb5-89b3-6a72242618a4":
        raise ValueError("Изменился идентификатор читального зала")
    value = count(row["frequentation_instantanee"])
    cap = count(row["frequentation_maximale"])
    return [Reading("orleans-reading", "Gambetta, читальный зал", posted, value, cap,
                    "publication_time", quality="ok" if value <= cap else "over_capacity")]


COUNTERS = [
    Channel("bordeaux", "Спортивные объекты Бордо", BORDEAUX_PAGE, 300, bordeaux,
            "Ville de Bordeaux, Bordeaux Métropole, Licence Ouverte"),
    Channel("orleans", "Медиатека Орлеана", ORLEANS_PAGE, 900, orleans,
            "Orléans Métropole, Licence Ouverte 2.0"),
]
