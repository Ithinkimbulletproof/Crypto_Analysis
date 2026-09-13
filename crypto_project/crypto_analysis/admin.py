"""Админка — только для ручной инспекции двух базовых таблиц.

Таблицы проекта большие (IndicatorData — десятки миллионов строк), поэтому
здесь нет ни `list_filter` по строковым колонкам (Django выполняет по ним
`SELECT DISTINCT` при КАЖДОМ открытии страницы), ни подсчёта полного
количества строк (`show_full_result_count = False`), а поиск сделан точным
(`=cryptocurrency` → `iexact` вместо `ILIKE '%...%'`) — иначе одно открытие
страницы даёт несколько seq scan на базе, в которую пишут коллекторы.
"""

from django.contrib import admin

from .models import (
    IndicatorData,
    MarketData,
)


@admin.register(MarketData)
class MarketDataAdmin(admin.ModelAdmin):
    list_display = ("cryptocurrency", "date", "open_price", "close_price", "volume")
    search_fields = ("=cryptocurrency",)
    show_full_result_count = False
    list_per_page = 50


@admin.register(IndicatorData)
class IndicatorDataAdmin(admin.ModelAdmin):
    list_display = ("cryptocurrency", "indicator_name", "date", "value")
    search_fields = ("=cryptocurrency", "=indicator_name")
    show_full_result_count = False
    list_per_page = 50
