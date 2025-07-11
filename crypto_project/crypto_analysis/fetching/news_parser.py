import os
import time
import logging
from datetime import datetime, timedelta, timezone
import requests
from django.db import transaction
from django.db.models import Max
from dotenv import load_dotenv
from crypto_analysis.models import NewsArticle

load_dotenv()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

ND_KEY = os.getenv("NEWS_DATA_API_KEY")
BASE_URL = "https://newsdata.io/api/1/latest"

def get_last_published_date():
    last = NewsArticle.objects.aggregate(max_date=Max("published_at"))["max_date"]
    if last:
        logger.info(f"Последняя новость в БД: {last}")
    else:
        logger.info("БД пуста, качаем 5 лет назад")
    return last or (datetime.now(timezone.utc) - timedelta(days=5 * 365))

@transaction.atomic
def save_articles(articles):
    cnt = 0
    for art in articles:
        _, created = NewsArticle.objects.get_or_create(
            url=art["url"],
            defaults={
                "title": art["title"],
                "published_at": art["published_at"],
                "source": art["source"],
            },
        )
        if created:
            cnt += 1
    logger.info(f"Сохранено {cnt} новых, пропущено {len(articles)-cnt}")
    return cnt

def fetch_news_data():
    total_articles = 0
    min_date = get_last_published_date()
    page = None
    limit = 10

    while True:
        params = {
            "q": "cryptocurrency",
            "language": "en",
            "size": limit,
            "apikey": ND_KEY
        }
        if page:
            params["page"] = page

        try:
            resp = requests.get(BASE_URL, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json().get("results", [])
        except requests.exceptions.HTTPError as err:
            logger.error(f"HTTP error occurred: {err}")
            logger.error(f"Response content: {resp.text}")
            break
        except requests.exceptions.RequestException as err:
            logger.error(f"Request error occurred: {err}")
            break

        if not data:
            logger.info("Данные не получены, завершаем")
            break

        articles = []
        new_on_page = 0
        for item in data:
            pub = datetime.strptime(item["pubDate"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            if pub <= min_date:
                continue
            articles.append({
                "title": item.get("title", "")[:255],
                "url": item.get("link", ""),
                "published_at": pub,
                "source": item.get("source_name", "Unknown"),
            })
            new_on_page += 1

        if articles:
            saved_count = save_articles(articles)
            total_articles += saved_count
            logger.info(f"Страница {page or '1'}, новых={new_on_page}, сохранено={saved_count}")

        if new_on_page == 0:
            logger.info("Нет новых статей на странице, завершаем")
            break

        page = resp.json().get("nextPage")
        if not page:
            logger.info("Нет следующей страницы, завершаем")
            break

        time.sleep(0.2)

    logger.info(f"Всего сохранено {total_articles} новых новостей")
    return total_articles

def run_full_import():
    total_saved = fetch_news_data()
    if total_saved > 0:
        logger.info(f"Импорт завершён, сохранено {total_saved} новых новостей")
    else:
        logger.info("Нет новых новостей для сохранения")
