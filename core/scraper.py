"""
core/scraper.py
---------------
Lightweight product metadata scraper for seeding negotiation context from a URL.
"""

import logging
import re
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def scrape_product_url(url: str) -> dict:
    info = {
        "url": url,
        "title": "",
        "price": None,
        "description": "",
        "key_features": [],
        "error": None,
    }
    if not url or not url.startswith(("http://", "https://")):
        info["error"] = "Invalid URL: Must start with http:// or https://"
        return info

    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for sel in ["h1", '[class*="product-title"]', '[id*="title"]', "title"]:
            el = soup.select_one(sel)
            if el and el.get_text(strip=True):
                info["title"] = el.get_text(strip=True)[:120]
                break

        for pat in [r"\$\s*[\d,]+\.?\d*"]:
            m = re.search(pat, resp.text)
            if m:
                nums = re.findall(r"[\d,.]+", m.group())
                if nums:
                    try:
                        p_val = float(nums[0].replace(",", ""))
                        if p_val > 5.0:
                            info["price"] = p_val
                            break
                    except ValueError as exc:
                        logger.debug("Skipping unparseable scraped price %r: %s", nums[0], exc)

        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            info["description"] = meta["content"][:300]
        else:
            info["description"] = " ".join(
                p.get_text(strip=True)
                for p in soup.find_all("p")
                if len(p.get_text(strip=True)) > 60
            )[:300]

        info["key_features"] = [
            li.get_text(strip=True)
            for li in soup.find_all("li")
            if 10 < len(li.get_text(strip=True)) < 120
        ][:8]
    except Exception as exc:
        logger.warning("Failed to scrape product URL %s: %s", url, exc)
        info["error"] = str(exc)

    return info
