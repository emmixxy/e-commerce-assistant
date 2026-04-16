import argparse
import csv
import re
import time
from html import unescape
from pathlib import Path
from typing import List, Dict, Tuple
from urllib.parse import quote_plus

import pandas as pd
import requests
from PIL import Image

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS  # backward compatibility
    except Exception:
        DDGS = None


SEARCH_URL = "https://www.bing.com/images/search?q={query}&form=HDRSC2&first=1&tsc=ImageHoverTitle"
DDG_TOKEN_URL = "https://duckduckgo.com/?q={query}&iax=images&ia=images"
DDG_JSON_URL = "https://duckduckgo.com/i.js"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def extract_image_urls_from_bing_html(html: str, limit: int) -> List[str]:
    """
    Parse image URLs from Bing Images result HTML.
    We look for murl fields embedded in metadata blobs.
    """
    raw_matches = re.findall(r'"murl":"(.*?)"', html)
    urls: List[str] = []
    seen = set()
    for raw in raw_matches:
        # Bing escapes slashes and entities in some responses.
        decoded = raw.encode("utf-8").decode("unicode_escape")
        decoded = unescape(decoded).replace("\\/", "/")
        if decoded.startswith("http") and decoded not in seen:
            seen.add(decoded)
            urls.append(decoded)
        if len(urls) >= limit:
            break
    return urls


def fetch_image_urls_from_duckduckgo(query: str, limit: int) -> List[str]:
    """
    Use DuckDuckGo image endpoint:
    1) fetch search page to extract vqd token
    2) call i.js to get JSON results with image URLs
    """
    try:
        token_resp = requests.get(
            DDG_TOKEN_URL.format(query=quote_plus(query)),
            headers=DEFAULT_HEADERS,
            timeout=20,
        )
        if token_resp.status_code != 200:
            return []
        m = re.search(r'vqd="([^"]+)"', token_resp.text)
        if not m:
            m = re.search(r"vqd='([^']+)'", token_resp.text)
        if not m:
            return []
        vqd = m.group(1)

        params = {
            "l": "us-en",
            "o": "json",
            "q": query,
            "vqd": vqd,
            "f": ",,,",
            "p": "1",
        }
        json_resp = requests.get(
            DDG_JSON_URL,
            params=params,
            headers={**DEFAULT_HEADERS, "Referer": "https://duckduckgo.com/"},
            timeout=20,
        )
        if json_resp.status_code != 200:
            return []

        payload = json_resp.json()
        results = payload.get("results", [])
        urls = []
        seen = set()
        for item in results:
            url = item.get("image")
            if url and url.startswith("http") and url not in seen:
                seen.add(url)
                urls.append(url)
            if len(urls) >= limit:
                break
        return urls
    except Exception:
        return []


def fetch_image_urls(query: str, limit: int) -> List[str]:
    """
    Primary provider: duckduckgo-search package (stable JSON-backed search client).
    Fallbacks: manual DDG/Bing parsing.
    """
    try:
        if DDGS is None:
            raise ImportError("No DDGS client available")
        urls = []
        seen = set()
        with DDGS() as ddgs:
            for item in ddgs.images(query, max_results=limit):
                url = item.get("image")
                if url and url.startswith("http") and url not in seen:
                    seen.add(url)
                    urls.append(url)
                if len(urls) >= limit:
                    break
        if urls:
            return urls
    except Exception:
        pass

    urls = fetch_image_urls_from_ebay(query=query, limit=limit)
    if urls:
        return urls

    urls = fetch_image_urls_from_etsy(query=query, limit=limit)
    if urls:
        return urls

    urls = fetch_image_urls_from_duckduckgo(query=query, limit=limit)
    if urls:
        return urls

    try:
        search_url = SEARCH_URL.format(query=quote_plus(query))
        resp = requests.get(search_url, headers=DEFAULT_HEADERS, timeout=20)
        if resp.status_code == 200:
            return extract_image_urls_from_bing_html(resp.text, limit=limit)
    except Exception:
        pass
    return []


def fetch_image_urls_with_source(query: str, limit: int) -> Tuple[List[str], str]:
    """
    Same provider flow as fetch_image_urls, but includes provider source label
    for easier debugging/reporting.
    """
    try:
        if DDGS is None:
            raise ImportError("No DDGS client available")
        urls = []
        seen = set()
        with DDGS() as ddgs:
            for item in ddgs.images(query, max_results=limit):
                url = item.get("image")
                if url and url.startswith("http") and url not in seen:
                    seen.add(url)
                    urls.append(url)
                if len(urls) >= limit:
                    break
        if urls:
            return urls, "ddgs"
    except Exception:
        pass

    urls = fetch_image_urls_from_ebay(query=query, limit=limit)
    if urls:
        return urls, "ebay"

    urls = fetch_image_urls_from_etsy(query=query, limit=limit)
    if urls:
        return urls, "etsy"

    urls = fetch_image_urls_from_duckduckgo(query=query, limit=limit)
    if urls:
        return urls, "duckduckgo_manual"

    try:
        search_url = SEARCH_URL.format(query=quote_plus(query))
        resp = requests.get(search_url, headers=DEFAULT_HEADERS, timeout=20)
        if resp.status_code == 200:
            urls = extract_image_urls_from_bing_html(resp.text, limit=limit)
            if urls:
                return urls, "bing_html"
    except Exception:
        pass
    return [], "none"


def fetch_image_urls_from_ebay(query: str, limit: int) -> List[str]:
    try:
        search_url = f"https://www.ebay.com/sch/i.html?_nkw={quote_plus(query)}"
        resp = requests.get(search_url, headers=DEFAULT_HEADERS, timeout=20)
        if resp.status_code != 200:
            return []
        matches = re.findall(r"https://i\.ebayimg\.com/images/[^\s\"'>]+", resp.text)
        urls = []
        seen = set()
        for url in matches:
            clean_url = url.split("?")[0]
            if clean_url.startswith("http") and clean_url not in seen:
                seen.add(clean_url)
                urls.append(clean_url)
            if len(urls) >= limit:
                break
        return urls
    except Exception:
        return []


def fetch_image_urls_from_etsy(query: str, limit: int) -> List[str]:
    try:
        search_url = f"https://www.etsy.com/search?q={quote_plus(query)}"
        resp = requests.get(search_url, headers=DEFAULT_HEADERS, timeout=20)
        if resp.status_code != 200:
            return []
        matches = re.findall(r"https://i\.etsystatic\.com/[^\s\"'>]+", resp.text)
        urls = []
        seen = set()
        for url in matches:
            clean_url = url.split("?")[0]
            if clean_url.startswith("http") and clean_url not in seen:
                seen.add(clean_url)
                urls.append(clean_url)
            if len(urls) >= limit:
                break
        return urls
    except Exception:
        return []


def validate_image_file(path: Path, min_size: int = 100) -> bool:
    try:
        with Image.open(path) as img:
            width, height = img.size
            if width < min_size or height < min_size:
                return False
            img.verify()
        return True
    except Exception:
        return False


def download_image(url: str, target_path: Path, timeout: int = 20) -> bool:
    try:
        headers = dict(DEFAULT_HEADERS)
        # Some hosts reject downloads without Referer.
        if "ebay" in url:
            headers["Referer"] = "https://www.ebay.com/"
        elif "etsy" in url:
            headers["Referer"] = "https://www.etsy.com/"

        response = requests.get(url, headers=headers, timeout=timeout, stream=True)
        if response.status_code != 200:
            return False
        content_type = (response.headers.get("Content-Type") or "").lower()
        if "image" not in content_type:
            return False

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return validate_image_file(target_path)
    except Exception:
        return False


def load_target_products(cleaned_path: Path, existing_csv_path: Path, max_products: int) -> pd.DataFrame:
    cleaned_df = pd.read_csv(cleaned_path)
    cleaned_df["StockCode"] = cleaned_df["StockCode"].astype(str)
    cleaned_df["Description"] = cleaned_df["Description"].fillna("").astype(str)

    if existing_csv_path.exists():
        existing_df = pd.read_csv(existing_csv_path)
        if "StockCode" in existing_df.columns:
            stock_codes = existing_df["StockCode"].dropna().astype(str).unique().tolist()
            filtered = cleaned_df[cleaned_df["StockCode"].isin(stock_codes)]
        else:
            filtered = cleaned_df
    else:
        filtered = cleaned_df

    # If the seed CSV has stale/unmatched codes, fall back to the cleaned dataset
    # so scraping can still proceed.
    if filtered.empty:
        filtered = cleaned_df

    filtered = (
        filtered[filtered["Description"].str.strip() != ""]
        .drop_duplicates(subset=["StockCode"], keep="first")
        .head(max_products)
        .copy()
    )
    return filtered[["StockCode", "Description"]]


def build_query(description: str) -> str:
    return f"{description} product e-commerce"


def build_query_variants(description: str) -> List[str]:
    base = description.strip()
    compact = re.sub(r"\s+", " ", base)
    return [
        f"{compact} product",
        f"buy {compact}",
        f"{compact} online store",
        f"{compact} packshot",
        compact,
    ]


def scrape_images(
    products_df: pd.DataFrame,
    output_dir: Path,
    output_csv: Path,
    images_per_product: int,
    request_delay: float,
) -> Dict[str, int]:
    rows = []
    products_with_images = 0
    total_downloaded = 0

    total_products = len(products_df)
    for index, (_, row) in enumerate(products_df.iterrows(), start=1):
        stock_code = str(row["StockCode"]).strip()
        description = str(row["Description"]).strip()
        if not stock_code or not description:
            continue

        primary_query = build_query(description)
        query_variants = [primary_query] + [
            q for q in build_query_variants(description) if q != primary_query
        ]
        product_dir = output_dir / sanitize_name(stock_code)
        product_dir.mkdir(parents=True, exist_ok=True)

        provider_source = "none"
        candidate_urls: List[str] = []
        seen_urls = set()
        for query in query_variants:
            urls, src = fetch_image_urls_with_source(
                query=query, limit=max(images_per_product * 3, 12)
            )
            provider_source = src if src != "none" else provider_source
            for u in urls:
                if u not in seen_urls:
                    seen_urls.add(u)
                    candidate_urls.append(u)
            if len(candidate_urls) >= max(images_per_product * 4, 15):
                break

        if not candidate_urls:
            print(
                f"[{index}/{total_products}] {stock_code}: no image URLs found "
                f"for '{description[:45]}'"
            )
            time.sleep(request_delay)
            continue

        downloaded_this_product = 0
        for idx, image_url in enumerate(candidate_urls, start=1):
            if downloaded_this_product >= images_per_product:
                break

            target_path = product_dir / f"{sanitize_name(stock_code)}_{idx}.jpg"
            ok = download_image(image_url, target_path)
            if not ok:
                if target_path.exists():
                    target_path.unlink(missing_ok=True)
                continue

            downloaded_this_product += 1
            total_downloaded += 1
            rows.append(
                {
                    "StockCode": stock_code,
                    "Description": description,
                    "Label": stock_code,
                    "ImagePath": str(target_path.as_posix()),
                    "ImageURL": image_url,
                    "Source": provider_source,
                }
            )

        if downloaded_this_product > 0:
            products_with_images += 1
            print(
                f"[{index}/{total_products}] {stock_code}: downloaded "
                f"{downloaded_this_product}/{images_per_product} images "
                f"({provider_source})"
            )
        else:
            print(
                f"[{index}/{total_products}] {stock_code}: found URLs but no valid image "
                f"download ({provider_source})"
            )

        time.sleep(request_delay)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["StockCode", "Description", "Label", "ImagePath", "ImageURL", "Source"],
            )
            writer.writeheader()
            writer.writerows(rows)

    return {
        "products_considered": len(products_df),
        "products_with_images": products_with_images,
        "total_images_downloaded": total_downloaded,
        "csv_rows": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Scrape product images and build CNN_Model_Train_Data.csv"
    )
    parser.add_argument(
        "--cleaned-products",
        default="data/cleaned_products.csv",
        help="Path to cleaned product dataset",
    )
    parser.add_argument(
        "--seed-csv",
        default="data/CNN_Model_Train_Data.csv",
        help="Optional CSV with StockCode column to limit target products",
    )
    parser.add_argument(
        "--output-csv",
        default="data/CNN_Model_Train_Data.csv",
        help="Output CSV path for CNN training metadata",
    )
    parser.add_argument(
        "--output-dir",
        default="data/product_images",
        help="Directory to store downloaded product images",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=200,
        help="Maximum number of unique products to scrape",
    )
    parser.add_argument(
        "--images-per-product",
        type=int,
        default=20,
        help="Target number of images to download per product",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.5,
        help="Delay between search requests (seconds)",
    )
    args = parser.parse_args()

    cleaned_path = Path(args.cleaned_products)
    seed_csv_path = Path(args.seed_csv)
    output_csv = Path(args.output_csv)
    output_dir = Path(args.output_dir)

    if not cleaned_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_path}")

    products_df = load_target_products(
        cleaned_path=cleaned_path,
        existing_csv_path=seed_csv_path,
        max_products=args.max_products,
    )
    if products_df.empty:
        raise ValueError("No products available for scraping. Check your input CSV files.")

    stats = scrape_images(
        products_df=products_df,
        output_dir=output_dir,
        output_csv=output_csv,
        images_per_product=args.images_per_product,
        request_delay=args.request_delay,
    )

    print("Image scraping completed.")
    print(f"Products considered: {stats['products_considered']}")
    print(f"Products with at least one image: {stats['products_with_images']}")
    print(f"Total images downloaded: {stats['total_images_downloaded']}")
    print(f"Rows written to CSV: {stats['csv_rows']}")
    if stats["csv_rows"] == 0:
        print("No rows were written. Existing output CSV (if present) was left unchanged.")
    print(f"Output CSV: {output_csv}")
    print(f"Image directory: {output_dir}")


if __name__ == "__main__":
    main()
