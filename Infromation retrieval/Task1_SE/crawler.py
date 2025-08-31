import time, json, traceback, re
from typing import List, Dict, Tuple
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, ElementClickInterceptedException, StaleElementReferenceException

from webdriver_manager.chrome import ChromeDriverManager
from urllib import robotparser
from urllib.parse import urljoin

# =====================
# CONFIG
# =====================
BASE = "https://pureportal.coventry.ac.uk"
ORG_PUBLICATIONS_URL = "https://pureportal.coventry.ac.uk/en/organisations/fbl-school-of-economics-finance-and-accounting/publications/"
REQUEST_DELAY = 2            # polite delay (seconds)
LIST_WAIT_SEC  = 10          # wait for listing cards
DETAIL_WAIT_SEC= 6           # wait for detail selectors
OUTPATH = "efa_publications_full.json"
USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/119.0.0.0 Safari/537.36")

# =====================
# WebDriver factory
# =====================
def make_driver() -> webdriver.Chrome:
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1366,2200")
    opts.add_argument("--log-level=3")
    opts.add_argument(f"--user-agent={USER_AGENT}")
    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=opts)

# =====================
# Robots helpers
# =====================
def load_robots_with_selenium(driver, url="https://pureportal.coventry.ac.uk/robots.txt") -> str:
    driver.get(url)
    time.sleep(1)
    try:
        return driver.find_element(By.TAG_NAME, "pre").text
    except Exception:
        try:
            return driver.find_element(By.TAG_NAME, "body").text
        except Exception:
            return ""

def get_robot_parser(driver, url="https://pureportal.coventry.ac.uk/robots.txt") -> robotparser.RobotFileParser:
    robots_text = load_robots_with_selenium(driver, url)
    rp = robotparser.RobotFileParser()
    if robots_text.strip():
        rp.parse(robots_text.splitlines())
        print(f"[robots] Loaded robots.txt ({len(robots_text.splitlines())} lines).")
    else:
        rp.parse(["User-agent: *", "Disallow:"])
        print("[robots] WARNING: Could not fetch robots.txt → assuming allow-all.")
    # sample allow checks (Log #1)
    for check in (ORG_PUBLICATIONS_URL, f"{BASE}/en/publications/"):
        try:
            allowed = rp.can_fetch("*", check)
            print(f"[robots] can_fetch('*', {check}) → {allowed}")
        except Exception:
            pass
    return rp

def polite_get(driver, url: str, rp: robotparser.RobotFileParser | None) -> bool:
    if rp and not rp.can_fetch("*", url):
        print(f"[robots] BLOCKED by robots.txt: {url}")
        return False
    driver.get(url)
    time.sleep(REQUEST_DELAY)
    return True

# =====================
# Utilities
# =====================
def _norm(s: str) -> str:
    if not s: return ""
    s = s.strip()
    return re.sub(r"\s+", " ", s)

def wait_for_cards(driver) -> bool:
    try:
        WebDriverWait(driver, LIST_WAIT_SEC).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "div.result-container"))
        )
        return True
    except TimeoutException:
        return False

def safe_click(driver, elem) -> bool:
    try:
        driver.execute_script("arguments[0].scrollIntoView({block:'center'});", elem)
        time.sleep(0.25)
        elem.click()
        return True
    except (ElementClickInterceptedException, StaleElementReferenceException):
        try:
            driver.execute_script("arguments[0].click();", elem)
            return True
        except Exception:
            return False
    except Exception:
        return False

# =====================
# Deterministic pagination (?page=i): collect ALL publication links
# =====================
def collect_all_publication_links(driver, org_url: str, rp, max_page: int = 15) -> List[str]:
    """
    Deterministic pagination:
      - Page 0  → org_url (no query)
      - Page 1+ → org_url + ?page={i}
    Collect unique /en/publications/... links across pages up to max_page.
    Stops early if a page yields no cards or no new links.
    """
    discovered: List[str] = []
    seen = set()

    # page 0 (base URL)
    pages = [(0, org_url)]
    # pages 1..max_page
    for i in range(1, max_page + 1):
        pages.append((i, f"{org_url}?page={i}"))

    for page_no, page_url in pages:
        if not polite_get(driver, page_url, rp):
            print(f("[list] BLOCKED by robots on page {page_no}: {page_url}"))
            break

        if not wait_for_cards(driver):
            print(f"[list] WARNING: no listing cards on page {page_no}; stopping pagination.")
            break

        soup = BeautifulSoup(driver.page_source, "lxml")

        # collect links on current page
        new_links = []
        for card in soup.select("div.result-container"):
            a = card.find("a", href=True)
            if not a:
                continue
            href_abs = urljoin(BASE, a["href"])
            if "/en/publications/" in href_abs and href_abs not in seen:
                seen.add(href_abs)
                discovered.append(href_abs)
                new_links.append(href_abs)

        print(f"[list] Page {page_no}: +{len(new_links)} new, total={len(discovered)}")
        time.sleep(REQUEST_DELAY)

        # early stop if page contributed nothing (beyond page 0)
        if page_no > 0 and len(new_links) == 0:
            print(f"[list] No new links on page {page_no}; stopping early.")
            break

    print(f"[list] COMPLETED pagination. Unique publication links discovered: {len(discovered)}")
    return discovered

# =====================
# Detail extraction
# =====================
def extract_publication_detail(driver, pub_url: str, rp) -> Dict:
    """
    Navigate to a publication detail page and extract:
    - title (string)
    - authors (list[str])
    - abstract (string)
    """
    ok = polite_get(driver, pub_url, rp)
    if not ok:
        return {}

    # wait for something detail-like
    try:
        WebDriverWait(driver, DETAIL_WAIT_SEC).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "h1, div.content-content.publication-content"))
        )
    except TimeoutException:
        pass

    soup = BeautifulSoup(driver.page_source, "lxml")

    # --- Title ---
    title = ""
    h1 = soup.select_one("h1")
    if h1:
        title = _norm(h1.get_text(" ", strip=True))
    if not title:
        mt = soup.select_one("meta[name='citation_title']")
        if mt and mt.get("content"):
            title = _norm(mt["content"])

    # --- Authors (names only) ---
    authors: List[str] = []
    rel = soup.select_one("ul.relations.persons, div.relations.persons")
    if rel:
        for li in rel.select("li, span, div, a"):
            nm = _norm(li.get_text(" ", strip=True))
            if nm and len(nm.split()) <= 6:
                authors.append(nm)
    if not authors:
        for meta in soup.select("meta[name='citation_author']"):
            nm = meta.get("content")
            if nm:
                authors.append(_norm(nm))
    # de-dup preserving order
    seen_a = set()
    authors = [a for a in authors if not (a in seen_a or seen_a.add(a))]

    # --- Abstract ---
    abstract = ""
    el = soup.select_one("div.content-content.publication-content > div")
    if el:
        abstract = _norm(el.get_text(" ", strip=True))
    if not abstract:
        abs_sel = soup.select_one("section#abstract, div#abstract, div.abstract, section.abstract")
        if abs_sel:
            abstract = _norm(abs_sel.get_text(" ", strip=True))

    return {"title": title, "authors": authors, "abstract": abstract, "pub_url": pub_url}

# =====================
# Orchestrator
# =====================
def crawl_all_publications(max_items: int | None = None, max_page: int = 15) -> List[Dict]:
    """
    Crawl the organisation 'Publications' listing with deterministic pagination (?page=i),
    then visit each detail page to extract title/authors/abstract.
    max_items: optional cap (e.g., for testing). None = all discovered.
    """
    driver = make_driver()
    results: List[Dict] = []
    try:
        rp = get_robot_parser(driver)

        # 1) Collect ALL publication links across pages
        links = collect_all_publication_links(driver, ORG_PUBLICATIONS_URL, rp, max_page=max_page)
        total = len(links)
        print(f"[list] TOTAL publication links discovered: {total}")  # Log #2: n publications found

        if max_items is not None:
            links = links[:max_items]
            total = len(links)
            print(f"[list] Sampling first {total} for this run.")

        # 2) Visit each publication detail page and extract
        for i, pub_url in enumerate(links, start=1):
            try:
                rec = extract_publication_detail(driver, pub_url, rp)
                if rec and (rec.get("title") or rec.get("abstract") or rec.get("authors")):
                    results.append(rec)
                else:
                    print(f"[detail] Skipped empty extraction: {pub_url}")
            except Exception:
                traceback.print_exc()

            # Log #3: percent completed
            pct = (i / total) * 100 if total else 100.0
            print(f"[progress] {i}/{total} ({pct:.1f}%)")
            time.sleep(REQUEST_DELAY)

    finally:
        driver.quit()

    # Persist to JSON
    with open(OUTPATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[saved] → {OUTPATH}  (records={len(results)})")
    return results

# =====================
# CLI
# =====================
if __name__ == "__main__":
    # Full run across pages 0..15 (adjust max_page if site grows)
    crawl_all_publications(max_items=None, max_page=15)
