import re
import time
from pathlib import Path
from urllib.parse import unquote
import requests
from seleniumbase import SB

COLLECTION = "collections.txt"
OUT_FOLDER = Path("nowfashion")
DELAY = 1.5

LOOK_PHOTO = re.compile(r"https://media\.nowfashion\.com/Collections/[^\"'<>\s?]+?-Look-\d+\.(?:jpe?g|png|webp)", re.IGNORECASE)

def read_collections():
    urls = []
    for line in Path(COLLECTION).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "" or line.startswith("#"):
            continue
        if not line.startswith("http"):
            line = "https://nowfashion.com/" + line.strip("/")
        if "nowfashion.com" not in line:
            print(f"Skipping invalid URL: {line}")
            continue
        urls.append(line.rstrip("/"))
    return urls

def find_photos(sb):
    for step in range(40):
        sb.execute_script("window.scrollBy(0, 1000);")
        sb.sleep(0.5)
        
    photos = []
    for address in LOOK_PHOTO.findall(sb.get_page_source()):
        if address not in photos:
            photos.append(address)
    return sorted(photos)

def download_photo(session, photo):
    for address in photo:
        brand = unquote(address.split("/")[-2])
        folder = OUT_FOLDER / brand
        folder.mkdir(parents=True, exist_ok=True)
        filename = folder / unquote(address.split("/")[-1])
        if filename.exists():
            continue
        response = session.get(address + "?class=zoom", timeout=30)
        if response.status_code == 200:
            filename.write_bytes(response.content)
            print(f"Downloaded: {filename}")
        else:
            print(f"Failed to download: {address} (Status code: {response.status_code})")
        time.sleep(DELAY)
        
with SB(uc=True) as sb:
    for url in read_collections():
        print(url)
        sb.uc_open_with_reconnect(url, 4)
        photos = find_photos(sb)
        if len(photos) == 0:
            print("No photos found.")
            input("Press Enter to continue...")
            photos = find_photos(sb)
        session = requests.Session()
        session.headers["User-Agent"] = sb.get_user_agent()
        for cookie in sb.get_cookies():
            session.cookies.set(cookie['name'], cookie['value'])
        download_photo(session, photos)
        time.sleep(5)

print("Scraping completed.")