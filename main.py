import os
import uuid
import asyncio
from urllib.parse import urlparse
from typing import Optional, Dict

import httpx
from fastapi import FastAPI, File, UploadFile, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="FaceTrace AI Live API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ጊዜያዊ የፎቶ ማስቀመጫ (ለ Google Lens ብቻ፤ ፍለጋው ሲያልቅ ወዲያው ይጠፋል)
TEMP_IMAGES: Dict[str, tuple[bytes, str]] = {}

DEFAULT_SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
DEFAULT_FACECHECK_KEY = os.getenv("FACECHECK_API_TOKEN", "")
PROVIDER = os.getenv("SEARCH_PROVIDER", "serpapi").lower()  # "serpapi" ወይም "facecheck"


def detect_platform(url: str) -> str:
    domain = urlparse(url).netloc.lower()
    platforms = {
        "instagram.com": "Instagram",
        "tiktok.com": "TikTok",
        "facebook.com": "Facebook",
        "fb.com": "Facebook",
        "x.com": "X (Twitter)",
        "twitter.com": "X (Twitter)",
        "linkedin.com": "LinkedIn",
        "youtube.com": "YouTube",
        "t.me": "Telegram",
        "pinterest.com": "Pinterest",
    }
    for key, name in platforms.items():
        if key in domain:
            return name
    return "Web / Other"


def extract_username(url: str, fallback_title: str = "Profile") -> str:
    path = urlparse(url).path.strip("/")
    if not path:
        return fallback_title[:25]
    first_part = path.split("/")[0]
    if first_part in ("p", "reel", "watch", "share", "photo.php", "profile.php"):
        return fallback_title[:25]
    return first_part if first_part.startswith("@") else f"@{first_part}"


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "FaceTrace AI Live API",
        "provider": PROVIDER,
        "live_ready": bool(DEFAULT_SERPAPI_KEY or DEFAULT_FACECHECK_KEY),
    }


@app.get("/temp/{img_id}")
def serve_temp_image(img_id: str):
    """Google Lens ፎቶውን ማንበብ እንዲችል ለጥቂት ሰከንዶች ብቻ ያሳያል"""
    item = TEMP_IMAGES.get(img_id)
    if not item:
        raise HTTPException(status_code=404, detail="Image expired")
    img_bytes, content_type = item
    return Response(content=img_bytes, media_type=content_type)


async def search_with_serpapi(image_url: str, api_key: str):
    """በ SerpAPI (Google Lens) እውነተኛ ፍለጋ ያደርጋል"""
    params = {
        "engine": "google_lens",
        "url": image_url,
        "api_key": api_key,
    }
    async with httpx.AsyncClient(timeout=45.0) as client:
        res = await client.get("https://serpapi.com/search.json", params=params)
        data = res.json()

        if "error" in data:
            raise HTTPException(status_code=400, detail=data["error"])

        visual_matches = data.get("visual_matches", [])
        matches = []
        for idx, item in enumerate(visual_matches[:15]):
            link = item.get("link", "")
            title = item.get("title", "Profile")
            platform = detect_platform(link)
            # የሶሻል ሚዲያ ውጤቶችን ቅድሚያ ለመስጠት
            score = max(65, 96 - idx * 2)
            matches.append({
                "platform": platform,
                "username": extract_username(link, title),
                "url": link,
                "confidence": score,
                "thumbnail": item.get("thumbnail"),
            })

        # ሶሻል ሚዲያዎች ከላይ እንዲመጡ ማደራጀት
        matches.sort(key=lambda x: (x["platform"] == "Web / Other", -x["confidence"]))
        return matches


async def search_with_facecheck(image_bytes: bytes, filename: str, api_token: str):
    """በ FaceCheck.ID API እውነተኛ የፊት ፍለጋ ያደርጋል"""
    headers = {"accept": "application/json", "Authorization": api_token}
    async with httpx.AsyncClient(timeout=60.0) as client:
        files = {"images": (filename, image_bytes, "image/jpeg")}
        up = await client.post("https://facecheck.id/api/upload_pic", headers=headers, files=files)
        up_data = up.json()
        if up_data.get("error"):
            raise HTTPException(status_code=400, detail=up_data["error"])

        payload = {
            "id_search": up_data["id_search"],
            "with_progress": True,
            "status_only": False,
            "demo": False,
        }
        for _ in range(30):
            sr = await client.post("https://facecheck.id/api/search", headers=headers, json=payload)
            data = sr.json()
            if data.get("error"):
                raise HTTPException(status_code=400, detail=data["error"])
            if data.get("output"):
                items = data["output"].get("items", [])
                return [
                    {
                        "platform": detect_platform(i.get("url", "")),
                        "username": extract_username(i.get("url", "")),
                        "url": i.get("url", ""),
                        "confidence": i.get("score", 0),
                        "thumbnail": f"data:image/webp;base64,{i['base64']}" if i.get("base64") else None,
                    }
                    for i in items
                ]
            await asyncio.sleep(1)

        raise HTTPException(status_code=504, detail="ፍለጋው ጊዜው አልፏል (Timeout)")


@app.post("/api/search")
async def search_face(
    request: Request,
    file: UploadFile = File(...),
    x_api_key: Optional[str] = Header(default=None),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="እባክዎ ትክክለኛ የፎቶ ፋይል (JPG/PNG) ይጫኑ።")

    image_bytes = await file.read()

    # 1. FaceCheck ከተመረጠ
    if PROVIDER == "facecheck" or (DEFAULT_FACECHECK_KEY and not DEFAULT_SERPAPI_KEY):
        token = x_api_key or DEFAULT_FACECHECK_KEY
        if token:
            matches = await search_with_facecheck(image_bytes, file.filename or "photo.jpg", token)
            return {"mode": "live", "provider": "facecheck", "total_matches": len(matches), "matches": matches}

    # 2. SerpAPI (Google Lens) — ነፃ እና ፈጣን Live ፍለጋ
    serp_key = x_api_key or DEFAULT_SERPAPI_KEY
    if serp_key:
        img_id = str(uuid.uuid4())
        TEMP_IMAGES[img_id] = (image_bytes, file.content_type)
        try:
            proto = request.headers.get("x-forwarded-proto", request.url.scheme)
            host = request.headers.get("host", request.url.netloc)
            public_img_url = f"{proto}://{host}/temp/{img_id}"

            matches = await search_with_serpapi(public_img_url, serp_key)
            return {"mode": "live", "provider": "google_lens", "total_matches": len(matches), "matches": matches}
        finally:
            # ፍለጋው እንደጨረሰ ፎቶውን ከሚሞሪ ወዲያው ማጥፋት
            TEMP_IMAGES.pop(img_id, None)

    # 3. API Key ካልገባ (Demo Mode)
    await asyncio.sleep(1.2)
    return {
        "mode": "demo",
        "message": "SERPAPI_KEY አልገባም፤ የሙከራ ውጤት ታይቷል።",
        "total_matches": 3,
        "matches": [
            {"platform": "Instagram", "username": "@sample_user", "url": "https://instagram.com/sample_user", "confidence": 94, "thumbnail": None},
            {"platform": "TikTok", "username": "@sample_user_et", "url": "https://tiktok.com/@sample_user_et", "confidence": 89, "thumbnail": None},
            {"platform": "Facebook", "username": "Sample User", "url": "https://facebook.com/sample.user", "confidence": 82, "thumbnail": None},
        ],
    }
