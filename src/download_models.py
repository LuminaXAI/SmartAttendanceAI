from pathlib import Path
import hashlib
import urllib.request
import sys

MODELS = [
    {
        "name": "face_detection_yunet_2026may.onnx",
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "sha256": "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    },
    {
        "name": "face_recognition_sface_2021dec.onnx",
        "url": "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    },
]

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def calculate_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

for model in MODELS:
    destination = MODEL_DIR / model["name"]
    temporary = destination.with_suffix(".onnx.part")

    print(f"\n========== {model['name']} ==========")

    if destination.exists():
        if calculate_hash(destination) == model["sha256"]:
            print("[VERIFIED] Already downloaded.")
            continue
        destination.unlink()

    if temporary.exists():
        temporary.unlink()

    request = urllib.request.Request(
        model["url"],
        headers={"User-Agent": "SmartAttendanceAI/1.0"}
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0

            with temporary.open("wb") as file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
                    downloaded += len(chunk)

                    if total:
                        percent = downloaded * 100 // total
                        print(f"\rDownload: {percent}%", end="", flush=True)

        print()

        actual_hash = calculate_hash(temporary)

        if actual_hash != model["sha256"]:
            raise ValueError(
                f"SHA256 mismatch! Expected {model['sha256']}, "
                f"received {actual_hash}"
            )

        temporary.replace(destination)

        print("[VERIFIED] SHA256 matches.")
        print(f"[SAVED] {destination}")
        print(f"[SIZE] {destination.stat().st_size:,} bytes")

    except Exception as error:
        temporary.unlink(missing_ok=True)
        print(f"[ERROR] {error}")
        sys.exit(1)

print("\nALL AI MODELS DOWNLOADED AND VERIFIED.")
