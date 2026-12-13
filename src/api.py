import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}
logger = logging.getLogger(__name__)

app = FastAPI(title="CV Career Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")                     
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict")
async def predict(cv: UploadFile = File(...)) -> dict[str, Any]:
    filename = (cv.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Định dạng chưa được hỗ trợ. Hãy chọn PDF, DOCX hoặc ảnh JPG/PNG.",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="cv-upload-") as temp_dir:
            cv_path = Path(temp_dir) / f"upload{extension}"
            size = 0
            with cv_path.open("wb") as temporary_file:
                while chunk := await cv.read(1024 * 1024):
                    if size + len(chunk) > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="CV vượt quá giới hạn 10 MB.",
                        )
                    temporary_file.write(chunk)
                    size += len(chunk)

            if size == 0:
                raise HTTPException(status_code=400, detail="Tệp CV đang trống.")

            try:
                from main import predict_cv

                result = await run_in_threadpool(predict_cv, cv_path)
            except ValueError as error:
                logger.info("CV không thể đọc được: %s", error)
                raise HTTPException(
                    status_code=422,
                    detail="Không thể đọc hoặc trích xuất nội dung CV.",
                ) from error
            except Exception as error:
                logger.exception("CV không thể dự đoán")
                raise HTTPException(
                    status_code=500,
                    detail="Không thể dự đoán CV. Hãy kiểm tra thư viện và dữ liệu mô hình.",
                ) from error

            if not isinstance(result, dict):
                logger.error("Kết quả trả về không hợp lệ")
                raise HTTPException(
                    status_code=500,
                    detail="API dự đoán trả về kết quả không hợp lệ.",
                )

            result["cv_file"] = filename
            return result
    finally:
        await cv.close()
