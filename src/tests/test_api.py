import asyncio
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from starlette.datastructures import UploadFile

from src.api import MAX_UPLOAD_BYTES, predict


class PredictionApiTests(unittest.TestCase):
    def test_returns_prediction_and_removes_temporary_file(self) -> None:
        upload = UploadFile(
            file=io.BytesIO(b"resume contents"),
            filename="../../resume.pdf",
        )
        temporary_path = None

        def fake_predict(path: Path) -> dict:
            nonlocal temporary_path
            temporary_path = path
            self.assertEqual(path.suffix, ".pdf")
            self.assertEqual(path.read_bytes(), b"resume contents")
            return {"predicted_role": "Developer"}

        fake_main = types.ModuleType("main")
        fake_main.predict_cv = fake_predict
        with patch.dict(sys.modules, {"main": fake_main}):
            result = asyncio.run(predict(upload))

        self.assertEqual(result["cv_file"], "resume.pdf")
        self.assertEqual(result["predicted_role"], "Developer")
        self.assertIsNotNone(temporary_path)
        self.assertFalse(temporary_path.exists())

    def test_rejects_unsupported_extension(self) -> None:
        upload = UploadFile(file=io.BytesIO(b"not a CV"), filename="resume.txt")

        with self.assertRaises(HTTPException) as error:
            asyncio.run(predict(upload))

        self.assertEqual(error.exception.status_code, 415)

    def test_rejects_uploads_over_10_megabytes(self) -> None:
        upload = UploadFile(
            file=io.BytesIO(b"x" * (MAX_UPLOAD_BYTES + 1)),
            filename="resume.pdf",
        )

        with self.assertRaises(HTTPException) as error:
            asyncio.run(predict(upload))

        self.assertEqual(error.exception.status_code, 413)


if __name__ == "__main__":
    unittest.main()
